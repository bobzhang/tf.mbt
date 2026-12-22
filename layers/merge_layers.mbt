// Layers with several inputs.

///|
/// The shape after broadcasting shapes that may have unknown dimensions.
fn merged_shape(
  layer : Layer,
  shapes : Array[Array[Int32]],
) -> Array[Int32] raise @tf.TfError {
  guard shapes.length() >= 2 else {
    raise InvalidArgument(
      "Layer \{layer.name} should be called on at least 2 inputs. Got \{shapes.length()} input(s).",
    )
  }
  let mut out = shapes[0]
  for shape in shapes[1:] {
    let (long, short) = if out.length() >= shape.length() {
      (out, shape)
    } else {
      (shape, out)
    }
    let skip = long.length() - short.length()
    let next = long.copy()
    for i, d in short {
      next[i + skip] = match (long[i + skip], d) {
        (a, b) if a == b => a
        (1, b) => b
        (a, 1) => a
        (-1, b) => b
        (a, -1) => a
        _ =>
          raise ShapeMismatch(
            "Operands could not be broadcast together with shapes \{show_shape(out)} \{show_shape(shape)}.",
          )
      }
    }
    out = next
  }
  out
}

///|
/// Gives all shapes the same length by adding dimensions of size 1 after the batch.
fn aligned(shapes : Array[Array[Int32]]) -> Array[Array[Int32]] {
  let rank = shapes.fold(init=0, (n, s) => Int32::max(n, s.length()))
  shapes.map(s => {
    if s.length() == 0 {
      s
    } else {
      [s[0]] + Array::make(rank - s.length(), 1) + s[1:].to_owned()
    }
  })
}

///|
/// `class_name` is that of Keras, in lower case also the kind.
fn merge(
  class_name : String,
  f : (Array[@tf.Tensor]) -> @tf.Tensor raise @tf.TfError,
) -> Layer {
  {
    ..Layer::new(
      class_name.to_lower(),
      (layer, shapes) => merged_shape(layer, aligned(shapes)),
      (_, xs, _) => {
        let shapes = aligned(xs.map(x => x.shape))
        f(
          xs.mapi((i, x) => {
            if x.shape == shapes[i] {
              x
            } else {
              x.reshape(shapes[i])
            }
          }),
        )
      },
    ).saved_as(class_name, () => Map([])),
    masking: ComputeMask((_, _, masks) => {
      // tfjs ignores the last mask, and forgets those of the first input without one.
      let mut out : @tf.Tensor? = None
      for mask in masks {
        out = match (out, mask) {
          (Some(a), Some(b)) => Some(a.logical_and(b))
          (None, b) => b
          (a, None) => a
        }
      }
      out
    }),
  }
}

///|
fn reduce(
  xs : Array[@tf.Tensor],
  f : (@tf.Tensor, @tf.Tensor) -> @tf.Tensor raise @tf.TfError,
) -> @tf.Tensor raise @tf.TfError {
  let mut out = xs[0]
  for x in xs[1:] {
    out = f(out, x)
  }
  out
}

///|
pub fn add() -> Layer {
  merge("Add", xs => reduce(xs, (a, b) => a.add(b)))
}

///|
pub fn multiply() -> Layer {
  merge("Multiply", xs => reduce(xs, (a, b) => a.mul(b)))
}

///|
pub fn average() -> Layer {
  merge("Average", xs => {
    reduce(xs, (a, b) => a.add(b)).div(xs.length().to_double())
  })
}

///|
pub fn maximum() -> Layer {
  merge("Maximum", xs => reduce(xs, (a, b) => a.maximum(b)))
}

///|
pub fn minimum() -> Layer {
  merge("Minimum", xs => reduce(xs, (a, b) => a.minimum(b)))
}

///|
pub fn concatenate(axis~ : Int32 = -1) -> Layer {
  let layer = Layer::new(
    "concatenate",
    (layer, shapes) => {
      guard shapes.length() >= 2 else {
        raise InvalidArgument(
          "Layer \{layer.name} should be called on a list of at least 2 inputs",
        )
      }
      let out = shapes[0].copy()
      let axis = axis_of(axis, out.length())
      for shape in shapes[1:] {
        guard shape.length() == out.length() else {
          raise ShapeMismatch(
            "Layer \{layer.name} requires inputs with matching ranks",
          )
        }
        for i, d in shape {
          if i == axis {
            out[i] = if out[i] < 0 || d < 0 { -1 } else { out[i] + d }
          } else if out[i] < 0 {
            out[i] = d
          } else {
            guard d < 0 || d == out[i] else {
              raise ShapeMismatch(
                "Layer \{layer.name} requires inputs with matching shapes except for the concat axis. Got \{show_shape(out)} and \{show_shape(shape)}",
              )
            }
          }
        }
      }
      out
    },
    (_, xs, _) => @tf.concat(xs, axis~),
  ).saved_as("Concatenate", () => { "axis": axis })
  {
    ..layer,
    masking: ComputeMask((_, xs, masks) => {
      if masks.all(m => m is None) {
        return None
      }
      let all = masks.mapi((i, mask) => {
        match mask {
          None => @tf.ones(xs[i].shape, dtype=Bool)
          Some(m) if m.rank() < xs[i].rank() =>
            // tfjs keeps the last dimension at size 1, which only works along the
            // last axis.
            m.expand_dims(axis=-1).broadcast_to(xs[i].shape)
          Some(m) => m
        }
      })
      Some(@tf.concat(all, axis~).all(axis=[-1]))
    }),
  }
}

///|
/// Dot products of samples (matrices or vectors) along `axes`, one for each input.
/// With `normalize`, this is the cosine of the angle between the vectors.
pub fn dot(axes : (Int32, Int32), normalize~ : Bool = false) -> Layer {
  Layer::new(
    "dot",
    (layer, shapes) => {
      guard shapes is [a, b] else {
        raise InvalidArgument(
          "Layer \{layer.name} must be called on exactly 2 inputs",
        )
      }
      for s in shapes {
        guard s.length() is (2 | 3) else {
          raise Unsupported("Dot layer supports tensors of rank 2 and 3 only")
        }
      }
      let i = axis_of(axes.0, a.length())
      let j = axis_of(axes.1, b.length())
      guard i > 0 && j > 0 && (a[i] == b[j] || a[i] < 0 || b[j] < 0) else {
        raise ShapeMismatch(
          "Dimension incompatibility: \{show_shape(a)} and \{show_shape(b)} along \{i} and \{j}",
        )
      }
      let (a, b) = (a.copy(), b.copy())
      a.remove(i) |> ignore
      b.remove(j) |> ignore
      b.remove(0) |> ignore
      let out = a + b
      if out.length() == 1 {
        out + [1]
      } else {
        out
      }
    },
    (_, xs, _) => {
      // Bring them into the forms [batch, m, k] and [batch, k, n].
      let prepare = (x : @tf.Tensor, axis, last) => {
        let axis = axis_of(axis, x.rank())
        let x = if normalize {
          x.div(
            x.square().sum(axis=[axis], keep_dims=true).maximum(epsilon).sqrt(),
          )
        } else {
          x
        }
        if x.rank() == 2 {
          x.expand_dims(axis=if last { 1 } else { 2 })
        } else if (axis == 2) != last {
          x.transpose(perm=[0, 2, 1])
        } else {
          x
        }
      }
      let y = prepare(xs[0], axes.0, true).mat_mul(
        prepare(xs[1], axes.1, false),
      )
      let shape = [y.shape[0]]
      if xs[0].rank() == 3 {
        shape.push(y.shape[1])
      }
      if xs[1].rank() == 3 {
        shape.push(y.shape[2])
      }
      if shape.length() == 1 {
        shape.push(1)
      }
      y.reshape(shape)
    },
  ).saved_as("Dot", () => {
    // tfjs only accepts negative numbers when there is one for both inputs.
    "axes": if axes.0 == axes.1 && axes.0 < 0 {
      Json::number(axes.0.to_double())
    } else {
      [axes.0, axes.1]
    },
    "normalize": normalize,
  })
}
