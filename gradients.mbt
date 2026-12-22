///|
/// Computes the gradients of `y` with respect to `xs` from the recorded tape.
///
/// Entries are `None` for tensors that `y` does not depend on at all, and zero for
/// those it only depends on through non-differentiable operations.
fn backpropagate(
  tape : Array[TapeNode],
  xs : Array[Tensor],
  y : Tensor,
  dy : Tensor,
) -> Array[Tensor?] raise {
  // Tensors that depend on `xs`, and the nodes producing them.
  let from_x : Set[Int32] = Set([])
  for x in xs {
    from_x.insert(x.id)
  }
  let forward = []
  for node in tape {
    if node.inputs.iter().any(t => from_x.contains(t.id)) {
      for t in node.outputs {
        from_x.insert(t.id)
      }
      forward.push(node)
    }
  }
  // Walk back from `y`, only entering nodes that lead to it.
  let to_y : Set[Int32] = Set([y.id])
  let grads : Map[Int32, Tensor] = Map([(y.id, dy)])
  for n = forward.length() - 1; n >= 0; n = n - 1 {
    let node = forward[n]
    if !node.outputs.iter().any(t => to_y.contains(t.id)) {
      continue
    }
    for t in node.inputs {
      if from_x.contains(t.id) {
        to_y.insert(t.id)
      }
    }
    if !node.outputs.iter().any(t => grads.contains(t.id)) {
      continue
    }
    let accumulate = (x : Tensor, dx : Tensor) => {
      guard dx.shape == x.shape else {
        raise TfError::ShapeMismatch(
          "Error in gradient: a gradient has shape \{show_shape(dx.shape)}, which does not match the shape of the input \{show_shape(x.shape)}",
        )
      }
      match grads.get(x.id) {
        Some(sum) => grads[x.id] = run1(Binary(Add), [sum, dx])
        None => grads[x.id] = dx
      }
    }
    match node.op {
      Op(kernel) => {
        // Outputs that do not lead to `y` have a gradient of zero.
        let dys = node.outputs.map(t => {
          match grads.get(t.id) {
            Some(g) => g
            None => zeros(t.shape)
          }
        })
        for i, x in node.inputs {
          if from_x.contains(x.id) {
            let dx = tidy(() => {
              kernel_gradient(kernel, node.inputs, node.outputs, dys, i)
            })
            if dx is Some(dx) {
              accumulate(x, dx)
            }
          }
        }
      }
      Custom(f) => {
        let dxs = tidy(() => f(grads[node.outputs[0].id]))
        guard dxs.length() == node.inputs.length() else {
          raise TfError::InvalidArgument(
            "The gradient function passed to custom_grad must return one tensor per input: expected \{node.inputs.length()}, got \{dxs.length()}",
          )
        }
        for i, x in node.inputs {
          if from_x.contains(x.id) {
            accumulate(x, dxs[i])
          }
        }
      }
    }
  }
  xs.map(x => {
    match grads.get(x.id) {
      Some(g) => Some(g)
      None => if to_y.contains(x.id) { Some(zeros(x.shape)) } else { None }
    }
  })
}

///|
/// Evaluates `f` while recording, then differentiates its result.
fn compute_gradients(
  f : () -> Tensor raise,
  xs : Array[Tensor],
  dy? : Tensor,
) -> (Tensor, Array[Tensor?]) raise {
  // Inside of `no_grad` or `custom_grad` this is a computation of its own, which the
  // surrounding tape must not see.
  let outer = (engine.tape, engine.gradient_depth, engine.paused)
  if engine.paused > 0 || engine.gradient_depth == 0 {
    engine.tape = []
    engine.gradient_depth = 0
    engine.paused = 0
  }
  defer {
    engine.paused = outer.2
    if outer.2 > 0 {
      engine.tape = outer.0
      engine.gradient_depth = outer.1
    }
  }
  // Nothing refers to the tape once the outermost gradient is done.
  defer (if engine.gradient_depth == 0 {
    for node in engine.tape {
      for t in node.saved {
        t.dispose()
      }
    }
    engine.tape = []
  })
  let y = {
    engine.gradient_depth += 1
    defer {
      engine.gradient_depth -= 1
    }
    tidy(f)
  }
  // Nested gradients keep recording: copy, as the backward pass adds to the tape.
  let tape = engine.tape.copy()
  let grads = tidy(() => {
    let dy = match dy {
      Some(dy) => {
        guard dy.dtype == F32 else {
          raise TfError::InvalidArgument(
            "dy must have 'float32' dtype, but has '\{dy.dtype.name()}'",
          )
        }
        guard dy.shape == y.shape else {
          raise TfError::ShapeMismatch(
            "The shape of dy passed in grad(f)(x, dy) must match the shape returned by f(x)",
          )
        }
        dy
      }
      None => ones(y.shape)
    }
    // The same tensor can be the gradient of several inputs, or `dy` itself. Return
    // distinct ones, so that the caller can dispose them independently.
    let seen = [dy]
    backpropagate(tape, xs, y, dy).map(g => {
      guard g is Some(g) else { return None }
      if seen.iter().any(s => physical_equal(s, g)) {
        return Some(run1(Identity, [g]))
      }
      seen.push(g)
      Some(g)
    })
  })
  (y, grads)
}

///|
fn all_connected(grads : Array[Tensor?]) -> Array[Tensor] raise {
  grads.map(g => {
    match g {
      Some(g) => g
      None =>
        raise TfError::InvalidArgument(
          "Cannot compute gradient of y=f(x) with respect to x. Make sure that the f you passed encloses all operations that lead from x to y.",
        )
    }
  })
}

///|
/// Returns the function that computes the gradient of `f`.
///
/// If `f` returns more than one element, the gradient of their sum is computed;
/// `value_and_grads` accepts explicit weights `dy`.
///
/// ```mbt check
/// test {
///   let df = @tf.grad(x => x.square().sum())
///   assert_eq(df(@tf.tensor([1.0, 2.0, 3.0])).data(), [2, 4, 6])
/// }
/// ```
pub fn grad(f : (Tensor) -> Tensor raise) -> (Tensor) -> Tensor raise {
  x => tidy(() => value_and_grad(f)(x).1)
}

///|
/// Like `grad`, for functions of several tensors.
pub fn grads(
  f : (Array[Tensor]) -> Tensor raise,
) -> (Array[Tensor]) -> Array[Tensor] raise {
  xs => tidy(() => value_and_grads(f, xs).1)
}

///|
/// Like `grad`, but also returns the value of `f`.
pub fn value_and_grad(
  f : (Tensor) -> Tensor raise,
) -> (Tensor) -> (Tensor, Tensor) raise {
  x => {
    let (y, dxs) = value_and_grads(xs => f(xs[0]), [x])
    (y, dxs[0])
  }
}

///|
/// The value of `f(xs)` and its gradient with respect to each of the `xs`,
/// multiplied by `dy` if given.
pub fn value_and_grads(
  f : (Array[Tensor]) -> Tensor raise,
  xs : Array[Tensor],
  dy? : Tensor,
) -> (Tensor, Array[Tensor]) raise {
  tidy(() => {
    let (y, grads) = compute_gradients(() => f(xs), xs, dy?)
    (y, all_connected(grads))
  })
}

///|
/// The value of the scalar function `f` and its gradients with respect to the
/// trainable variables in `variables` (by default, all that exist). Variables that
/// `f` does not use have no gradient.
pub fn variable_grads(
  f : () -> Tensor raise,
  variables? : Array[Variable],
) -> (Tensor, Array[(Variable, Tensor)]) raise {
  let variables = match variables {
    Some(vs) => vs
    None => engine.variables.values().collect()
  }
  let variables = variables.filter(v => v.trainable)
  guard !variables.is_empty() else {
    raise TfError::InvalidArgument(
      "variable_grads() expects at least one of the input variables to be trainable",
    )
  }
  let (value, grads) = compute_gradients(f, variables.map(v => v.current))
  guard value.rank() == 0 else {
    raise TfError::ShapeMismatch(
      "The f passed in variable_grads(f) must return a scalar, but it returned a rank-\{value.rank()} tensor",
    )
  }
  let r = []
  for i, g in grads {
    if g is Some(g) {
      r.push((variables[i], g))
    }
  }
  guard !r.is_empty() else {
    raise TfError::InvalidArgument(
      "Cannot find a connection between any variable and the result of the loss function y=f(x). Please make sure the operations that use variables are inside the function f passed to minimize().",
    )
  }
  (value, r)
}

///|
/// Overrides the gradient of a computation.
///
/// `f` returns its value and a function mapping the gradient of that value to the
/// gradients of all `xs`. Tensors it captures must stay valid until the backward
/// pass, which `custom_grad` ensures for `xs`, the value, and those in `save`.
pub fn custom_grad(
  f : (Array[Tensor], (Tensor) -> Tensor) -> (
    Tensor,
    (Tensor) -> Array[Tensor] raise,
  ) raise,
  xs : Array[Tensor],
) -> Tensor raise {
  let recording = is_recording()
  let saved = []
  let save = (t : Tensor) => {
    if recording {
      let s = t.save()
      saved.push(s)
      s
    } else {
      t
    }
  }
  let inputs = xs.map(save)
  let mut backward = None
  let y = {
    engine.paused += 1
    defer {
      engine.paused -= 1
    }
    tidy(() => {
      let (y, g) = f(inputs, save)
      backward = Some(g)
      if inputs.iter().any(x => x.id == y.id) {
        run1(Identity, [y])
      } else {
        y
      }
    })
  }
  if recording && backward is Some(g) {
    engine.tape.push({ op: Custom(g), inputs, outputs: [y], saved, })
  }
  y
}

///|
/// Runs `f` without recording it for gradients.
pub fn[T : TensorContainer] no_grad(f : () -> T raise?) -> T raise? {
  engine.paused += 1
  defer {
    engine.paused -= 1
  }
  tidy(f)
}
