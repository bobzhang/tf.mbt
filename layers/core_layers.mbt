///|
/// Multiplies the last dimension of `x` with a matrix.
fn dot_last(x : @tf.Tensor, w : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  let rank = x.rank()
  if rank == 2 {
    return x.mat_mul(w)
  }
  x
  .reshape([-1, x.shape[rank - 1]])
  .mat_mul(w)
  .reshape(x.shape[:rank - 1].to_owned() + [w.shape[1]])
}

///|
/// A fully connected layer: `activation(x * kernel + bias)`.
pub fn dense(
  units : Int32,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  Layer::new(
    "dense",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let last = shape.length() - 1
      guard last >= 1 else {
        raise ShapeMismatch(
          "Input to layer \{layer.name} is incompatible: expected min_ndim=2, found shape \{show_shape(shape)}",
        )
      }
      layer.add_weight(
        "kernel",
        [shape[last], units],
        kernel_initializer,
        regularizer?=kernel_regularizer,
        constraint?=kernel_constraint,
      )
      if use_bias {
        layer.add_weight(
          "bias",
          [units],
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      shape[:last].to_owned() + [units]
    },
    (layer, xs, _) => {
      let y = dot_last(xs[0], layer.weight("kernel"))
      finish(layer, y, use_bias, activation)
    },
  )
  .keeps_mask()
  .saved_as("Dense", () => {
    "units": units,
    "activation": activation.json(),
    "use_bias": use_bias,
    "kernel_initializer": kernel_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "kernel_regularizer": optional(kernel_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "kernel_constraint": optional(kernel_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}

///|
pub fn activation(f : Activation) -> Layer {
  elementwise("activation", (x, _) => f.apply(x))
  .keeps_mask()
  .saved_as("Activation", () => { "activation": f.json() })
}

///|
/// A layer without weights computing a function that keeps the shape.
pub fn lambda(f : (@tf.Tensor) -> @tf.Tensor raise @tf.TfError) -> Layer {
  elementwise("lambda", (x, _) => f(x))
}

///|
/// Turns every sample into a vector. With `ChannelsFirst`, the channels are moved to the
/// end first, so that the result does not depend on the format.
pub fn flatten(data_format~ : DataFormat = ChannelsLast) -> Layer {
  Layer::new(
    "flatten",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      [shape[0], total(shape[1:])]
    },
    (_, xs, _) => {
      let x = xs[0]
      let x = if data_format is ChannelsFirst && x.rank() > 2 {
        x.transpose(
          perm=channels_to_last(Array::makei(x.rank(), i => i), x.rank() - 2),
        )
      } else {
        x
      }
      x.reshape([x.shape[0], total(x.shape[1:])])
    },
  ).saved_as("Flatten", () => { "data_format": data_format.json() })
}

///|
/// Changes the shape of every sample. One dimension can be -1.
pub fn reshape(target : Array[Int32]) -> Layer {
  Layer::new(
    "reshape",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let size = total(shape[1:])
      let known = target.filter(d => d >= 0).fold(init=1, (a, b) => a * b)
      let free = target.length() - target.filter(d => d >= 0).length()
      guard size < 0 ||
        (free == 0 && known == size) ||
        (free == 1 && known > 0 && size % known == 0) else {
        raise ShapeMismatch(
          "Total size of new array must be unchanged: \{show_shape(shape)} to \{show_shape(target)}",
        )
      }
      [shape[0]] +
      target.map(d => if d < 0 && size >= 0 { size / known } else { d })
    },
    (_, xs, _) => xs[0].reshape([xs[0].shape[0]] + target),
  ).saved_as("Reshape", () => { "target_shape": shape_json(target) })
}

///|
/// Reorders the dimensions of every sample, which are numbered from 1.
pub fn permute(dims : Array[Int32]) -> Layer {
  let perm = [0] + dims
  Layer::new(
    "permute",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, perm.length())
      let sorted = perm.copy()
      sorted.sort()
      guard sorted == Array::makei(perm.length(), i => i) else {
        raise InvalidArgument(
          "Invalid permutation `dims`: \{show_shape(dims)}, must contain consecutive integers starting from 1.",
        )
      }
      perm.map(d => shape[d])
    },
    (_, xs, _) => xs[0].transpose(perm~),
  ).saved_as("Permute", () => { "dims": dims })
}

///|
/// Repeats vectors `n` times: `[batch, features]` becomes `[batch, n, features]`.
pub fn repeat_vector(n : Int32) -> Layer {
  Layer::new(
    "repeat_vector",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, 2)
      [shape[0], n, shape[1]]
    },
    (_, xs, _) => xs[0].expand_dims(axis=1).tile([1, n, 1]),
  ).saved_as("RepeatVector", () => { "n": n })
}

///|
/// Randomly sets inputs to 0 during training. Dimensions of size 1 in `noise_shape`
/// (which does not include the batch) are dropped as a whole.
pub fn dropout(
  rate : Double,
  noise_shape? : Array[Int32],
  seed? : Int32,
) -> Layer {
  elementwise("dropout", (x, training) => {
    if !training || rate <= 0 {
      return x
    }
    let noise_shape = match noise_shape {
      Some(s) => [x.shape[0]] + s
      None => x.shape
    }
    x.dropout(rate, noise_shape~, seed?)
  })
  .keeps_mask()
  .saved_as("Dropout", () => {
    "rate": rate,
    // Keras includes the batch here.
    "noise_shape": optional(noise_shape, s => shape_json([-1] + s)),
    "seed": seed_json(seed),
  })
}

///|
/// Dropout of whole channels of sequences.
pub fn spatial_dropout1d(rate : Double, seed? : Int32) -> Layer {
  elementwise("spatial_dropout1d", (x, training) => {
    if training && rate > 0 && x.rank() == 3 {
      x.dropout(rate, noise_shape=[x.shape[0], 1, x.shape[2]], seed?)
    } else {
      x
    }
  })
  .keeps_mask()
  .saved_as("SpatialDropout1D", () => { "rate": rate, "seed": seed_json(seed) })
}

///|
/// Adds random numbers during training.
pub fn gaussian_noise(std_dev : Double, seed? : Int32) -> Layer {
  elementwise("gaussian_noise", (x, training) => {
    if training {
      x.add(@tf.random_normal(x.shape, std_dev~, seed?))
    } else {
      x
    }
  })
  .keeps_mask()
  .saved_as("GaussianNoise", () => { "stddev": std_dev })
}

///|
/// Multiplies with random numbers around 1 during training.
pub fn gaussian_dropout(rate : Double, seed? : Int32) -> Layer {
  elementwise("gaussian_dropout", (x, training) => {
    if training && rate > 0 && rate < 1 {
      let std_dev = (rate / (1.0 - rate)).sqrt()
      x.mul(@tf.random_normal(x.shape, mean=1, std_dev~, seed?))
    } else {
      x
    }
  })
  .keeps_mask()
  .saved_as("GaussianDropout", () => { "rate": rate })
}

///|
/// Dropout that keeps the mean and variance of inputs, to go with `Selu`.
pub fn alpha_dropout(rate : Double, seed? : Int32) -> Layer {
  elementwise("alpha_dropout", (x, training) => {
    if !training || rate <= 0 || rate >= 1 {
      return x
    }
    let low = -1.6732632423543772 * 1.0507009873554805
    let kept = @tf.random_uniform(x.shape, seed?).greater_equal(rate).cast(F32)
    let a = 1.0 / ((1.0 - rate) * (1.0 + rate * low * low)).sqrt()
    let b = -a * low * rate
    x.mul(kept).add(kept.sub(1.0).mul(-low)).mul(a).add(b)
  })
  .keeps_mask()
  .saved_as("AlphaDropout", () => {
    // tfjs has this option, but ignores it.
    "rate": rate,
    "noise_shape": Json::null(),
    "seed": seed_json(seed),
  })
}

///|
/// Looks up a trainable vector for every index. With `mask_zero`, following layers ignore
/// steps with the index 0. `input_length` is only checked.
pub fn embedding(
  input_dim : Int32,
  output_dim : Int32,
  initializer~ : Initializer = random_uniform(),
  regularizer? : Regularizer,
  constraint? : Constraint,
  mask_zero~ : Bool = false,
  input_length? : Array[Int32],
) -> Layer {
  let layer = Layer::new(
    "embedding",
    (layer, shapes) => {
      layer.add_weight(
        "embeddings",
        [input_dim, output_dim],
        initializer,
        regularizer?,
        constraint?,
      )
      let shape = one_shape(layer, shapes)
      if input_length is Some(lengths) {
        guard shape.length() == lengths.length() + 1 &&
          lengths
          .mapi((i, n) => n < 0 || shape[i + 1] < 0 || n == shape[i + 1])
          .all(ok => ok) else {
          raise ShapeMismatch(
            "\"input_length\" is \{show_shape(lengths)}, but received input shape has shape \{show_shape(shape)}",
          )
        }
      }
      shape + [output_dim]
    },
    (layer, xs, _) => layer.weight("embeddings").gather(xs[0].cast(I32)),
  ).saved_as("Embedding", () => {
    "input_dim": input_dim,
    "output_dim": output_dim,
    "embeddings_initializer": initializer.json(),
    "embeddings_regularizer": optional(regularizer, r => r.json()),
    "embeddings_constraint": optional(constraint, c => c.json()),
    "mask_zero": mask_zero,
    "input_length": optional(input_length, shape_json),
  })
  if mask_zero {
    { ..layer, masking: ComputeMask((_, xs, _) => Some(xs[0].not_equal(0.0))), }
  } else {
    layer
  }
}

///|
/// `x * scale + offset`
pub fn rescaling(scale : Double, offset~ : Double = 0) -> Layer {
  elementwise("rescaling", (x, _) => x.cast(F32).mul(scale).add(offset)).saved_as(
    "Rescaling",
    () => { "scale": scale, "offset": offset },
  )
}

///|
pub fn relu(max_value? : Double) -> Layer {
  elementwise("re_lu", (x, _) => {
    match max_value {
      Some(max) => x.relu().minimum(max)
      None => x.relu()
    }
  })
  .keeps_mask()
  .saved_as("ReLU", () => {
    "max_value": optional(max_value, x => Json::number(x)),
  })
}

///|
pub fn leaky_relu(alpha~ : Double = 0.3) -> Layer {
  elementwise("leaky_re_lu", (x, _) => x.leaky_relu(alpha~)).saved_as(
    "LeakyReLU",
    () => { "alpha": alpha },
  )
}

///|
pub fn elu(alpha~ : Double = 1) -> Layer {
  elementwise("elu", (x, _) => {
    if alpha == 1 {
      x.elu()
    } else {
      x.greater(0.0).where_(x, x.expm1().mul(alpha))
    }
  }).saved_as("ELU", () => { "alpha": alpha })
}

///|
/// Sets everything up to `theta` to 0.
pub fn thresholded_relu(theta~ : Double = 1) -> Layer {
  elementwise("thresholded_re_lu", (x, _) => x.mul(x.greater(theta).cast(F32))).saved_as(
    "ThresholdedReLU",
    () => { "theta": theta },
  )
}

///|
/// Softmax over an axis. Masked elements get the probability 0.
pub fn softmax(axis~ : Int32 = -1) -> Layer {
  Layer::multi("softmax", (layer, shapes) => [one_shape(layer, shapes)], (
    _,
    xs,
    context,
  ) => {
    let x = match context.masks[0] {
      Some(mask) => hide_masked(xs[0], mask)
      None => xs[0]
    }
    [x.softmax(axis~)]
  }).saved_as("Softmax", () => { "axis": axis })
}

///|
/// Makes masked elements so small that softmax gives them a weight of 0.
fn hide_masked(
  x : @tf.Tensor,
  mask : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  let mask = if mask.rank() == x.rank() - 1 {
    mask.expand_dims(axis=-1)
  } else {
    mask
  }
  x.add(@tf.scalar(1).sub(mask.cast(F32)).mul(-1.0e9))
}

///|
/// ReLU with a trainable slope for negative inputs. The slope is the same along
/// `shared_axes`, such as `[1, 2]` for images.
pub fn prelu(
  alpha_initializer~ : Initializer = zeros(),
  alpha_regularizer? : Regularizer,
  alpha_constraint? : Constraint,
  shared_axes~ : Array[Int32] = [],
) -> Layer {
  Layer::new(
    "p_re_lu",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let alpha = Array::makei(shape.length() - 1, i => {
        if shared_axes.contains(i + 1) {
          1
        } else {
          shape[i + 1]
        }
      })
      layer.add_weight(
        "alpha",
        alpha,
        alpha_initializer,
        regularizer?=alpha_regularizer,
        constraint?=alpha_constraint,
      )
      shape
    },
    (layer, xs, _) => xs[0].prelu(layer.weight("alpha")),
  )
  .keeps_mask()
  .saved_as("PReLU", () => {
    "alpha_initializer": alpha_initializer.json(),
    "alpha_regularizer": optional(alpha_regularizer, r => r.json()),
    "alpha_constraint": optional(alpha_constraint, c => c.json()),
    "shared_axes": if shared_axes.is_empty() {
      Json::null()
    } else {
      shape_json(shared_axes)
    },
  })
}

///|
/// Makes the following layers ignore steps whose values all are `mask_value`, which are
/// set to 0.
pub fn masking(mask_value~ : Double = 0) -> Layer {
  Layer::multi(
    "masking",
    (layer, shapes) => [one_shape(layer, shapes)],
    (_, xs, _) => {
      let kept = xs[0].not_equal(mask_value).any(axis=[-1], keep_dims=true)
      [xs[0].mul(kept.cast(xs[0].dtype))]
    },
    masking=ComputeMask((_, xs, _) => {
      Some(xs[0].not_equal(mask_value).any(axis=[-1]))
    }),
  ).saved_as("Masking", () => { "mask_value": mask_value })
}
