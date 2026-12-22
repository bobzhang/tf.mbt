///|
/// `(x - mean) / sqrt(variance + epsilon) * gamma + beta`, with broadcasting.
fn normalize(
  layer : Layer,
  x : @tf.Tensor,
  mean : @tf.Tensor,
  variance : @tf.Tensor,
  param_shape : Array[Int32],
  center : Bool,
  scale : Bool,
  epsilon : Double,
) -> @tf.Tensor raise @tf.TfError {
  let y = x.sub(mean).mul(variance.add(epsilon).rsqrt())
  let y = if scale {
    y.mul(layer.weight("gamma").reshape(param_shape))
  } else {
    y
  }
  if center {
    y.add(layer.weight("beta").reshape(param_shape))
  } else {
    y
  }
}

///|
/// Normalizes each feature over the batch, and scales and shifts it by trainable
/// amounts. Outside of training, running averages take the place of the statistics of
/// the batch.
pub fn batch_normalization(
  axis~ : Int32 = -1,
  momentum~ : Double = 0.99,
  epsilon~ : Double = 0.001,
  center~ : Bool = true,
  scale~ : Bool = true,
  beta_initializer~ : Initializer = zeros(),
  gamma_initializer~ : Initializer = ones(),
  moving_mean_initializer~ : Initializer = zeros(),
  moving_variance_initializer~ : Initializer = ones(),
  beta_regularizer? : Regularizer,
  gamma_regularizer? : Regularizer,
  beta_constraint? : Constraint,
  gamma_constraint? : Constraint,
) -> Layer {
  Layer::new(
    "batch_normalization",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let dim = [shape[axis_of(axis, shape.length())]]
      if scale {
        layer.add_weight(
          "gamma",
          dim,
          gamma_initializer,
          regularizer?=gamma_regularizer,
          constraint?=gamma_constraint,
        )
      }
      if center {
        layer.add_weight(
          "beta",
          dim,
          beta_initializer,
          regularizer?=beta_regularizer,
          constraint?=beta_constraint,
        )
      }
      layer.add_weight(
        "moving_mean",
        dim,
        moving_mean_initializer,
        trainable=false,
      )
      layer.add_weight(
        "moving_variance",
        dim,
        moving_variance_initializer,
        trainable=false,
      )
      shape
    },
    (layer, xs, training) => {
      let x = xs[0]
      let axis = axis_of(axis, x.rank())
      let param_shape = Array::makei(x.rank(), i => {
        if i == axis {
          x.shape[i]
        } else {
          1
        }
      })
      let (mean, variance) = if training {
        let others = Array::makei(x.rank(), i => i).filter(i => i != axis)
        let (mean, variance) = x.moments(axis=others, keep_dims=true)
        @tf.no_grad(() => {
          layer.update_average("moving_mean", mean, momentum)
          layer.update_average("moving_variance", variance, momentum)
        })
        (mean, variance)
      } else {
        (
          layer.weight("moving_mean").reshape(param_shape),
          layer.weight("moving_variance").reshape(param_shape),
        )
      }
      normalize(layer, x, mean, variance, param_shape, center, scale, epsilon)
    },
  )
  .keeps_mask()
  .saved_as("BatchNormalization", () => {
    "axis": axis,
    "momentum": momentum,
    "epsilon": epsilon,
    "center": center,
    "scale": scale,
    "beta_initializer": beta_initializer.json(),
    "gamma_initializer": gamma_initializer.json(),
    "moving_mean_initializer": moving_mean_initializer.json(),
    "moving_variance_initializer": moving_variance_initializer.json(),
    "beta_regularizer": optional(beta_regularizer, r => r.json()),
    "gamma_regularizer": optional(gamma_regularizer, r => r.json()),
    "beta_constraint": optional(beta_constraint, c => c.json()),
    "gamma_constraint": optional(gamma_constraint, c => c.json()),
  })
}

///|
fn Layer::update_average(
  self : Layer,
  name : String,
  x : @tf.Tensor,
  momentum : Double,
) -> Unit raise @tf.TfError {
  for w in self.weights {
    if w.name == name {
      let old = w.variable.value()
      let delta = old.sub(x.reshape(old.shape)).mul(1.0 - momentum)
      w.variable.assign(old.sub(delta))
    }
  }
}

///|
/// Normalizes every sample over its features, and scales and shifts them by trainable
/// amounts.
pub fn layer_normalization(
  axis~ : Array[Int32] = [-1],
  epsilon~ : Double = 0.001,
  center~ : Bool = true,
  scale~ : Bool = true,
  beta_initializer~ : Initializer = zeros(),
  gamma_initializer~ : Initializer = ones(),
  beta_regularizer? : Regularizer,
  gamma_regularizer? : Regularizer,
) -> Layer {
  Layer::new(
    "layer_normalization",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let dims = []
      for a in axis {
        dims.push(shape[axis_of(a, shape.length())])
      }
      if scale {
        layer.add_weight(
          "gamma",
          dims,
          gamma_initializer,
          regularizer?=gamma_regularizer,
        )
      }
      if center {
        layer.add_weight(
          "beta",
          dims,
          beta_initializer,
          regularizer?=beta_regularizer,
        )
      }
      shape
    },
    (layer, xs, _) => {
      let x = xs[0]
      let (mean, variance) = x.moments(axis~, keep_dims=true)
      let param_shape = Array::make(x.rank(), 1)
      for a in axis {
        let a = axis_of(a, x.rank())
        param_shape[a] = x.shape[a]
      }
      normalize(layer, x, mean, variance, param_shape, center, scale, epsilon)
    },
  )
  .keeps_mask()
  .saved_as("LayerNormalization", () => {
    "axis": axis,
    "epsilon": epsilon,
    "center": center,
    "scale": scale,
    "beta_initializer": beta_initializer.json(),
    "gamma_initializer": gamma_initializer.json(),
    "beta_regularizer": optional(beta_regularizer, r => r.json()),
    "gamma_regularizer": optional(gamma_regularizer, r => r.json()),
  })
}
