///|
/// Element-wise functions (and softmax) to apply to the output of a layer.
pub(all) enum Activation {
  Linear
  Elu
  Relu
  Relu6
  Selu
  Sigmoid
  /// `0.2 * x + 0.5`, limited to [0, 1].
  HardSigmoid
  Softplus
  Softsign
  Tanh
  Softmax
  LogSoftmax
  Swish
  Mish
  Gelu
  /// The approximation of `Gelu` that uses the hyperbolic tangent.
  GeluNew
  Custom((@tf.Tensor) -> @tf.Tensor raise @tf.TfError)
}

///|
pub fn Activation::apply(
  self : Activation,
  x : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  match self {
    Linear => x
    Elu => x.elu()
    Relu => x.relu()
    Relu6 => x.relu6()
    Selu => x.selu()
    Sigmoid => x.sigmoid()
    HardSigmoid => x.mul(0.2).add(0.5).clip_by_value(0, 1)
    Softplus => x.softplus()
    Softsign => x.div(x.abs().add(1.0))
    Tanh => x.tanh()
    Softmax => x.softmax()
    LogSoftmax => x.log_softmax()
    Swish => x.sigmoid().mul(x)
    Mish => x.softplus().tanh().mul(x)
    Gelu => x.div(2.0.sqrt()).erf().add(1.0).mul(0.5).mul(x)
    GeluNew => {
      let cube = x.square().mul(x)
      let y = cube.mul(0.044715).add(x).mul((2.0 / @math.PI).sqrt()).tanh()
      y.add(1.0).mul(0.5).mul(x)
    }
    Custom(f) => f(x)
  }
}

///|
/// The name in saved models.
fn Activation::json(self : Activation) -> Json raise @tf.TfError {
  match self {
    Linear => "linear"
    Elu => "elu"
    Relu => "relu"
    Relu6 => "relu6"
    Selu => "selu"
    Sigmoid => "sigmoid"
    HardSigmoid => "hard_sigmoid"
    Softplus => "softplus"
    Softsign => "softsign"
    Tanh => "tanh"
    Softmax => "softmax"
    LogSoftmax => "log_softmax"
    Swish => "swish"
    Mish => "mish"
    Gelu => "gelu"
    GeluNew => "gelu_new"
    Custom(_) =>
      raise Unsupported("models with custom activations cannot be saved")
  }
}

///|
fn Config::activation(
  self : Config,
  key : String,
  default~ : Activation = Linear,
) -> Activation raise @tf.TfError {
  guard self.get(key) is Some(json) else { return default }
  let (name, _) = class_and_config(key, json)
  match snake_case(name) {
    "linear" => Linear
    "elu" => Elu
    "relu" => Relu
    "relu6" => Relu6
    "selu" => Selu
    "sigmoid" => Sigmoid
    "hard_sigmoid" => HardSigmoid
    "softplus" => Softplus
    "softsign" => Softsign
    "tanh" => Tanh
    "softmax" => Softmax
    "log_softmax" => LogSoftmax
    "swish" | "silu" => Swish
    "mish" => Mish
    "gelu" => Gelu
    "gelu_new" => GeluNew
    _ => raise Unsupported("Unknown activation: \{name}")
  }
}
