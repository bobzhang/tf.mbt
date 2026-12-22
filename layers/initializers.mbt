///|
/// Creates the initial value of a weight with the given shape.
struct Initializer {
  f : (Array[Int32]) -> @tf.Tensor raise @tf.TfError
  /// The form in saved models.
  config : Json?
}

///|
/// An initializer that computes values from the shape.
///
/// It only runs when the model is created, so saved models contain no trace of it but
/// the values: a loaded model has zeros there.
pub fn Initializer::new(
  f : (Array[Int32]) -> @tf.Tensor raise @tf.TfError,
) -> Initializer {
  { f, config: None, }
}

///|
/// The initial value for a shape.
pub fn Initializer::apply(
  self : Initializer,
  shape : Array[Int32],
) -> @tf.Tensor raise @tf.TfError {
  (self.f)(shape)
}

///|
fn known(
  class_name : String,
  config : Map[String, Json],
  f : (Array[Int32]) -> @tf.Tensor raise @tf.TfError,
) -> Initializer {
  { f, config: Some(class_json(class_name, config)), }
}

///|
pub fn zeros() -> Initializer {
  known("Zeros", {}, shape => @tf.zeros(shape))
}

///|
pub fn ones() -> Initializer {
  known("Ones", {}, shape => @tf.ones(shape))
}

///|
pub fn constant(value : Double) -> Initializer {
  known("Constant", { "value": value }, shape => @tf.fill(shape, value))
}

///|
pub fn random_uniform(
  min~ : Double = -0.05,
  max~ : Double = 0.05,
  seed? : Int32,
) -> Initializer {
  known(
    "RandomUniform",
    { "minval": min, "maxval": max, "seed": seed_json(seed) },
    shape => @tf.random_uniform(shape, min~, max~, seed?),
  )
}

///|
pub fn random_normal(
  mean~ : Double = 0,
  std_dev~ : Double = 0.05,
  seed? : Int32,
) -> Initializer {
  known(
    "RandomNormal",
    { "mean": mean, "stddev": std_dev, "seed": seed_json(seed) },
    shape => @tf.random_normal(shape, mean~, std_dev~, seed?),
  )
}

///|
pub fn truncated_normal(
  mean~ : Double = 0,
  std_dev~ : Double = 0.05,
  seed? : Int32,
) -> Initializer {
  known(
    "TruncatedNormal",
    { "mean": mean, "stddev": std_dev, "seed": seed_json(seed) },
    shape => @tf.truncated_normal(shape, mean~, std_dev~, seed?),
  )
}

///|
/// A multiple of the identity, for square matrices.
pub fn identity(gain~ : Double = 1) -> Initializer {
  known("Identity", { "gain": gain }, shape => {
    match shape {
      [n, m] if n == m => @tf.eye(n).mul(gain)
      _ =>
        raise InvalidArgument(
          "Identity matrix initializer can only be used for 2D square matrices.",
        )
    }
  })
}

///|
/// Which connections `variance_scaling` counts: those entering a unit, those leaving
/// it, or the average.
pub(all) enum FanMode {
  FanIn
  FanOut
  FanAvg
}

///|
fn fans(shape : Array[Int32]) -> (Double, Double) {
  let size = shape.fold(init=1, (a, b) => a * b).to_double()
  let n = shape.length()
  if n < 2 {
    (size.sqrt(), size.sqrt())
  } else {
    (size / shape[n - 1].to_double(), size / shape[n - 2].to_double())
  }
}

///|
/// Random numbers with a variance of `scale` divided by the number of connections.
pub fn variance_scaling(
  scale~ : Double = 1,
  mode~ : FanMode = FanIn,
  uniform~ : Bool = false,
  seed? : Int32,
) -> Initializer {
  known(
    "VarianceScaling",
    {
      "scale": scale,
      "mode": match mode {
        FanIn => "fan_in"
        FanOut => "fan_out"
        FanAvg => "fan_avg"
      },
      "distribution": if uniform {
        "uniform"
      } else {
        "normal"
      },
      "seed": seed_json(seed),
    },
    shape => {
      let (fan_in, fan_out) = fans(shape)
      let n = match mode {
        FanIn => fan_in
        FanOut => fan_out
        FanAvg => (fan_in + fan_out) / 2
      }
      let variance = scale / Double::max(1, n)
      if uniform {
        let limit = (3.0 * variance).sqrt()
        @tf.random_uniform(shape, min=-limit, max=limit, seed?)
      } else {
        @tf.truncated_normal(shape, std_dev=variance.sqrt(), seed?)
      }
    },
  )
}

///|
pub fn glorot_uniform(seed? : Int32) -> Initializer {
  variance_scaling(mode=FanAvg, uniform=true, seed?)
}

///|
pub fn glorot_normal(seed? : Int32) -> Initializer {
  variance_scaling(mode=FanAvg, seed?)
}

///|
pub fn he_uniform(seed? : Int32) -> Initializer {
  variance_scaling(scale=2, uniform=true, seed?)
}

///|
pub fn he_normal(seed? : Int32) -> Initializer {
  variance_scaling(scale=2, seed?)
}

///|
pub fn lecun_uniform(seed? : Int32) -> Initializer {
  variance_scaling(uniform=true, seed?)
}

///|
pub fn lecun_normal(seed? : Int32) -> Initializer {
  variance_scaling(seed?)
}

///|
/// A random matrix with orthogonal columns (or rows, if there are fewer of them).
pub fn orthogonal(gain~ : Double = 1, seed? : Int32) -> Initializer {
  known("Orthogonal", { "gain": gain, "seed": seed_json(seed) }, shape => {
    let n = shape.length()
    guard n >= 2 else {
      raise ShapeMismatch("Orthogonal initializer: shape must be at least 2D.")
    }
    let cols = shape[n - 1]
    let rows = shape[:n - 1].fold(init=1, (a, b) => a * b)
    let small = Int32::min(rows, cols)
    let (q, r) = @tf.random_normal([Int32::max(rows, cols), small], seed?).qr()
    // The signs of the diagonal make the distribution uniform.
    let signs = r
      .flatten()
      .strided_slice([0], [small * small], strides=[small + 1])
      .sign()
    let q = q.mul(signs)
    (if rows < cols { q.transpose() } else { q }).reshape(shape).mul(gain)
  })
}

///|
fn Initializer::json(self : Initializer) -> Json {
  self.config.unwrap_or(class_json("Zeros", {}))
}

///|
fn Config::initializer(
  self : Config,
  key : String,
  default : Initializer,
) -> Initializer raise @tf.TfError {
  guard self.get(key) is Some(json) else { return default }
  let (name, c) = class_and_config(key, json)
  let seed = c.seed()
  match snake_case(name) {
    "zeros" => zeros()
    "ones" => ones()
    "constant" => constant(c.double("value", default=0))
    "random_uniform" =>
      random_uniform(
        min=c.double("minval", default=-0.05),
        max=c.double("maxval", default=0.05),
        seed?,
      )
    "random_normal" =>
      random_normal(
        mean=c.double("mean", default=0),
        std_dev=c.double("stddev", default=0.05),
        seed?,
      )
    "truncated_normal" =>
      truncated_normal(
        mean=c.double("mean", default=0),
        std_dev=c.double("stddev", default=0.05),
        seed?,
      )
    "identity" => identity(gain=c.double("gain", default=1))
    "orthogonal" => orthogonal(gain=c.double("gain", default=1), seed?)
    "variance_scaling" => {
      let mode = match c.string("mode", default="fan_in") {
        "fan_in" | "fanIn" => FanIn
        "fan_out" | "fanOut" => FanOut
        "fan_avg" | "fanAvg" => FanAvg
        other => raise Unsupported("VarianceScaling: mode \{other}")
      }
      let uniform = match c.string("distribution", default="normal") {
        "uniform" => true
        "normal" | "truncated_normal" => false
        other => raise Unsupported("VarianceScaling: distribution \{other}")
      }
      variance_scaling(
        scale=c.double("scale", default=1),
        mode~,
        uniform~,
        seed?,
      )
    }
    "glorot_uniform" => glorot_uniform(seed?)
    "glorot_normal" => glorot_normal(seed?)
    "he_uniform" => he_uniform(seed?)
    "he_normal" => he_normal(seed?)
    "lecun_uniform" | "le_cun_uniform" => lecun_uniform(seed?)
    "lecun_normal" | "le_cun_normal" => lecun_normal(seed?)
    _ => raise Unsupported("Unknown initializer: \{name}")
  }
}
