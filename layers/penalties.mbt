///|
let epsilon : Double = 1.0e-7

///|
/// A penalty on large weights that is added to the loss:
/// `l1 * sum(|w|) + l2 * sum(w^2)`.
pub(all) struct Regularizer {
  l1 : Double
  l2 : Double
}

///|
pub fn l1(rate~ : Double = 0.01) -> Regularizer {
  { l1: rate, l2: 0, }
}

///|
pub fn l2(rate~ : Double = 0.01) -> Regularizer {
  { l1: 0, l2: rate, }
}

///|
pub fn l1_l2(l1~ : Double = 0.01, l2~ : Double = 0.01) -> Regularizer {
  { l1, l2, }
}

///|
pub fn Regularizer::apply(
  self : Regularizer,
  w : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  match (self.l1, self.l2) {
    (0, l2) => w.square().sum().mul(l2)
    (l1, 0) => w.abs().sum().mul(l1)
    (l1, l2) => w.abs().sum().mul(l1).add(w.square().sum().mul(l2))
  }
}

///|
/// Applied to a weight after every update. The norms are those of the weights of each
/// unit, computed over `axis`.
pub(all) enum Constraint {
  NonNeg
  UnitNorm(axis~ : Int32)
  MaxNorm(max~ : Double, axis~ : Int32)
  /// Moves the norm into the range by the fraction `rate`.
  MinMaxNorm(min~ : Double, max~ : Double, rate~ : Double, axis~ : Int32)
}

///|
fn l2_norms(w : @tf.Tensor, axis : Int32) -> @tf.Tensor raise @tf.TfError {
  w.square().sum(axis=[axis], keep_dims=true).sqrt()
}

///|
pub fn Constraint::apply(
  self : Constraint,
  w : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  match self {
    NonNeg => w.relu()
    UnitNorm(axis~) => w.div(l2_norms(w, axis).add(epsilon))
    MaxNorm(max~, axis~) => {
      let norms = l2_norms(w, axis)
      w.mul(norms.clip_by_value(0, max).div(norms.add(epsilon)))
    }
    MinMaxNorm(min~, max~, rate~, axis~) => {
      let norms = l2_norms(w, axis)
      let desired = norms
        .clip_by_value(min, max)
        .mul(rate)
        .add(norms.mul(1.0 - rate))
      w.mul(desired.div(norms.add(epsilon)))
    }
  }
}

///|
fn Regularizer::json(self : Regularizer) -> Json {
  class_json("L1L2", { "l1": self.l1, "l2": self.l2 })
}

///|
fn Config::regularizer(
  self : Config,
  key : String,
) -> Regularizer? raise @tf.TfError {
  guard self.get(key) is Some(json) else { return None }
  let (name, c) = class_and_config(key, json)
  // Keras 3 calls the only option of L1 and L2 like the class.
  match name.to_lower() {
    "l1l2" | "l1_l2" =>
      Some({
        l1: c.double("l1", default=0.01),
        l2: c.double("l2", default=0.01),
      })
    "l1" => Some(l1(rate=c.double("l1", default=0.01)))
    "l2" => Some(l2(rate=c.double("l2", default=0.01)))
    _ => raise Unsupported("Unknown regularizer: \{name}")
  }
}

///|
fn Constraint::json(self : Constraint) -> Json {
  match self {
    NonNeg => class_json("NonNeg", {})
    UnitNorm(axis~) => class_json("UnitNorm", { "axis": axis })
    MaxNorm(max~, axis~) =>
      class_json("MaxNorm", { "max_value": max, "axis": axis })
    MinMaxNorm(min~, max~, rate~, axis~) =>
      class_json("MinMaxNorm", {
        "min_value": min,
        "max_value": max,
        "rate": rate,
        "axis": axis,
      })
  }
}

///|
fn Config::constraint(
  self : Config,
  key : String,
) -> Constraint? raise @tf.TfError {
  guard self.get(key) is Some(json) else { return None }
  let (name, c) = class_and_config(key, json)
  Some(
    match snake_case(name) {
      "non_neg" => NonNeg
      "unit_norm" => UnitNorm(axis=c.int("axis", default=0))
      "max_norm" =>
        MaxNorm(
          max=c.double("max_value", default=2),
          axis=c.int("axis", default=0),
        )
      "min_max_norm" =>
        MinMaxNorm(
          min=c.double("min_value", default=0),
          max=c.double("max_value", default=1),
          rate=c.double("rate", default=1),
          axis=c.int("axis", default=0),
        )
      _ => raise Unsupported("Unknown constraint: \{name}")
    },
  )
}
