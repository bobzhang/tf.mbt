///|
/// The update rules, with the defaults of tfjs in the constructor functions below.
priv enum Rule {
  Sgd
  Momentum(momentum~ : Double, nesterov~ : Bool)
  Adagrad(initial~ : Double)
  Adadelta(rho~ : Double, epsilon~ : Double)
  Adam(beta1~ : Double, beta2~ : Double, epsilon~ : Double)
  Adamax(beta1~ : Double, beta2~ : Double, epsilon~ : Double, decay~ : Double)
  RmsProp(
    decay~ : Double,
    momentum~ : Double,
    epsilon~ : Double,
    centered~ : Bool,
  )
}

///|
/// Updates variables to minimize a function.
pub struct Optimizer {
  priv rule : Rule
  mut learning_rate : Double
  /// Number of updates so far.
  mut iterations : Int32
  /// Accumulators by variable name.
  priv slots : Map[String, Array[Variable]]
}

///|
fn Optimizer::new(rule : Rule, learning_rate : Double) -> Optimizer {
  { rule, learning_rate, iterations: 0, slots: Map([]), }
}

///|
/// Stochastic gradient descent.
pub fn sgd(learning_rate : Double) -> Optimizer {
  Optimizer::new(Sgd, learning_rate)
}

///|
/// Gradient descent that keeps moving in the direction of previous updates.
pub fn momentum(
  learning_rate : Double,
  momentum : Double,
  nesterov~ : Bool = false,
) -> Optimizer {
  Optimizer::new(Momentum(momentum~, nesterov~), learning_rate)
}

///|
/// https://jmlr.org/papers/v12/duchi11a.html
pub fn adagrad(
  learning_rate : Double,
  initial_accumulator_value~ : Double = 0.1,
) -> Optimizer {
  Optimizer::new(Adagrad(initial=initial_accumulator_value), learning_rate)
}

///|
/// https://arxiv.org/abs/1212.5701
pub fn adadelta(
  learning_rate~ : Double = 0.001,
  rho~ : Double = 0.95,
  epsilon~ : Double = 1.0e-7,
) -> Optimizer {
  Optimizer::new(Adadelta(rho~, epsilon~), learning_rate)
}

///|
/// https://arxiv.org/abs/1412.6980
pub fn adam(
  learning_rate~ : Double = 0.001,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  epsilon~ : Double = 1.0e-7,
) -> Optimizer {
  Optimizer::new(Adam(beta1~, beta2~, epsilon~), learning_rate)
}

///|
/// The variant of Adam based on the infinity norm.
pub fn adamax(
  learning_rate~ : Double = 0.002,
  beta1~ : Double = 0.9,
  beta2~ : Double = 0.999,
  epsilon~ : Double = 1.0e-7,
  decay~ : Double = 0,
) -> Optimizer {
  Optimizer::new(Adamax(beta1~, beta2~, epsilon~, decay~), learning_rate)
}

///|
/// Divides the gradient by a running average of its magnitude.
pub fn rmsprop(
  learning_rate : Double,
  decay~ : Double = 0.9,
  momentum~ : Double = 0,
  epsilon~ : Double = 1.0e-7,
  centered~ : Bool = false,
) -> Optimizer {
  Optimizer::new(RmsProp(decay~, momentum~, epsilon~, centered~), learning_rate)
}

///|
/// Changes the learning rate for the following updates.
pub fn Optimizer::set_learning_rate(self : Optimizer, value : Double) -> Unit {
  self.learning_rate = value
}

///|
/// Computes the gradients of the scalar `f()` and updates the variables it depends
/// on. Returns the value of `f` before the update.
pub fn Optimizer::minimize(
  self : Optimizer,
  f : () -> Tensor raise,
  variables? : Array[Variable],
) -> Tensor raise {
  tidy(() => {
    let (value, grads) = variable_grads(f, variables?)
    self.apply_gradients(grads)
    value
  })
}

///|
/// Accumulator `i` of a variable. All of them are created on first use.
fn Optimizer::slot(
  self : Optimizer,
  v : Variable,
  i : Int32,
  initial~ : Double = 0,
) -> Variable raise TfError {
  let slots = self.slots.get_or_init(v.name, () => [])
  while slots.length() <= i {
    slots.push(tidy(() => variable(fill(v.shape(), initial), trainable=false)))
  }
  slots[i]
}

///|
/// Running average: `average * rate + x * (1 - rate)`.
fn blend(average : Tensor, x : Tensor, rate : Double) -> Tensor raise TfError {
  average.mul(rate).add(x.mul(1.0 - rate))
}

///|
/// Updates variables using their gradients.
pub fn Optimizer::apply_gradients(
  self : Optimizer,
  grads : Array[(Variable, Tensor)],
) -> Unit raise TfError {
  let step = (self.iterations + 1).to_double()
  for pair in grads {
    let (v, g) = pair
    tidy(() => self.update(v, g, step))
  }
  self.iterations += 1
}

///|
fn Optimizer::update(
  self : Optimizer,
  v : Variable,
  g : Tensor,
  step : Double,
) -> Unit raise TfError {
  let lr = self.learning_rate
  // Computes the new value and stores it, together with the new accumulators.
  let delta = match self.rule {
    Sgd => g.mul(-lr)
    Momentum(momentum~, nesterov~) => {
      let slot = self.slot(v, 0)
      let m = slot.value().mul(momentum).add(g)
      slot.assign(m)
      (if nesterov { m.mul(momentum).add(g) } else { m }).mul(-lr)
    }
    Adagrad(initial~) => {
      let slot = self.slot(v, 0, initial~)
      let sum = slot.value().add(g.square())
      slot.assign(sum)
      g.div(sum.add(1.0e-7).sqrt()).mul(-lr)
    }
    Adadelta(rho~, epsilon~) => {
      let grads = self.slot(v, 0)
      let updates = self.slot(v, 1)
      // tfjs divides by the average from before this step; the paper includes the
      // new gradient.
      let update = updates
        .value()
        .add(epsilon)
        .sqrt()
        .div(grads.value().add(epsilon).sqrt())
        .mul(g)
      grads.assign(blend(grads.value(), g.square(), rho))
      updates.assign(blend(updates.value(), update.square(), rho))
      update.mul(-lr)
    }
    Adam(beta1~, beta2~, epsilon~) => {
      let first = self.slot(v, 0)
      let second = self.slot(v, 1)
      let m = blend(first.value(), g, beta1)
      let s = blend(second.value(), g.square(), beta2)
      first.assign(m)
      second.assign(s)
      let m = m.div(1.0 - @math.pow(beta1, step))
      let s = s.div(1.0 - @math.pow(beta2, step))
      m.div(s.sqrt().add(epsilon)).mul(-lr)
    }
    Adamax(beta1~, beta2~, epsilon~, decay~) => {
      let first = self.slot(v, 0)
      let norm = self.slot(v, 1)
      let m = blend(first.value(), g, beta1)
      let u = norm.value().mul(beta2).maximum(g.abs())
      first.assign(m)
      norm.assign(u)
      let lr = lr / (1.0 + (step - 1) * decay)
      m.div(u.add(epsilon)).mul(-lr / (1.0 - @math.pow(beta1, step)))
    }
    RmsProp(decay~, momentum~, epsilon~, centered~) => {
      let squares = self.slot(v, 0)
      let moments = self.slot(v, 1)
      let s = blend(squares.value(), g.square(), decay)
      squares.assign(s)
      let denominator = if centered {
        let means = self.slot(v, 2)
        let m = blend(means.value(), g, decay)
        means.assign(m)
        // tfjs subtracts epsilon, which gives NaN for small gradients.
        s.sub(m.square()).add(epsilon)
      } else {
        s.add(epsilon)
      }
      let m = moments
        .value()
        .mul(momentum)
        .add(g.mul(lr).div(denominator.sqrt()))
      moments.assign(m)
      m.neg()
    }
  }
  v.assign(v.value().add(delta))
}

///|
/// Disposes the accumulators.
pub fn Optimizer::dispose(self : Optimizer) -> Unit {
  for _, slots in self.slots {
    for v in slots {
      v.dispose()
    }
  }
  self.slots.clear()
}

///|
/// The class name and options of the optimizer, with the names of tfjs.
pub fn Optimizer::config(self : Optimizer) -> (String, Map[String, Json]) {
  let config : Map[String, Json] = { "learningRate": self.learning_rate }
  let set = (key, x : Double) => config[key] = Json::number(x)
  let name = match self.rule {
    Sgd => "SGD"
    Momentum(momentum~, nesterov~) => {
      set("momentum", momentum)
      config["useNesterov"] = Json::boolean(nesterov)
      "Momentum"
    }
    Adagrad(initial~) => {
      set("initialAccumulatorValue", initial)
      "Adagrad"
    }
    Adadelta(rho~, epsilon~) => {
      set("rho", rho)
      set("epsilon", epsilon)
      "Adadelta"
    }
    Adam(beta1~, beta2~, epsilon~) => {
      set("beta1", beta1)
      set("beta2", beta2)
      set("epsilon", epsilon)
      "Adam"
    }
    Adamax(beta1~, beta2~, epsilon~, decay~) => {
      set("beta1", beta1)
      set("beta2", beta2)
      set("epsilon", epsilon)
      set("decay", decay)
      "Adamax"
    }
    RmsProp(decay~, momentum~, epsilon~, centered~) => {
      set("decay", decay)
      set("momentum", momentum)
      set("epsilon", epsilon)
      config["centered"] = Json::boolean(centered)
      "RMSProp"
    }
  }
  (name, config)
}

///|
/// The names of the accumulators in saved models.
fn Rule::slot_names(self : Rule) -> Array[String] {
  match self {
    Sgd => []
    Momentum(..) => ["momentum"]
    Adagrad(..) => ["accumulator"]
    Adadelta(..) => ["accum_grad", "accum_var"]
    Adam(..) | Adamax(..) => ["m", "v"]
    RmsProp(centered=false, ..) => ["rms", "momentum"]
    RmsProp(..) => ["rms", "momentum", "mg"]
  }
}

///|
/// What the optimizer has to remember to continue later: the number of updates and, if
/// there were any, the accumulators of the given variables. The names are those of
/// tfjs. The accumulators are not copied.
pub fn Optimizer::state(
  self : Optimizer,
  variables : Array[(String, Variable)],
) -> Array[(String, Tensor)] raise TfError {
  let state = [("iter", scalar(self.iterations.to_double(), dtype=I32))]
  if self.iterations > 0 {
    for i, slot in self.rule.slot_names() {
      for pair in variables {
        let (name, v) = pair
        guard self.slots.get(v.name) is Some(slots) && slots.length() > i else {
          raise InvalidArgument("the optimizer has not updated \{name} yet")
        }
        state.push(("\{name}/\{slot}", slots[i].value()))
      }
    }
  }
  state
}

///|
/// Restores the values from `state`, which must be in the same order.
pub fn Optimizer::set_state(
  self : Optimizer,
  variables : Array[Variable],
  state : Array[Tensor],
) -> Unit raise TfError {
  guard state is [iterations, .. values] else {
    raise InvalidArgument("the state of the optimizer is empty")
  }
  let slots = self.rule.slot_names().length()
  let n = variables.length()
  guard values.length() == 0 || values.length() == n * slots else {
    raise InvalidArgument(
      "the optimizer needs \{n * slots} accumulators, but got \{values.length()}",
    )
  }
  for i, value in values {
    let v = variables[i % n]
    guard value.shape == v.shape() else {
      raise ShapeMismatch(
        "accumulator \{i} does not have the shape of its variable",
      )
    }
  }
  for i, value in values {
    self.slot(variables[i % n], i / n).assign(value)
  }
  self.iterations = iterations.item().to_int()
}
