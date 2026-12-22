///|
/// Prepares the model for training. There is one loss for all outputs, or one for each
/// of them; their sum is minimized.
pub fn Model::compile(
  self : Model,
  optimizer~ : @tf.Optimizer,
  loss~ : Array[Loss],
  metrics~ : Array[Metric] = [],
) -> Unit raise @tf.TfError {
  let n = self.outputs.length()
  let losses = if loss is [l] { Array::make(n, l) } else { loss }
  guard losses.length() == n else {
    raise InvalidArgument("expected 1 or \{n} losses, but got \{loss.length()}")
  }
  self.training = Some({ optimizer, losses, metrics, })
}

///|
/// Values of the loss and metrics by name.
pub type Logs = Map[String, Double]

///|
/// The logs of all epochs.
pub struct History {
  /// The number of epochs, which is smaller than requested if a callback stopped.
  epochs : Int32
  values : Map[String, Array[Double]]
}

///|
/// The names of the logs, as in tfjs.
fn Model::log_names(self : Model, t : Training) -> Array[String] {
  let names = ["loss"]
  let n = self.outputs.length()
  if n > 1 {
    for i in 0..<n {
      names.push("output\{i + 1}_loss")
    }
  }
  for i in 0..<n {
    for m in t.metrics {
      let name = m.name()
      names.push(if n > 1 { "output\{i + 1}_\{name}" } else { name })
    }
  }
  names
}

///|
fn Model::compiled(self : Model) -> Training raise @tf.TfError {
  guard self.training is Some(t) else {
    raise InvalidArgument(
      "You must compile a model before training/testing. Use Model::compile.",
    )
  }
  t
}

///|
/// Computes the loss, and appends it, its parts and the metrics to `logs`. These are
/// kept tensors: reading their values here would make a GPU wait in every step.
///
/// `weights` has the weights of the samples for each output, or nothing.
fn Model::total_loss(
  self : Model,
  t : Training,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
  weights : Array[@tf.Tensor?],
  training : Bool,
  logs : Array[@tf.Tensor],
) -> @tf.Tensor raise @tf.TfError {
  let outputs = self.call(xs, training~)
  let mut total = @tf.scalar(0)
  let parts = []
  for i, p in outputs {
    let loss = t.losses[i].apply(ys[i], p)
    let loss = if weights.get(i) is Some(Some(w)) { loss.mul(w) } else { loss }
    let loss = loss.mean()
    parts.push(loss)
    total = if i == 0 { loss } else { total.add(loss) }
  }
  if training {
    for w in self.trainable_weights() {
      if w.regularizer is Some(r) {
        total = total.add(r.apply(w.variable.value()))
      }
    }
  }
  @tf.no_grad(() => {
    logs.push(total.clone().keep())
    if outputs.length() > 1 {
      for part in parts {
        logs.push(part.clone().keep())
      }
    }
    for i, p in outputs {
      for m in t.metrics {
        let m = m.resolve(t.losses[i], self.outputs[i].shape)
        logs.push(m.apply(ys[i], p).mean().keep())
      }
    }
  })
  total
}

///|
/// Joins the logs of a batch to a vector.
fn join_logs(logs : Array[@tf.Tensor]) -> @tf.Tensor raise @tf.TfError {
  let joined = @tf.stack(logs)
  for log in logs {
    log.dispose()
  }
  joined
}

///|
/// Updates the weights. Returns the loss and metrics as a vector.
fn Model::train_step(
  self : Model,
  t : Training,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
  weights : Array[@tf.Tensor?],
) -> @tf.Tensor raise {
  let trainable = self.trainable_weights()
  guard trainable.length() > 0 else {
    raise @tf.TfError::InvalidArgument("the model has no trainable weights")
  }
  @tf.tidy(() => {
    let logs = []
    t.optimizer.minimize(
      () => self.total_loss(t, xs, ys, weights, true, logs),
      variables=trainable.map(w => w.variable),
    )
    |> ignore
    for w in trainable {
      if w.constraint is Some(c) {
        w.variable.assign(c.apply(w.variable.value()))
      }
    }
    join_logs(logs)
  })
}

///|
/// The loss and metrics as a vector.
fn Model::test_step(
  self : Model,
  t : Training,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
) -> @tf.Tensor raise @tf.TfError {
  @tf.no_grad(() => {
    let logs = []
    self.total_loss(t, xs, ys, [], false, logs) |> ignore
    join_logs(logs)
  })
}

///|
fn check_samples(
  xs : Array[@tf.Tensor],
  what : String,
  expected : Int32,
) -> Int32 raise @tf.TfError {
  guard xs.length() == expected else {
    raise InvalidArgument(
      "expected \{expected} \{what} tensor(s), but got \{xs.length()}",
    )
  }
  let n = if xs[0].rank() == 0 { 0 } else { xs[0].shape[0] }
  for x in xs {
    guard x.rank() > 0 && x.shape[0] == n && n > 0 else {
      raise ShapeMismatch(
        "All \{what} tensors should have the same, positive number of samples. Got shape \{show_shape(x.shape)}",
      )
    }
  }
  n
}

///|
fn Model::check_data(
  self : Model,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
) -> Int32 raise @tf.TfError {
  let n = check_samples(xs, "input", self.inputs.length())
  let m = check_samples(ys, "target", self.outputs.length())
  guard n == m else {
    raise ShapeMismatch(
      "Input tensors should have the same number of samples as target tensors. Found \{n} input sample(s) and \{m} target sample(s).",
    )
  }
  n
}

///|
/// Updates the weights with a single batch. Returns the loss and metrics.
pub fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] Model::train_on_batch(
  self : Model,
  x : X,
  y : Y,
) -> Logs raise {
  let t = self.compiled()
  let (xs, ys) = (x.tensors(), y.tensors())
  self.check_data(xs, ys) |> ignore
  let step = self.train_step(t, xs, ys, [])
  let values = step.data()
  step.dispose()
  let logs : Logs = Map([])
  for i, name in self.log_names(t) {
    logs[name] = values[i]
  }
  logs
}

///|
fn batch_count(samples : Int32, batch_size : Int32) -> Int32 {
  (samples + batch_size - 1) / batch_size
}

///|
fn narrow_all(
  xs : Array[@tf.Tensor],
  start : Int32,
  size : Int32,
) -> Array[@tf.Tensor] raise @tf.TfError {
  xs.map(x => x.narrow(0, start~, end=start + size))
}

///|
/// Averages the logs of batches, weighted by their number of samples.
priv struct LogMean {
  names : Array[String]
  sums : Array[Double]
  mut samples : Int32
}

///|
fn LogMean::new(names : Array[String]) -> LogMean {
  { names, sums: Array::make(names.length(), 0), samples: 0, }
}

///|
fn LogMean::add(
  self : LogMean,
  values : Array[Double],
  samples : Int32,
) -> Unit {
  for i, v in values {
    self.sums[i] += v * samples.to_double()
  }
  self.samples += samples
}

///|
fn LogMean::logs(self : LogMean) -> Logs {
  let logs : Logs = Map([])
  for i, name in self.names {
    logs[name] = self.sums[i] / self.samples.to_double()
  }
  logs
}

///|
/// A pass over data to evaluate a model on. `fit` and `evaluate` exist in two versions
/// that only differ in how they read results from the backend; this and `Fit` are what
/// they share.
priv struct Evaluation {
  model : Model
  training : Training
  xs : Array[@tf.Tensor]
  ys : Array[@tf.Tensor]
  samples : Int32
  batch_size : Int32
}

///|
fn Evaluation::new(
  model : Model,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
  batch_size : Int32,
) -> Evaluation raise @tf.TfError {
  let training = model.compiled()
  let samples = model.check_data(xs, ys)
  guard batch_size > 0 else {
    raise InvalidArgument("batch_size must be positive")
  }
  { model, training, xs, ys, samples, batch_size, }
}

///|
fn Evaluation::batches(self : Evaluation) -> Int32 {
  batch_count(self.samples, self.batch_size)
}

///|
/// The logs of a batch and its size.
fn Evaluation::step(
  self : Evaluation,
  batch : Int32,
) -> (@tf.Tensor, Int32) raise @tf.TfError {
  let start = batch * self.batch_size
  let size = Int32::min(self.batch_size, self.samples - start)
  let logs = @tf.tidy(() => {
    self.model.test_step(
      self.training,
      narrow_all(self.xs, start, size),
      narrow_all(self.ys, start, size),
    )
  })
  (logs, size)
}

///|
fn Evaluation::mean(self : Evaluation) -> LogMean {
  LogMean::new(self.model.log_names(self.training))
}

///|
/// Weights of the classes of an output by their numbers. The loss of a sample is
/// multiplied by the weight of its class, for example to make up for classes that are
/// rare in the data. An empty map leaves the loss as it is.
pub type ClassWeights = Map[Int32, Double]

///|
/// The class of each sample. Targets are the classes themselves or have a column for each
/// of them.
fn classes_of(y : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  match y.shape {
    [_] => y.clone()
    [n, 1] => y.reshape([n])
    [_, _] => y.arg_max(axis=1)
    _ =>
      raise InvalidArgument(
        "Unexpected rank of target (y) tensor (\{y.rank()}) during handling of class weights. The rank is expected to be 1 or 2.",
      )
  }
}

///|
fn weights_of(
  classes : Array[Double],
  weights : ClassWeights,
) -> @tf.Tensor raise @tf.TfError {
  let all = []
  for c in classes {
    guard weights.get(c.to_int()) is Some(w) else {
      raise InvalidArgument(
        "class_weights must contain all classes in the training data. The class \{c} exists in the data but not in class_weights",
      )
    }
    all.push(w)
  }
  @tf.tensor(all)
}

///|
fn Model::check_class_weights(
  self : Model,
  weights : Array[ClassWeights],
) -> Unit raise @tf.TfError {
  guard weights.length() is 0 || weights.length() == self.outputs.length() else {
    raise InvalidArgument(
      "class_weights has \{weights.length()} element(s), but the model has \{self.outputs.length()} output(s)",
    )
  }
}

///|
/// The weights of the samples for each output.
fn sample_weights(
  ys : Array[@tf.Tensor],
  weights : Array[ClassWeights],
) -> Array[@tf.Tensor?] raise @tf.TfError {
  weights.mapi((i, w) => {
    if w.is_empty() {
      None
    } else {
      Some(@tf.tidy(() => weights_of(classes_of(ys[i]).data(), w)))
    }
  })
}

///|
async fn sample_weights_async(
  ys : Array[@tf.Tensor],
  weights : Array[ClassWeights],
) -> Array[@tf.Tensor?] {
  let all = []
  for i, w in weights {
    if w.is_empty() {
      all.push(None)
    } else {
      let classes = classes_of(ys[i])
      defer classes.dispose()
      all.push(Some(weights_of(classes.read_data(), w)))
    }
  }
  all
}

///|
/// Training with data in tensors.
priv struct Fit {
  model : Model
  training : Training
  xs : Array[@tf.Tensor]
  ys : Array[@tf.Tensor]
  /// Number of samples used for training.
  samples : Int32
  batch_size : Int32
  /// Shuffles the samples.
  random : @random.Rand?
  mut order : Array[Int32]
  mut weights : Array[@tf.Tensor?]
  validation : Evaluation?
  /// Tensors made for the validation.
  owned : Array[@tf.Tensor]
}

///|
fn Fit::new(
  model : Model,
  xs : Array[@tf.Tensor],
  ys : Array[@tf.Tensor],
  batch_size : Int32,
  shuffle : Bool,
  seed : Int32?,
  validation_split : Double,
  validation_data : (Array[@tf.Tensor], Array[@tf.Tensor])?,
  class_weights : Array[ClassWeights],
) -> Fit raise @tf.TfError {
  let training = model.compiled()
  let total = model.check_data(xs, ys)
  model.check_class_weights(class_weights)
  guard batch_size > 0 && validation_split >= 0 && validation_split < 1 else {
    raise InvalidArgument(
      "batch_size must be positive and validation_split in [0, 1)",
    )
  }
  let samples = (total.to_double() * (1.0 - validation_split)).floor().to_int()
  guard samples > 0 else {
    raise InvalidArgument("validation_split leaves no samples")
  }
  let owned = []
  let validation = match validation_data {
    Some((vx, vy)) => Some(Evaluation::new(model, vx, vy, batch_size))
    None if samples < total => {
      let vx = narrow_all(xs, samples, total - samples)
      let vy = narrow_all(ys, samples, total - samples)
      owned.append(vx)
      owned.append(vy)
      Some(Evaluation::new(model, vx, vy, batch_size))
    }
    None => None
  }
  let random = if !shuffle {
    None
  } else {
    match seed {
      Some(s) =>
        Some(@random.Rand::pcg(s.to_int64().reinterpret_as_uint64(), 1))
      None => Some(shuffle_random)
    }
  }
  {
    model,
    training,
    xs,
    ys,
    samples,
    batch_size,
    random,
    order: [],
    weights: [],
    validation,
    owned,
  }
}

///|
/// Changes the order of the samples for a new epoch.
fn Fit::shuffle(self : Fit) -> Unit {
  if self.random is Some(random) {
    let order = Array::makei(self.samples, i => i)
    random.shuffle(self.samples, (i, j) => order.swap(i, j))
    self.order = order
  }
}

///|
fn Fit::batches(self : Fit) -> Int32 {
  batch_count(self.samples, self.batch_size)
}

///|
/// Trains on a batch. Returns its logs and its size.
fn Fit::step(self : Fit, batch : Int32) -> (@tf.Tensor, Int32) raise {
  let start = batch * self.batch_size
  let size = Int32::min(self.batch_size, self.samples - start)
  let logs = @tf.tidy(() => {
    let take : (@tf.Tensor) -> @tf.Tensor raise @tf.TfError = if self.random
      is Some(_) {
      let ids = @tf.tensor(self.order[start:start + size].to_owned())
      x => x.gather(ids)
    } else {
      x => x.narrow(0, start~, end=start + size)
    }
    self.model.train_step(
      self.training,
      self.xs.map(take),
      self.ys.map(take),
      self.weights.map(w => {
        match w {
          Some(w) => Some(take(w))
          None => None
        }
      }),
    )
  })
  (logs, size)
}

///|
fn Fit::dispose(self : Fit) -> Unit {
  for x in self.owned {
    x.dispose()
  }
  for w in self.weights {
    if w is Some(w) {
      w.dispose()
    }
  }
}

///|
/// Trains the model for a fixed number of passes over the data.
///
/// `x` and `y` are tensors, or arrays or tuples of them for models with several inputs
/// or outputs. `validation_split` sets the last part of the data apart to compute
/// `val_` logs; `validation_data` gives other data for this purpose.
///
/// After every epoch, `on_epoch_end` gets its number and logs and decides whether to go
/// on; `callbacks` can do more. `class_weights` has the weights of the classes for each
/// output. To continue an earlier training, set `initial_epoch`; `epochs` is the number
/// of the epoch to stop at.
///
/// Use `fit_async` with a GPU.
pub fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] Model::fit(
  self : Model,
  x : X,
  y : Y,
  epochs~ : Int32 = 1,
  batch_size~ : Int32 = 32,
  shuffle~ : Bool = true,
  seed? : Int32,
  validation_split~ : Double = 0,
  validation_data? : (Array[@tf.Tensor], Array[@tf.Tensor]),
  class_weights~ : Array[ClassWeights] = [],
  initial_epoch~ : Int32 = 0,
  callbacks~ : Array[Callback] = [],
  on_epoch_end~ : (Int32, Logs) -> Bool raise = (_, _) => true,
) -> History raise {
  let fit = Fit::new(
    self,
    x.tensors(),
    y.tensors(),
    batch_size,
    shuffle,
    seed,
    validation_split,
    validation_data,
    class_weights,
  )
  defer fit.dispose()
  fit.weights = sample_weights(fit.ys, class_weights)
  let names = self.log_names(fit.training)
  let progress = Progress::new(names, callbacks, epochs, initial_epoch)
  while progress.goes_on() {
    progress.begin_epoch()
    fit.shuffle()
    let mut batch = 0
    while batch < fit.batches() && !progress.stopped {
      progress.begin_batch(batch)
      let (logs, size) = fit.step(batch)
      defer logs.dispose()
      progress.end_batch(batch, logs.data(), size) |> ignore
      batch += 1
    }
    let validation = match fit.validation {
      Some(e) if batch == fit.batches() => Some(e.run())
      _ => None
    }
    let logs = progress.end_epoch(validation)
    if !on_epoch_end(progress.epoch, logs) {
      progress.stopped = true
    }
    progress.next_epoch(logs)
  }
  progress.finish()
}

///|
/// `fit` without blocking the thread: other tasks, such as updating a page, run between
/// batches. It also is much faster on backends like WebGPU, which can only be read
/// efficiently this way.
///
/// Its own two functions may wait for something, other than those in `callbacks`.
pub async fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] Model::fit_async(
  self : Model,
  x : X,
  y : Y,
  epochs~ : Int32 = 1,
  batch_size~ : Int32 = 32,
  shuffle~ : Bool = true,
  seed? : Int32,
  validation_split~ : Double = 0,
  validation_data? : (Array[@tf.Tensor], Array[@tf.Tensor]),
  class_weights~ : Array[ClassWeights] = [],
  initial_epoch~ : Int32 = 0,
  callbacks~ : Array[Callback] = [],
  on_batch_end~ : async (Int32, Logs) -> Bool = (_, _) => true,
  on_epoch_end~ : async (Int32, Logs) -> Bool = (_, _) => true,
) -> History {
  let fit = Fit::new(
    self,
    x.tensors(),
    y.tensors(),
    batch_size,
    shuffle,
    seed,
    validation_split,
    validation_data,
    class_weights,
  )
  defer fit.dispose()
  fit.weights = sample_weights_async(fit.ys, class_weights)
  let names = self.log_names(fit.training)
  let progress = Progress::new(names, callbacks, epochs, initial_epoch)
  let pace = Pace::new()
  while progress.goes_on() {
    progress.begin_epoch()
    fit.shuffle()
    let mut batch = 0
    while batch < fit.batches() && !progress.stopped {
      progress.begin_batch(batch)
      let (logs, size) = fit.step(batch)
      defer logs.dispose()
      let logs = progress.end_batch(batch, logs.read_data(), size)
      if !on_batch_end(batch, logs) {
        progress.stopped = true
      }
      batch += 1
      pace.rest()
    }
    let validation = match fit.validation {
      Some(e) if batch == fit.batches() => Some(e.run_async())
      _ => None
    }
    let logs = progress.end_epoch(validation)
    if !on_epoch_end(progress.epoch, logs) {
      progress.stopped = true
    }
    progress.next_epoch(logs)
  }
  progress.finish()
}

///|
let shuffle_random : @random.Rand = @random.Rand()

///|
fn Evaluation::run(self : Evaluation) -> Logs raise @tf.TfError {
  let mean = self.mean()
  for batch in 0..<self.batches() {
    let (logs, size) = self.step(batch)
    defer logs.dispose()
    mean.add(logs.data(), size)
  }
  mean.logs()
}

///|
async fn Evaluation::run_async(self : Evaluation) -> Logs {
  let mean = self.mean()
  let pace = Pace::new()
  for batch in 0..<self.batches() {
    let (logs, size) = self.step(batch)
    defer logs.dispose()
    mean.add(logs.read_data(), size)
    pace.rest()
  }
  mean.logs()
}

///|
/// The loss and metrics for data that is not used for training. As in tfjs, the loss
/// does not include the penalties of regularizers.
pub fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] Model::evaluate(
  self : Model,
  x : X,
  y : Y,
  batch_size~ : Int32 = 32,
) -> Logs raise @tf.TfError {
  Evaluation::new(self, x.tensors(), y.tensors(), batch_size).run()
}

///|
/// `evaluate` without blocking the thread, see `fit_async`.
pub async fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] Model::evaluate_async(
  self : Model,
  x : X,
  y : Y,
  batch_size~ : Int32 = 32,
) -> Logs {
  Evaluation::new(self, x.tensors(), y.tensors(), batch_size).run_async()
}

///|
/// All outputs of the model, computed in batches.
pub fn[X : @tf.TensorContainer] Model::predict_all(
  self : Model,
  x : X,
  batch_size~ : Int32 = 32,
) -> Array[@tf.Tensor] raise @tf.TfError {
  let xs = x.tensors()
  let n = check_samples(xs, "input", self.inputs.length())
  guard batch_size > 0 else {
    raise InvalidArgument("batch_size must be positive")
  }
  @tf.no_grad(() => {
    let batches = []
    for batch in 0..<batch_count(n, batch_size) {
      let start = batch * batch_size
      let size = Int32::min(batch_size, n - start)
      batches.push(self.call(narrow_all(xs, start, size)))
    }
    Array::makei(self.outputs.length(), i => {
      @tf.concat(batches.map(b => b[i]), axis=0)
    })
  })
}

///|
/// The (first) output of the model, computed in batches.
pub fn[X : @tf.TensorContainer] Model::predict(
  self : Model,
  x : X,
  batch_size~ : Int32 = 32,
) -> @tf.Tensor raise @tf.TfError {
  @tf.tidy(() => self.predict_all(x, batch_size~)[0])
}
