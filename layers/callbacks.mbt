///|
/// Functions to be called while a model is trained. They come from `Callback::new` or
/// `early_stopping` and are passed to `Model::fit` and its variants.
struct Callback {
  train_begin : () -> Unit raise
  train_end : () -> Unit raise
  epoch_begin : (Int32) -> Unit raise
  epoch_end : (Int32, Logs) -> Bool raise
  batch_begin : (Int32) -> Unit raise
  batch_end : (Int32, Logs) -> Bool raise
}

///|
/// Functions for the beginning and end of the training, of every epoch and of every
/// batch. They get the number of the epoch or batch, counted from 0.
///
/// At the end of an epoch or a batch, they get the loss and metrics and decide whether to
/// go on. The logs of a batch contain its number and size, too. What a function adds to
/// the logs of an epoch becomes part of the history.
pub fn Callback::new(
  on_train_begin~ : () -> Unit raise = () => (),
  on_train_end~ : () -> Unit raise = () => (),
  on_epoch_begin~ : (Int32) -> Unit raise = _ => (),
  on_epoch_end~ : (Int32, Logs) -> Bool raise = (_, _) => true,
  on_batch_begin~ : (Int32) -> Unit raise = _ => (),
  on_batch_end~ : (Int32, Logs) -> Bool raise = (_, _) => true,
) -> Callback {
  {
    train_begin: on_train_begin,
    train_end: on_train_end,
    epoch_begin: on_epoch_begin,
    epoch_end: on_epoch_end,
    batch_begin: on_batch_begin,
    batch_end: on_batch_end,
  }
}

///|
/// Which values of a metric are better.
pub(all) enum Goal {
  /// Larger ones for accuracies, else smaller ones
  Auto
  Smallest
  Largest
}

///|
/// Stops the training when `monitor` has not improved by more than `min_delta` for
/// `patience` epochs. Nothing worse than `baseline` counts as an improvement.
pub fn early_stopping(
  monitor~ : String = "val_loss",
  min_delta~ : Double = 0,
  patience~ : Int32 = 0,
  goal~ : Goal = Auto,
  baseline? : Double,
) -> Callback {
  let larger = match goal {
    Auto => monitor.contains("acc")
    Smallest => false
    Largest => true
  }
  let start = match baseline {
    Some(b) => b
    None => if larger { -1.0 / 0.0 } else { 1.0 / 0.0 }
  }
  let min_delta = min_delta.abs()
  let mut best = start
  let mut wait = 0
  Callback::new(
    on_train_begin=() => {
      best = start
      wait = 0
    },
    on_epoch_end=(_, logs) => {
      guard logs.get(monitor) is Some(value) else {
        raise @tf.TfError::InvalidArgument(
          "Metric for early_stopping \{monitor} is not available. Available metrics are: \{logs.keys().collect().join(", ")}",
        )
      }
      if (if larger {
          value - min_delta > best
        } else {
          value + min_delta < best
        }) {
        best = value
        wait = 0
        true
      } else {
        wait += 1
        wait < patience
      }
    },
  )
}

///|
/// Lets other tasks run from time to time during long computations. Backends that compute
/// right away never wait for their results, so nothing else would get a chance.
priv struct Pace {
  mut last : Int64
}

///|
fn Pace::new() -> Pace {
  { last: @async.now(), }
}

///|
async fn Pace::rest(self : Pace) -> Unit {
  // Browsers make every pause last some milliseconds, so not after each small batch.
  if @async.now() - self.last >= 20 {
    @async.pause()
    self.last = @async.now()
  }
}

///|
/// The part of training that does not depend on where the data comes from: epochs,
/// callbacks and the history.
priv struct Progress {
  names : Array[String]
  callbacks : Array[Callback]
  /// The current epoch.
  mut epoch : Int32
  epochs : Int32
  /// How many epochs have ended.
  mut done : Int32
  mut stopped : Bool
  mut mean : LogMean
  history : Map[String, Array[Double]]
}

///|
fn Progress::new(
  names : Array[String],
  callbacks : Array[Callback],
  epochs : Int32,
  initial_epoch : Int32,
) -> Progress raise {
  for c in callbacks {
    (c.train_begin)()
  }
  {
    names,
    callbacks,
    epoch: initial_epoch,
    epochs,
    done: 0,
    stopped: false,
    mean: LogMean::new(names),
    history: Map([]),
  }
}

///|
fn Progress::goes_on(self : Progress) -> Bool {
  !self.stopped && self.epoch < self.epochs
}

///|
fn Progress::begin_epoch(self : Progress) -> Unit raise {
  self.mean = LogMean::new(self.names)
  for c in self.callbacks {
    (c.epoch_begin)(self.epoch)
  }
}

///|
fn Progress::begin_batch(self : Progress, batch : Int32) -> Unit raise {
  for c in self.callbacks {
    (c.batch_begin)(batch)
  }
}

///|
/// Returns the logs of the batch.
fn Progress::end_batch(
  self : Progress,
  batch : Int32,
  values : Array[Double],
  size : Int32,
) -> Logs raise {
  self.mean.add(values, size)
  let logs : Logs = { "batch": batch.to_double(), "size": size.to_double() }
  for i, name in self.names {
    logs[name] = values[i]
  }
  for c in self.callbacks {
    if !(c.batch_end)(batch, logs) {
      self.stopped = true
    }
  }
  logs
}

///|
/// Returns the logs of the epoch, which are added to the history in `next_epoch`.
fn Progress::end_epoch(self : Progress, validation : Logs?) -> Logs raise {
  let logs = self.mean.logs()
  if validation is Some(values) {
    for name, v in values {
      logs["val_\{name}"] = v
    }
  }
  for c in self.callbacks {
    if !(c.epoch_end)(self.epoch, logs) {
      self.stopped = true
    }
  }
  logs
}

///|
fn Progress::next_epoch(self : Progress, logs : Logs) -> Unit {
  for name, v in logs {
    self.history.get_or_init(name, () => []).push(v)
  }
  self.epoch += 1
  self.done += 1
}

///|
fn Progress::finish(self : Progress) -> History raise {
  for c in self.callbacks {
    (c.train_end)()
  }
  { epochs: self.done, values: self.history, }
}
