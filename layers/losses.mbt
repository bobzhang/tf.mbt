///|
/// What training minimizes. Every loss gets the targets and the predictions, and is
/// averaged over the batch.
pub(all) enum Loss {
  MeanSquaredError
  MeanAbsoluteError
  MeanAbsolutePercentageError
  MeanSquaredLogarithmicError
  Hinge
  SquaredHinge
  CategoricalHinge
  LogCosh
  /// For one-hot targets and probabilities.
  CategoricalCrossentropy
  /// For class indices and probabilities.
  SparseCategoricalCrossentropy
  /// For targets of 0 or 1 and probabilities.
  BinaryCrossentropy
  KullbackLeiblerDivergence
  Poisson
  CosineProximity
  /// A function of the targets and predictions, giving one value for each sample.
  CustomLoss((@tf.Tensor, @tf.Tensor) -> @tf.Tensor raise @tf.TfError)
}

///|
fn check_same(y : @tf.Tensor, p : @tf.Tensor) -> Unit raise @tf.TfError {
  guard y.shape == p.shape else {
    raise ShapeMismatch(
      "targets of shape \{show_shape(y.shape)} do not match the output \{show_shape(p.shape)}",
    )
  }
}

///|
fn l2_normalize(x : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  x.div(x.square().sum(axis=[-1], keep_dims=true).maximum(epsilon).sqrt())
}

///|
/// The loss of every sample.
pub fn Loss::apply(
  self : Loss,
  targets : @tf.Tensor,
  predictions : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  let p = predictions
  if self is CustomLoss(f) {
    return f(targets, p)
  }
  if self is SparseCategoricalCrossentropy {
    let classes = p.shape[p.rank() - 1]
    guard targets.size() * classes == p.size() else {
      raise ShapeMismatch(
        "expected a class index for each of the predictions \{show_shape(p.shape)}, but got \{show_shape(targets.shape)}",
      )
    }
    let y = targets.flatten().cast(I32).one_hot(classes).reshape(p.shape)
    return CategoricalCrossentropy.apply(
      y,
      p.clip_by_value(epsilon, 1.0 - epsilon),
    )
  }
  check_same(targets, p)
  let y = targets.cast(F32)
  let largest = 3.4028234663852886e38
  match self {
    MeanSquaredError => p.squared_difference(y).mean(axis=[-1])
    MeanAbsoluteError => p.sub(y).abs().mean(axis=[-1])
    MeanAbsolutePercentageError =>
      y
      .sub(p)
      .div(y.abs().clip_by_value(epsilon, largest))
      .abs()
      .mean(axis=[-1])
      .mul(100.0)
    MeanSquaredLogarithmicError => {
      let log = (x : @tf.Tensor) => {
        x.clip_by_value(epsilon, largest).add(1.0).log()
      }
      log(p).squared_difference(log(y)).mean(axis=[-1])
    }
    Hinge => @tf.scalar(1).sub(y.mul(p)).maximum(0.0).mean(axis=[-1])
    SquaredHinge =>
      @tf.scalar(1).sub(y.mul(p)).maximum(0.0).square().mean(axis=[-1])
    CategoricalHinge => {
      let pos = y.mul(p).sum(axis=[-1])
      let neg = @tf.scalar(1).sub(y).mul(p).max(axis=[-1])
      neg.sub(pos).add(1.0).maximum(0.0)
    }
    LogCosh => {
      let d = p.sub(y)
      d.add(d.mul(-2.0).softplus()).sub(@math.ln(2)).mean(axis=[-1])
    }
    CategoricalCrossentropy =>
      p
      .div(p.sum(axis=[-1], keep_dims=true))
      .clip_by_value(epsilon, 1.0 - epsilon)
      .log()
      .mul(y)
      .sum(axis=[-1])
      .neg()
    BinaryCrossentropy => {
      let p = p.clip_by_value(epsilon, 1.0 - epsilon)
      let logits = p.div(@tf.scalar(1).sub(p)).log()
      @tf.sigmoid_cross_entropy(y, logits, reduction=NoReduction).mean(axis=[-1])
    }
    KullbackLeiblerDivergence =>
      y
      .clip_by_value(epsilon, 1)
      .div(p.clip_by_value(epsilon, 1))
      .log()
      .mul(y)
      .sum(axis=[-1])
    Poisson => p.sub(p.add(epsilon).log().mul(y)).mean(axis=[-1])
    CosineProximity => l2_normalize(y).mul(l2_normalize(p)).sum(axis=[-1]).neg()
    SparseCategoricalCrossentropy | CustomLoss(_) => panic()
  }
}

///|
/// Values to report during training and evaluation.
pub(all) enum Metric {
  /// The accuracy that suits the loss.
  Accuracy
  BinaryAccuracy
  CategoricalAccuracy
  SparseCategoricalAccuracy
  Precision
  Recall
  R2Score
  LossMetric(String, Loss)
}

///|
fn Metric::name(self : Metric) -> String {
  match self {
    Accuracy => "acc"
    BinaryAccuracy => "binaryAccuracy"
    CategoricalAccuracy => "categoricalAccuracy"
    SparseCategoricalAccuracy => "sparseCategoricalAccuracy"
    Precision => "precision"
    Recall => "recall"
    R2Score => "r2Score"
    LossMetric(name, _) => name
  }
}

///|
/// Picks the kind of accuracy like tfjs, by the loss and shape of the output.
fn Metric::resolve(
  self : Metric,
  loss : Loss,
  output_shape : Array[Int32],
) -> Metric {
  match (self, loss) {
    (Accuracy, _) if output_shape[output_shape.length() - 1] == 1 =>
      BinaryAccuracy
    (Accuracy, BinaryCrossentropy) => BinaryAccuracy
    (Accuracy, SparseCategoricalCrossentropy) => SparseCategoricalAccuracy
    (Accuracy, _) => CategoricalAccuracy
    _ => self
  }
}

///|
/// Computes the metric, as a scalar or with one value for each sample.
pub fn Metric::apply(
  self : Metric,
  targets : @tf.Tensor,
  predictions : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  let (y, p) = (targets, predictions)
  let count = (truth : Double, guess : Double) => {
    y.equal(truth).logical_and(p.equal(guess)).sum().cast(F32)
  }
  match self {
    Accuracy | CategoricalAccuracy => {
      check_same(y, p)
      y.arg_max(axis=-1).equal(p.arg_max(axis=-1)).cast(F32)
    }
    BinaryAccuracy => {
      check_same(y, p)
      y.equal(p.greater(0.5).cast(F32)).mean(axis=[-1])
    }
    SparseCategoricalAccuracy => {
      let guess = p.arg_max(axis=-1)
      guess.equal(y.reshape(guess.shape).cast(I32)).cast(F32)
    }
    Precision => {
      let hits = count(1, 1)
      hits.div_no_nan(hits.add(count(0, 1)))
    }
    Recall => {
      let hits = count(1, 1)
      hits.div_no_nan(hits.add(count(1, 0)))
    }
    R2Score => {
      check_same(y, p)
      let y = y.cast(F32)
      let residuals = y.squared_difference(p).sum()
      @tf.scalar(1).sub(residuals.div(y.squared_difference(y.mean()).sum()))
    }
    LossMetric(_, loss) => loss.apply(y, p)
  }
}

///|
/// The name in saved models.
fn Loss::id(self : Loss) -> String raise @tf.TfError {
  match self {
    MeanSquaredError => "mean_squared_error"
    MeanAbsoluteError => "mean_absolute_error"
    MeanAbsolutePercentageError => "mean_absolute_percentage_error"
    MeanSquaredLogarithmicError => "mean_squared_logarithmic_error"
    Hinge => "hinge"
    SquaredHinge => "squared_hinge"
    CategoricalHinge => "categorical_hinge"
    LogCosh => "logcosh"
    CategoricalCrossentropy => "categorical_crossentropy"
    SparseCategoricalCrossentropy => "sparse_categorical_crossentropy"
    BinaryCrossentropy => "binary_crossentropy"
    KullbackLeiblerDivergence => "kullback_leibler_divergence"
    Poisson => "poisson"
    CosineProximity => "cosine_proximity"
    CustomLoss(_) =>
      raise Unsupported("the training with a custom loss cannot be saved")
  }
}

///|
fn Loss::from_id(name : String) -> Loss raise @tf.TfError {
  match name {
    "mean_squared_error" | "meanSquaredError" | "mse" | "MSE" =>
      MeanSquaredError
    "mean_absolute_error" | "meanAbsoluteError" | "mae" | "MAE" =>
      MeanAbsoluteError
    "mean_absolute_percentage_error"
    | "meanAbsolutePercentageError"
    | "mape"
    | "MAPE" => MeanAbsolutePercentageError
    "mean_squared_logarithmic_error" | "meanSquaredLogarithmicError" =>
      MeanSquaredLogarithmicError
    "hinge" => Hinge
    "squared_hinge" | "squaredHinge" => SquaredHinge
    "categorical_hinge" | "categoricalHinge" => CategoricalHinge
    "logcosh" | "logCosh" | "log_cosh" => LogCosh
    "categorical_crossentropy" | "categoricalCrossentropy" =>
      CategoricalCrossentropy
    "sparse_categorical_crossentropy" | "sparseCategoricalCrossentropy" =>
      SparseCategoricalCrossentropy
    "binary_crossentropy" | "binaryCrossentropy" => BinaryCrossentropy
    "kullback_leibler_divergence" | "kullbackLeiblerDivergence" =>
      KullbackLeiblerDivergence
    "poisson" => Poisson
    "cosine_proximity" | "cosineProximity" | "cosine" => CosineProximity
    _ => raise Unsupported("Unknown loss: \{name}")
  }
}

///|
fn Metric::id(self : Metric) -> String raise @tf.TfError {
  match self {
    Accuracy => "accuracy"
    LossMetric(_, loss) => loss.id()
    _ => snake_case(self.name())
  }
}

///|
fn Metric::from_id(name : String) -> Metric raise @tf.TfError {
  match name {
    "acc" | "accuracy" => Accuracy
    "binary_accuracy" | "binaryAccuracy" => BinaryAccuracy
    "categorical_accuracy" | "categoricalAccuracy" => CategoricalAccuracy
    "sparse_categorical_accuracy" | "sparseCategoricalAccuracy" =>
      SparseCategoricalAccuracy
    "precision" => Precision
    "recall" => Recall
    "r2_score" | "r2Score" => R2Score
    _ => LossMetric(camel_case(name), Loss::from_id(name))
  }
}
