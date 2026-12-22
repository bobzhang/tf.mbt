///|
/// How to combine the losses of all elements.
pub(all) enum Reduction {
  /// Do not combine them.
  NoReduction
  /// Weighted sum divided by the sum of the weights.
  Mean
  Sum
  /// Weighted sum divided by the number of weights that are not 0.
  SumByNonzeroWeights
}

///|
fn check_same_shape(
  a : Tensor,
  b : Tensor,
  what : String,
) -> Unit raise TfError {
  guard a.shape == b.shape else {
    raise ShapeMismatch(
      "Error in \{what}: Shapes \{show_shape(a.shape)} and \{show_shape(b.shape)} must match",
    )
  }
}

///|
/// Weights losses and combines them.
pub fn compute_weighted_loss(
  losses : Tensor,
  weights? : Tensor,
  reduction~ : Reduction = SumByNonzeroWeights,
) -> Tensor raise TfError {
  tidy(() => {
    let weighted = match weights {
      Some(w) => losses.mul(w)
      None => losses
    }
    match (reduction, weights) {
      (NoReduction, _) => weighted
      (Sum, _) => weighted.sum()
      (Mean | SumByNonzeroWeights, None) => weighted.mean()
      (Mean, Some(w)) => {
        let r = weighted.sum().div(w.to_float().sum())
        let repeats = losses.size().to_double() / w.size().to_double()
        if repeats > 1 {
          r.div(repeats)
        } else {
          r
        }
      }
      (SumByNonzeroWeights, Some(w)) => {
        let nonzero = w.broadcast_to(losses.shape).not_equal(0).sum().cast(F32)
        weighted.sum().div(nonzero)
      }
    }
  })
}

///|
/// `|labels - predictions|`
pub fn absolute_difference(
  labels : Tensor,
  predictions : Tensor,
  weights? : Tensor,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "absolute_difference")
    compute_weighted_loss(labels.sub(predictions).abs(), weights?, reduction?)
  })
}

///|
/// `(labels - predictions)^2`
pub fn mean_squared_error(
  labels : Tensor,
  predictions : Tensor,
  weights? : Tensor,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "mean_squared_error")
    compute_weighted_loss(
      labels.squared_difference(predictions),
      weights?,
      reduction?,
    )
  })
}

///|
/// `1 - labels . predictions` along an axis, for vectors of length 1.
pub fn cosine_distance(
  labels : Tensor,
  predictions : Tensor,
  axis : Int32,
  weights? : Tensor,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "cosine_distance")
    let cos = labels.mul(predictions).sum(axis=[axis], keep_dims=true)
    compute_weighted_loss(scalar(1).sub(cos), weights?, reduction?)
  })
}

///|
/// `max(0, 1 - labels * predictions)`, for labels 0 and 1 standing for -1 and 1.
pub fn hinge_loss(
  labels : Tensor,
  predictions : Tensor,
  weights? : Tensor,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "hinge_loss")
    let signs = labels.mul(2.0).sub(1.0)
    compute_weighted_loss(
      scalar(1).sub(signs.mul(predictions)).relu(),
      weights?,
      reduction?,
    )
  })
}

///|
/// Quadratic for errors up to `delta`, linear beyond.
pub fn huber_loss(
  labels : Tensor,
  predictions : Tensor,
  weights? : Tensor,
  delta~ : Double = 1,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "huber_loss")
    let error = predictions.sub(labels).abs()
    let quadratic = error.minimum(delta)
    let linear = error.sub(quadratic)
    compute_weighted_loss(
      quadratic.square().mul(0.5).add(linear.mul(delta)),
      weights?,
      reduction?,
    )
  })
}

///|
/// Cross entropy of binary labels and predicted probabilities.
pub fn log_loss(
  labels : Tensor,
  predictions : Tensor,
  weights? : Tensor,
  epsilon~ : Double = 1.0e-7,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, predictions, "log_loss")
    let on = labels.mul(predictions.add(epsilon).log()).neg()
    let off = scalar(1)
      .sub(labels)
      .mul(scalar(1).sub(predictions).add(epsilon).log())
    compute_weighted_loss(on.sub(off), weights?, reduction?)
  })
}

///|
/// Cross entropy of independent binary labels and logits. Label smoothing moves the
/// labels towards 0.5.
pub fn sigmoid_cross_entropy(
  labels : Tensor,
  logits : Tensor,
  weights? : Tensor,
  label_smoothing~ : Double = 0,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(labels, logits, "sigmoid_cross_entropy")
    let labels = if label_smoothing > 0 {
      labels.mul(1.0 - label_smoothing).add(0.5 * label_smoothing)
    } else {
      labels
    }
    // max(x, 0) - x * z + log(1 + exp(-|x|))
    let losses = logits
      .relu()
      .sub(logits.mul(labels))
      .add(logits.abs().neg().exp().log1p())
    compute_weighted_loss(losses, weights?, reduction?)
  })
}

///|
/// Cross entropy of class probabilities (such as one-hot labels) and logits along the
/// last axis. Label smoothing moves the labels towards the uniform distribution.
pub fn softmax_cross_entropy(
  onehot_labels : Tensor,
  logits : Tensor,
  weights? : Tensor,
  label_smoothing~ : Double = 0,
  reduction? : Reduction,
) -> Tensor raise TfError {
  tidy(() => {
    check_same_shape(onehot_labels, logits, "softmax_cross_entropy")
    let labels = if label_smoothing > 0 {
      let classes = logits.shape[logits.rank() - 1].to_double()
      onehot_labels.mul(1.0 - label_smoothing).add(label_smoothing / classes)
    } else {
      onehot_labels.to_float()
    }
    let losses = logits.log_softmax().mul(labels).sum(axis=[-1]).neg()
    compute_weighted_loss(losses, weights?, reduction?)
  })
}
