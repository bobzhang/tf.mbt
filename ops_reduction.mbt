// Reductions. An omitted (or empty) `axis` means all dimensions.

///|
fn reduce(
  op : @kernel.ReduceOp,
  x : Tensor,
  axis : Array[Int32],
  keep_dims : Bool,
) -> Tensor raise TfError {
  let axes = normalize_axes(axis, x.rank())
  let r = run1(Reduce(op, axes~), [x])
  if keep_dims {
    r.reshape(@kernel.reduced_shape(x.shape, axes, true))
  } else {
    r
  }
}

///|
pub fn Tensor::sum(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Sum, self, axis, keep_dims))
}

///|
pub fn Tensor::prod(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Prod, self, axis, keep_dims))
}

///|
/// The arithmetic mean, always `F32`.
pub fn Tensor::mean(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Mean, self, axis, keep_dims))
}

///|
pub fn Tensor::max(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Max, self, axis, keep_dims))
}

///|
pub fn Tensor::min(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Min, self, axis, keep_dims))
}

///|
/// Whether all elements are true.
pub fn Tensor::all(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(All, self.cast(Bool), axis, keep_dims))
}

///|
/// Whether at least one element is true.
pub fn Tensor::any(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => reduce(Any, self.cast(Bool), axis, keep_dims))
}

///|
/// Index of the (first) largest element along an axis.
pub fn Tensor::arg_max(
  self : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let x = if self.rank() == 0 { self.reshape([1]) } else { self }
    run1(ArgMax(axis=normalize_axis(axis, x.rank())), [x])
  })
}

///|
/// Index of the (first) smallest element along an axis.
pub fn Tensor::arg_min(
  self : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let x = if self.rank() == 0 { self.reshape([1]) } else { self }
    run1(ArgMin(axis=normalize_axis(axis, x.rank())), [x])
  })
}

///|
/// Running sums along an axis. With `exclusive`, every sum leaves out the element at
/// its own position; with `reverse`, sums run from the end.
pub fn Tensor::cumsum(
  self : Tensor,
  axis~ : Int32 = 0,
  exclusive~ : Bool = false,
  reverse~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    run1(Cumsum(axis~, exclusive~, reverse~), [self])
  })
}

///|
/// Running products along an axis; see `cumsum`.
pub fn Tensor::cumprod(
  self : Tensor,
  axis~ : Int32 = 0,
  exclusive~ : Bool = false,
  reverse~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    run1(Cumprod(axis~, exclusive~, reverse~), [self])
  })
}

///|
/// `log(sum(exp(x)))`, computed without overflowing.
pub fn Tensor::log_sum_exp(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let hi = self.max(axis~, keep_dims=true)
    let r = self.sub(hi).exp().sum(axis~, keep_dims=true).log().add(hi)
    if keep_dims {
      r
    } else {
      let axes = normalize_axes(axis, self.rank())
      r.reshape(@kernel.reduced_shape(self.shape, axes, false))
    }
  })
}

///|
/// Mean and variance.
pub fn Tensor::moments(
  self : Tensor,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let x = self.to_float()
    let mean = x.mean(axis~, keep_dims=true)
    let variance = x.sub(mean).square().mean(axis~, keep_dims~)
    (mean.reshape(variance.shape), variance)
  })
}

///|
/// The kinds of norm of a vector or matrix.
pub(all) enum Norm {
  /// Square root of the sum of squares; the Frobenius norm of matrices.
  Euclidean
  /// Sum of absolute values; for matrices, the largest such sum of a column.
  L1
  /// Largest absolute value; for matrices, the largest sum of a row.
  Inf
  /// Smallest absolute value; for matrices, the smallest sum of a row.
  NegInf
}

///|
/// The norm of the vectors (one axis) or matrices (two axes) formed by `axis`. By
/// default, all elements are treated as a single vector.
pub fn Tensor::norm(
  self : Tensor,
  ord~ : Norm = Euclidean,
  axis~ : Array[Int32] = [],
  keep_dims~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let axes = axis.map(a => normalize_axis(a, self.rank()))
    let x = self.abs()
    if ord is Euclidean {
      return x.to_float().square().sum(axis~, keep_dims~).sqrt()
    }
    let r = match axes {
      [rows, cols] => {
        // Keep the dimensions, so that the positions of the axes do not shift.
        let sums = x.sum(
          axis=[if ord is L1 { rows } else { cols }],
          keep_dims=true,
        )
        let rest = [if ord is L1 { cols } else { rows }]
        if ord is NegInf {
          sums.min(axis=rest, keep_dims=true)
        } else {
          sums.max(axis=rest, keep_dims=true)
        }
      }
      [] | [_] =>
        match ord {
          L1 => x.sum(axis=axes, keep_dims=true)
          Inf => x.max(axis=axes, keep_dims=true)
          _ => x.min(axis=axes, keep_dims=true)
        }
      _ =>
        raise TfError::InvalidArgument(
          "Error in norm: invalid axis: \{show_shape(axis)}",
        )
    }
    r.reshape(
      @kernel.reduced_shape(
        self.shape,
        normalize_axes(axis, self.rank()),
        keep_dims,
      ),
    )
  })
}

///|
/// Counts how often each of the values from 0 to `size - 1` occurs, or sums the
/// weights of its occurrences. A matrix is counted row by row.
pub fn Tensor::bincount(
  self : Tensor,
  size : Int32,
  weights? : Tensor,
  binary_output~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.dtype == I32 && (self.rank() == 1 || self.rank() == 2) else {
      raise TfError::InvalidArgument(
        "Error in bincount: input must be an int32 tensor of rank 1 or 2",
      )
    }
    let weights = match weights {
      Some(w) => {
        guard w.shape == self.shape || w.size() == 0 else {
          raise TfError::ShapeMismatch(
            "Error in bincount: weights must have the same size as input or be empty",
          )
        }
        w
      }
      None => zeros([0])
    }
    run1(Bincount(size~, binary_output~), [self, weights])
  })
}
