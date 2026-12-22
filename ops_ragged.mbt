// Ragged tensors, whose rows have different lengths. They are given by all values,
// and for every ragged dimension the positions (`splits`) where the rows start.

///|
pub(all) struct Ragged {
  /// From the outermost to the innermost ragged dimension.
  splits : Array[Tensor]
  values : Tensor
}

///|
pub impl TensorContainer for Ragged with fn tensors(self) {
  self.splits + [self.values]
}

///|
/// Creates a row `starts[i], starts[i] + deltas[i], ...` up to, but excluding,
/// `limits[i]` for every `i`. Any of the arguments can be a scalar.
pub fn ragged_range(
  starts : Tensor,
  limits : Tensor,
  deltas : Tensor,
) -> Ragged raise TfError {
  guard starts.dtype is (F32 | I32) else {
    raise InvalidArgument("ragged_range is for numbers")
  }
  tidy(() => {
    let r = run(RaggedRange, [
      starts,
      limits.cast(starts.dtype),
      deltas.cast(starts.dtype),
    ])
    { splits: [r[0]], values: r[1], }
  })
}

///|
/// Selects rows of a ragged tensor.
pub fn Ragged::gather(self : Ragged, indices : Tensor) -> Ragged raise TfError {
  tidy(() => {
    let xs = self.splits.map(s => s.cast(I32))
    xs.push(self.values)
    xs.push(indices.cast(I32))
    let r = run(RaggedGather, xs)
    let n = r.length() - 1
    { splits: r[:n].to_owned(), values: r[n], }
  })
}

///|
/// Converts a ragged tensor to a dense one, filled up with `default_value`.
///
/// Every partition describes the rows of one dimension; see `Partition`. Dimensions
/// of `shape` can be -1 to make them as large as needed; otherwise, rows are cropped
/// if they are too long.
pub fn ragged_to_dense(
  values : Tensor,
  partitions : Array[(Partition, Tensor)],
  shape? : Array[Int32],
  default_value? : Tensor,
) -> Tensor raise TfError {
  tidy(() => {
    let shape = match shape {
      Some(shape) => tensor(shape)
      None => tensor(-1)
    }
    let default_value = match default_value {
      Some(x) => x.cast(values.dtype)
      None if values.dtype == Str => string_tensor([""], shape=[])
      None => scalar(0, dtype=values.dtype)
    }
    run1(
      RaggedToDense(partitions.map(p => p.0)),
      [shape, values, default_value] + partitions.map(p => p.1.cast(I32)),
    )
  })
}
