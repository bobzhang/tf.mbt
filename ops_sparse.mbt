// Sparse tensors, given by the positions and values of their non-zero elements.

///|
/// The result of `sparse_fill_empty_rows`.
pub(all) struct FilledRows {
  indices : Tensor
  values : Tensor
  /// For every row, whether it was empty.
  empty_row_indicator : Tensor
  /// The new position of every original element.
  reverse_index_map : Tensor
}

///|
pub impl TensorContainer for FilledRows with fn tensors(self) {
  [self.indices, self.values, self.empty_row_indicator, self.reverse_index_map]
}

///|
/// Adds an element with the default value at column 0 to every empty row of a sparse
/// matrix.
pub fn sparse_fill_empty_rows(
  indices : Tensor,
  values : Tensor,
  dense_shape : Tensor,
  default_value : Tensor,
) -> FilledRows raise TfError {
  tidy(() => {
    guard indices.rank() == 2 &&
      values.shape == [indices.shape[0]] &&
      dense_shape.shape == [indices.shape[1]] &&
      default_value.rank() == 0 else {
      raise TfError::ShapeMismatch(
        "sparse_fill_empty_rows: got indices \{show_shape(indices.shape)}, values \{show_shape(values.shape)} and dense shape \{show_shape(dense_shape.shape)}",
      )
    }
    let r = run(SparseFillEmptyRows, [
      indices.cast(I32),
      values,
      dense_shape.cast(I32),
      default_value.cast(values.dtype),
    ])
    {
      indices: r[0],
      values: r[1],
      empty_row_indicator: r[2],
      reverse_index_map: r[3],
    }
  })
}

///|
/// Changes the dense shape of a sparse tensor. Returns the new indices and shape.
pub fn sparse_reshape(
  indices : Tensor,
  dense_shape : Tensor,
  new_shape : Tensor,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    guard indices.rank() == 2 &&
      dense_shape.shape == [indices.shape[1]] &&
      new_shape.rank() == 1 else {
      raise TfError::ShapeMismatch(
        "sparse_reshape: input indices should be a matrix with one column per dimension, but got \{show_shape(indices.shape)}",
      )
    }
    let r = run(SparseReshape, [
      indices.cast(I32),
      dense_shape.cast(I32),
      new_shape.cast(I32),
    ])
    (r[0], r[1])
  })
}

///|
fn sparse_segment(
  data : Tensor,
  indices : Tensor,
  segment_ids : Tensor,
  mean : Bool,
) -> Tensor raise TfError {
  guard data.rank() >= 1 &&
    indices.rank() == 1 &&
    segment_ids.shape == indices.shape else {
    raise ShapeMismatch(
      "indices and segment ids should be vectors of the same size, but got \{show_shape(indices.shape)} and \{show_shape(segment_ids.shape)}",
    )
  }
  run1(SparseSegment(mean~), [data, indices.cast(I32), segment_ids.cast(I32)])
}

///|
/// Sums the selected slices of `data` that have the same (sorted) segment id.
pub fn sparse_segment_sum(
  data : Tensor,
  indices : Tensor,
  segment_ids : Tensor,
) -> Tensor raise TfError {
  tidy(() => sparse_segment(data, indices, segment_ids, false))
}

///|
/// Averages the selected slices of `data` that have the same (sorted) segment id.
pub fn sparse_segment_mean(
  data : Tensor,
  indices : Tensor,
  segment_ids : Tensor,
) -> Tensor raise TfError {
  tidy(() => sparse_segment(data, indices, segment_ids, true))
}
