// Rearranging, selecting and combining elements.

///|
/// The same elements in a different shape. One dimension can be -1, to be inferred.
pub fn Tensor::reshape(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise TfError {
  tidy(() => {
    let shape = @kernel.infer_shape(self.size(), shape)
    if shape == self.shape {
      return self.clone()
    }
    run1(Reshape(shape), [self])
  })
}

///|
pub fn Tensor::flatten(self : Tensor) -> Tensor raise TfError {
  tidy(() => self.reshape([self.size()]))
}

///|
/// Inserts a dimension of size 1 at `axis`.
pub fn Tensor::expand_dims(
  self : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let shape = self.shape.copy()
    shape.insert(normalize_axis(axis, self.rank() + 1), 1)
    self.reshape(shape)
  })
}

///|
/// Removes dimensions of size 1: those in `axis`, or all.
pub fn Tensor::squeeze(
  self : Tensor,
  axis~ : Array[Int32] = [],
) -> Tensor raise TfError {
  tidy(() => {
    let axes = normalize_axes(axis, self.rank())
    let shape = []
    for i, d in self.shape {
      if axes.contains(i) && d == 1 {
        continue
      }
      guard axis.is_empty() || !axes.contains(i) else {
        raise TfError::ShapeMismatch(
          "Can't squeeze axis \{i} since its dim '\{d}' is not 1",
        )
      }
      shape.push(d)
    }
    self.reshape(shape)
  })
}

///|
/// Reorders the dimensions; by default, reverses them.
pub fn Tensor::transpose(
  self : Tensor,
  perm? : Array[Int32],
) -> Tensor raise TfError {
  tidy(() => {
    let rank = self.rank()
    let perm = match perm {
      Some(p) => p.map(a => normalize_axis(a, rank))
      None => Array::makei(rank, i => rank - 1 - i)
    }
    let sorted = perm.copy()
    sorted.sort()
    guard sorted == Array::makei(rank, i => i) else {
      raise TfError::InvalidArgument(
        "Error in transpose: \{show_shape(perm)} is not a permutation of the \{rank} dimensions",
      )
    }
    if perm == sorted {
      return self.clone()
    }
    run1(Transpose(perm), [self])
  })
}

///|
/// Repeats dimensions of size 1 to get to the given shape.
pub fn Tensor::broadcast_to(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise TfError {
  tidy(() => {
    if shape == self.shape {
      return self.clone()
    }
    guard broadcast_shape(self.shape, shape) == shape else {
      raise TfError::ShapeMismatch(
        "broadcast_to(): [\{show_shape(self.shape)}] cannot be broadcast to [\{show_shape(shape)}].",
      )
    }
    run1(BroadcastTo(shape), [self])
  })
}

///|
/// The block of the given size starting at `begin`. A size of -1 extends to the end,
/// and missing trailing dimensions are taken whole.
pub fn Tensor::slice(
  self : Tensor,
  begin : Array[Int32],
  size : Array[Int32],
) -> Tensor raise TfError {
  tidy(() => {
    let rank = self.rank()
    guard begin.length() <= rank && size.length() <= rank else {
      raise TfError::ShapeMismatch(
        "Error in slice: begin and size can not be longer than the rank \{rank}",
      )
    }
    let b = Array::makei(rank, d => {
      if d < begin.length() {
        begin[d]
      } else {
        0
      }
    })
    let s = Array::makei(rank, d => {
      if d < size.length() && size[d] >= 0 {
        size[d]
      } else {
        self.shape[d] - b[d]
      }
    })
    for d in 0..<rank {
      guard b[d] >= 0 && s[d] >= 0 && b[d] + s[d] <= self.shape[d] else {
        raise TfError::InvalidArgument(
          "Error in slice: begin[\{d}] + size[\{d}] (\{b[d] + s[d]}) would overflow input.shape[\{d}] (\{self.shape[d]})",
        )
      }
    }
    if s == self.shape {
      return self.clone()
    }
    run1(Slice(begin=b, size=s), [self])
  })
}

///|
/// The entries from `start` (included) to `end` (excluded) along one axis.
pub fn Tensor::narrow(
  self : Tensor,
  axis : Int32,
  start~ : Int32,
  end~ : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    let begin = Array::make(self.rank(), 0)
    let size = self.shape.copy()
    begin[axis] = start
    size[axis] = end - start
    self.slice(begin, size)
  })
}

///|
/// Python-style slicing `x[begin:end:strides, ...]`, where negative positions count
/// from the end. Bit `i` of a mask changes the meaning of entry `i`:
/// `begin_mask` and `end_mask` ignore the given position, `ellipsis_mask` stands for
/// all dimensions not mentioned, `new_axis_mask` inserts a dimension, and
/// `shrink_axis_mask` selects a single position and drops the dimension.
pub fn Tensor::strided_slice(
  self : Tensor,
  begin : Array[Int32],
  end : Array[Int32],
  strides~ : Array[Int32] = Array::make(begin.length(), 1),
  begin_mask~ : Int32 = 0,
  end_mask~ : Int32 = 0,
  ellipsis_mask~ : Int32 = 0,
  new_axis_mask~ : Int32 = 0,
  shrink_axis_mask~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let n = begin.length()
    guard end.length() == n && strides.length() == n else {
      raise TfError::InvalidArgument(
        "begin, end and strides must have the same length",
      )
    }
    let bit = (mask : Int32, i : Int32) => ((mask >> i) & 1) == 1
    let mut consumed = 0
    for i in 0..<n {
      if !bit(ellipsis_mask, i) && !bit(new_axis_mask, i) {
        consumed += 1
      }
    }
    guard consumed <= self.rank() else {
      raise TfError::ShapeMismatch(
        "Too many indices for a tensor of rank \{self.rank()}",
      )
    }
    let mut x = self
    // Dimension of the input, and the shape of the result before dropping axes.
    let mut dim = 0
    let shape = []
    for i in 0..<n {
      if bit(ellipsis_mask, i) {
        for _ in 0..<(self.rank() - consumed) {
          shape.push(self.shape[dim])
          dim += 1
        }
        continue
      }
      if bit(new_axis_mask, i) {
        shape.push(1)
        continue
      }
      let size = self.shape[dim]
      let stride = strides[i]
      guard stride != 0 else {
        raise TfError::InvalidArgument("strides must be non-zero")
      }
      if bit(shrink_axis_mask, i) {
        let at = if begin[i] < 0 { begin[i] + size } else { begin[i] }
        guard at >= 0 && at < size else {
          raise TfError::InvalidArgument(
            "slice index \{begin[i]} of dimension \{dim} out of bounds.",
          )
        }
        x = x.narrow(dim, start=at, end=at + 1)
        dim += 1
        continue
      }
      // Positions before the first or after the last element, depending on direction.
      let (lo, hi) = if stride > 0 { (0, size) } else { (-1, size - 1) }
      let clamp = (v : Int32) => {
        Int32::max(lo, Int32::min(hi, if v < 0 { v + size } else { v }))
      }
      let from = if bit(begin_mask, i) {
        if stride > 0 {
          lo
        } else {
          hi
        }
      } else {
        clamp(begin[i])
      }
      let to = if bit(end_mask, i) {
        if stride > 0 {
          hi
        } else {
          lo
        }
      } else {
        clamp(end[i])
      }
      let span = if stride > 0 { to - from } else { from - to }
      let step = Int32::abs(stride)
      let count = if span <= 0 { 0 } else { (span + step - 1) / step }
      x = if stride == 1 {
        x.narrow(dim, start=from, end=from + count)
      } else {
        x.gather(
          make(
            Array::makei(count, k => (from + k * stride).to_double()),
            [count],
            I32,
          ),
          axis=dim,
        )
      }
      shape.push(count)
      dim += 1
    }
    while dim < self.rank() {
      shape.push(self.shape[dim])
      dim += 1
    }
    x.reshape(shape)
  })
}

///|
/// Joins tensors along an existing axis.
pub fn concat(xs : Array[Tensor], axis~ : Int32 = 0) -> Tensor raise TfError {
  tidy(() => {
    guard xs is [first, ..] else {
      raise TfError::InvalidArgument("Pass at least one tensor to concat")
    }
    let axis = normalize_axis(axis, first.rank())
    let mut dtype = first.dtype
    for x in xs {
      guard x.rank() == first.rank() else {
        raise TfError::ShapeMismatch(
          "Error in concat: all tensors must have the same rank",
        )
      }
      for d in 0..<x.rank() {
        guard d == axis || x.shape[d] == first.shape[d] else {
          raise TfError::ShapeMismatch(
            "Error in concat: shape \{show_shape(x.shape)} does not match \{show_shape(first.shape)} along the non-concatenated axis \{d}.",
          )
        }
      }
      dtype = @kernel.upcast_type(dtype, x.dtype)
    }
    if xs.length() == 1 {
      return first.clone()
    }
    run1(Concat(axis~), xs.map(x => x.cast(dtype)))
  })
}

///|
/// Joins tensors of the same shape along a new axis.
pub fn stack(xs : Array[Tensor], axis~ : Int32 = 0) -> Tensor raise TfError {
  tidy(() => {
    guard xs is [first, ..] else {
      raise TfError::InvalidArgument("Pass at least one tensor to stack")
    }
    let axis = normalize_axis(axis, first.rank() + 1)
    concat(xs.map(x => x.expand_dims(axis~)), axis~)
  })
}

///|
/// Splits a tensor into its slices along an axis, which is dropped.
pub fn Tensor::unstack(
  self : Tensor,
  axis~ : Int32 = 0,
) -> Array[Tensor] raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    Array::makei(self.shape[axis], i => {
      self.narrow(axis, start=i, end=i + 1).squeeze(axis=[axis])
    })
  })
}

///|
/// Splits a tensor into parts of the given sizes. One of them can be -1.
pub fn Tensor::split_sizes(
  self : Tensor,
  sizes : Array[Int32],
  axis~ : Int32 = 0,
) -> Array[Tensor] raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    let mut known = 0
    for s in sizes {
      known += Int32::max(s, 0)
    }
    let sizes = sizes.map(s => if s < 0 { self.shape[axis] - known } else { s })
    let mut total = 0
    for s in sizes {
      total += s
    }
    guard total == self.shape[axis] && sizes.iter().all(s => s >= 0) else {
      raise TfError::ShapeMismatch(
        "The sum of sizes must match the size of the axis dimension.",
      )
    }
    let mut at = 0
    sizes.map(s => {
      at += s
      self.narrow(axis, start=at - s, end=at)
    })
  })
}

///|
/// Splits a tensor into `count` equal parts.
pub fn Tensor::split(
  self : Tensor,
  count : Int32,
  axis~ : Int32 = 0,
) -> Array[Tensor] raise TfError {
  tidy(() => {
    let a = normalize_axis(axis, self.rank())
    guard count > 0 && self.shape[a] % count == 0 else {
      raise TfError::ShapeMismatch(
        "Number of splits must evenly divide the axis.",
      )
    }
    self.split_sizes(Array::make(count, self.shape[a] / count), axis~)
  })
}

///|
/// Repeats the tensor `reps[d]` times along every dimension `d`.
pub fn Tensor::tile(self : Tensor, reps : Array[Int32]) -> Tensor raise TfError {
  tidy(() => {
    guard reps.length() == self.rank() else {
      raise TfError::ShapeMismatch(
        "Error in tile: rank of input \{self.rank()} must match length of reps \{show_shape(reps)}.",
      )
    }
    run1(Tile(reps), [self])
  })
}

///|
/// Reverses the order of the elements along the given axes, or along all.
pub fn Tensor::reverse(
  self : Tensor,
  axis~ : Array[Int32] = [],
) -> Tensor raise TfError {
  tidy(() => run1(Reverse(axes=normalize_axes(axis, self.rank())), [self]))
}

///|
fn check_paddings(
  x : Tensor,
  paddings : Array[(Int32, Int32)],
) -> Unit raise TfError {
  guard paddings.length() == x.rank() &&
    paddings.iter().all(p => p.0 >= 0 && p.1 >= 0) else {
    raise InvalidArgument(
      "Error in pad: expected \{x.rank()} non-negative (before, after) paddings",
    )
  }
}

///|
/// Surrounds the tensor with `value`; `paddings` has (before, after) per dimension.
pub fn Tensor::pad(
  self : Tensor,
  paddings : Array[(Int32, Int32)],
  value~ : Double = 0,
) -> Tensor raise TfError {
  tidy(() => {
    check_paddings(self, paddings)
    if paddings.iter().all(p => p == (0, 0)) {
      return self.clone()
    }
    run1(Pad(paddings, value~), [self])
  })
}

///|
/// Surrounds the tensor with a mirror image of itself. With `symmetric` the image
/// includes the border elements.
pub fn Tensor::mirror_pad(
  self : Tensor,
  paddings : Array[(Int32, Int32)],
  symmetric~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    check_paddings(self, paddings)
    let edge = if symmetric { 1 } else { 0 }
    let mut r = self
    for d, p in paddings {
      let n = self.shape[d]
      guard p.0 <= n - 1 + edge && p.1 <= n - 1 + edge else {
        raise TfError::InvalidArgument(
          "Error in mirror_pad: padding in dimension \{d} cannot be greater than \{n - 1 + edge}",
        )
      }
      if p != (0, 0) {
        let ids = Array::makei(p.0 + n + p.1, i => {
          let i = i - p.0
          let i = if i < 0 {
            -i - edge
          } else if i >= n {
            2 * (n - 1) - i + edge
          } else {
            i
          }
          i.to_double()
        })
        r = r.gather(make(ids, [ids.length()], I32), axis=d)
      }
    }
    r
  })
}

///|
/// Picks the slices with the given indices along `axis`. The first `batch_dims`
/// dimensions of both tensors are matched up.
pub fn Tensor::gather(
  self : Tensor,
  indices : Tensor,
  axis~ : Int32 = 0,
  batch_dims~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    guard batch_dims >= 0 &&
      batch_dims <= axis &&
      batch_dims <= indices.rank() &&
      self.shape[:batch_dims].to_owned() ==
      indices.shape[:batch_dims].to_owned() else {
      raise TfError::ShapeMismatch(
        "Error in gather: batch_dims \{batch_dims} does not fit shapes \{show_shape(self.shape)} and \{show_shape(indices.shape)}",
      )
    }
    run1(Gather(axis~, batch_dims~), [self, indices.cast(I32)])
  })
}

///|
/// Picks the slices addressed by the vectors in the last dimension of `indices`.
pub fn Tensor::gather_nd(
  self : Tensor,
  indices : Tensor,
) -> Tensor raise TfError {
  tidy(() => {
    guard indices.rank() >= 1 && indices.dtype == I32 else {
      raise TfError::InvalidArgument(
        "gather_nd() expects the indices to be an int32 tensor of rank 1 or higher",
      )
    }
    run1(GatherNd, [self, indices])
  })
}

///|
fn check_updates(
  indices : Tensor,
  updates : Tensor,
  shape : Array[Int32],
) -> Unit raise TfError {
  guard indices.rank() >= 1 && indices.dtype == I32 else {
    raise InvalidArgument(
      "indices should be an int32 tensor of rank 1 or higher",
    )
  }
  let rank = indices.rank()
  let depth = if rank > 1 { indices.shape[rank - 1] } else { 1 }
  let outer = if rank > 1 {
    indices.shape[:rank - 1].to_owned()
  } else {
    indices.shape
  }
  guard depth <= shape.length() &&
    (updates.size() == 1 || updates.shape == outer + shape[depth:].to_owned()) else {
    raise ShapeMismatch(
      "updates of shape \{show_shape(updates.shape)} do not match indices \{show_shape(indices.shape)} into shape \{show_shape(shape)}",
    )
  }
}

///|
/// A tensor of zeros with `updates` added at the positions in the last dimension of
/// `indices`.
pub fn scatter_nd(
  indices : Tensor,
  updates : Tensor,
  shape : Array[Int32],
) -> Tensor raise TfError {
  tidy(() => {
    check_updates(indices, updates, shape)
    run1(ScatterNd(shape), [indices, updates])
  })
}

///|
/// A copy of the tensor with the elements at `indices` replaced.
pub fn Tensor::tensor_scatter_update(
  self : Tensor,
  indices : Tensor,
  updates : Tensor,
) -> Tensor raise TfError {
  tidy(() => {
    check_updates(indices, updates, self.shape)
    run1(TensorScatterUpdate, [self, indices, updates.cast(self.dtype)])
  })
}

///|
/// A dense tensor that is `default_value` except at `indices`.
pub fn sparse_to_dense(
  indices : Tensor,
  values : Tensor,
  shape : Array[Int32],
  default_value~ : Double = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let ids = if indices.rank() == 0 { indices.reshape([1]) } else { indices }
    check_updates(ids, values, shape)
    run1(SparseToDense(shape), [
      ids,
      values,
      scalar(default_value, dtype=values.dtype),
    ])
  })
}

///|
/// Sums the slices of the tensor that have the same segment id. Slices with negative
/// ids are dropped.
pub fn Tensor::unsorted_segment_sum(
  self : Tensor,
  segment_ids : Tensor,
  num_segments : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    let rank = segment_ids.rank()
    guard rank <= self.rank() &&
      self.shape[:rank].to_owned() == segment_ids.shape else {
      raise TfError::ShapeMismatch(
        "segment ids of shape \{show_shape(segment_ids.shape)} must match the first dimensions of \{show_shape(self.shape)}",
      )
    }
    run1(UnsortedSegmentSum(num_segments~), [self, segment_ids.cast(I32)])
  })
}

///|
/// Positions of all non-zero elements, one per row.
pub fn Tensor::where_indices(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    let strides = @kernel.strides_of(self.shape)
    let r = []
    let mut n = 0
    for i, v in self.data() {
      if v != 0 {
        n += 1
        let mut rest = i
        for s in strides {
          r.push((rest / s).to_double())
          rest = rest % s
        }
      }
    }
    make(r, [n, self.rank()], I32)
  })
}

///|
/// The slices along `axis` for which `mask` is true. The mask covers the dimensions
/// from `axis` on that it has itself.
pub fn Tensor::boolean_mask(
  self : Tensor,
  mask : Tensor,
  axis~ : Int32 = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let axis = normalize_axis(axis, self.rank())
    let to = axis + mask.rank()
    guard mask.rank() > 0 &&
      to <= self.rank() &&
      self.shape[axis:to].to_owned() == mask.shape else {
      raise TfError::ShapeMismatch(
        "mask's shape must match the dimensions of the tensor starting at axis \{axis}",
      )
    }
    let positions = mask.flatten().where_indices()
    let shape = self.shape[:axis].to_owned() +
      [mask.size()] +
      self.shape[to:].to_owned()
    self.reshape(shape).gather(positions.reshape([-1]), axis~)
  })
}

///|
/// The `k` largest elements of every row and their positions, in descending order.
pub fn Tensor::topk(
  self : Tensor,
  k~ : Int32 = 1,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    guard self.rank() > 0 && k >= 0 && k <= self.shape[self.rank() - 1] else {
      raise TfError::InvalidArgument(
        "'k' passed to topk() must be >= 0 and <= the last dimension of \{show_shape(self.shape)} but got \{k}",
      )
    }
    let r = run(TopK(k~), [self])
    (r[0], r[1])
  })
}

///|
/// Whether the target class is among the `k` highest predictions of each row.
pub fn Tensor::in_top_k(
  self : Tensor,
  targets : Tensor,
  k~ : Int32 = 1,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() > 1 &&
      self.shape[:self.rank() - 1].to_owned() == targets.shape else {
      raise TfError::ShapeMismatch(
        "predictions of shape \{show_shape(self.shape)} do not match targets of shape \{show_shape(targets.shape)}",
      )
    }
    let (_, top) = self.topk(k~)
    top.equal(targets.cast(I32).expand_dims(axis=-1)).any(axis=[-1])
  })
}

///|
/// The distinct slices along `axis` in order of appearance, and for every original
/// slice its position among them.
pub fn Tensor::unique(
  self : Tensor,
  axis~ : Int32 = 0,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let r = run(Unique(axis=normalize_axis(axis, self.rank())), [self])
    (r[0], r[1])
  })
}

///|
/// The elements of a vector that are not in `y`, and their positions.
pub fn Tensor::setdiff1d(
  self : Tensor,
  y : Tensor,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    guard self.rank() == 1 && y.rank() == 1 && self.dtype == y.dtype else {
      raise TfError::InvalidArgument(
        "setdiff1d expects two vectors of the same dtype",
      )
    }
    let exclude = Set::from_iter(y.data().iter())
    let positions = []
    for i, v in self.data() {
      if !exclude.contains(v) {
        positions.push(i.to_double())
      }
    }
    let ids = make(positions, [positions.length()], I32)
    (self.gather(ids), ids)
  })
}

///|
/// For every value, the position in the sorted sequence where it could be inserted:
/// before equal elements, or after them if `right`.
pub fn search_sorted(
  sorted : Tensor,
  values : Tensor,
  right~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    let rank = sorted.rank()
    guard rank > 0 &&
      values.rank() == rank &&
      sorted.shape[:rank - 1].to_owned() == values.shape[:rank - 1].to_owned() else {
      raise TfError::ShapeMismatch(
        "Leading dimensions of sorted sequence \{show_shape(sorted.shape)} and values \{show_shape(values.shape)} must match",
      )
    }
    run1(SearchSorted(right~), [
      sorted.reshape([-1, sorted.shape[rank - 1]]),
      values.reshape([-1, values.shape[rank - 1]]),
    ]).reshape(values.shape)
  })
}

///|
/// `search_sorted` before equal elements.
pub fn lower_bound(sorted : Tensor, values : Tensor) -> Tensor raise TfError {
  tidy(() => search_sorted(sorted, values))
}

///|
/// `search_sorted` after equal elements.
pub fn upper_bound(sorted : Tensor, values : Tensor) -> Tensor raise TfError {
  tidy(() => search_sorted(sorted, values, right=true))
}

///|
/// Moves blocks of the spatial dimensions into the batch dimension.
pub fn Tensor::space_to_batch_nd(
  self : Tensor,
  block_shape : Array[Int32],
  paddings : Array[(Int32, Int32)],
) -> Tensor raise TfError {
  tidy(() => {
    let m = block_shape.length()
    guard self.rank() >= 1 + m && paddings.length() == m else {
      raise TfError::ShapeMismatch(
        "space_to_batch_nd: a block of rank \{m} does not fit input \{show_shape(self.shape)}",
      )
    }
    let rest = Array::make(self.rank() - 1 - m, (0, 0))
    let x = self.pad([(0, 0)] + paddings + rest)
    let split = [x.shape[0]]
    let perm = []
    let shape = [x.shape[0] * size_of(block_shape)]
    for i, b in block_shape {
      guard x.shape[i + 1] % b == 0 else {
        raise TfError::ShapeMismatch(
          "input spatial dimensions with paddings \{show_shape(x.shape)} must be divisible by block_shape \{show_shape(block_shape)}",
        )
      }
      split.push(x.shape[i + 1] / b)
      split.push(b)
      perm.push(2 * i + 2)
      shape.push(x.shape[i + 1] / b)
    }
    perm.push(0)
    for i in 0..<m {
      perm.push(2 * i + 1)
    }
    for d in (m + 1)..<x.rank() {
      perm.push(split.length())
      split.push(x.shape[d])
      shape.push(x.shape[d])
    }
    x.reshape(split).transpose(perm~).reshape(shape)
  })
}

///|
/// The inverse of `space_to_batch_nd`, where `crops` undoes the paddings.
pub fn Tensor::batch_to_space_nd(
  self : Tensor,
  block_shape : Array[Int32],
  crops : Array[(Int32, Int32)],
) -> Tensor raise TfError {
  tidy(() => {
    let m = block_shape.length()
    let prod = size_of(block_shape)
    guard self.rank() >= 1 + m &&
      crops.length() == m &&
      self.shape[0] % prod == 0 else {
      raise TfError::ShapeMismatch(
        "batch_to_space_nd: block_shape \{show_shape(block_shape)} does not fit input \{show_shape(self.shape)}",
      )
    }
    let batch = self.shape[0] / prod
    let rest = self.shape[m + 1:].to_owned()
    let split = block_shape + [batch] + self.shape[1:].to_owned()
    let perm = [m]
    let shape = [batch]
    let begin = [0]
    let size = [batch]
    for i, b in block_shape {
      perm.push(m + 1 + i)
      perm.push(i)
      let full = self.shape[i + 1] * b
      shape.push(full)
      begin.push(crops[i].0)
      size.push(full - crops[i].0 - crops[i].1)
    }
    for i in 0..<rest.length() {
      perm.push(2 * m + 1 + i)
      begin.push(0)
    }
    self
    .reshape(split)
    .transpose(perm~)
    .reshape(shape + rest)
    .slice(begin, size + rest)
  })
}

///|
/// Rearranges channels into blocks of `block_size` by `block_size` pixels.
pub fn Tensor::depth_to_space(
  self : Tensor,
  block_size : Int32,
  format~ : DataFormat = ChannelsLast,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 4 && block_size > 0 else {
      raise TfError::ShapeMismatch("depth_to_space expects a rank 4 tensor")
    }
    if format == ChannelsFirst {
      return self
        .clone()
        .transpose(perm=[0, 2, 3, 1])
        .depth_to_space(block_size)
        .transpose(perm=[0, 3, 1, 2])
    }
    let s = self.shape
    let b = block_size
    guard s[3] % (b * b) == 0 else {
      raise TfError::ShapeMismatch(
        "Dimension size must be evenly divisible by \{b * b} but is \{s[3]} for depth_to_space with input shape \{show_shape(s)}",
      )
    }
    let depth = s[3] / (b * b)
    self
    .reshape([s[0], s[1], s[2], b, b, depth])
    .transpose(perm=[0, 1, 3, 2, 4, 5])
    .reshape([s[0], s[1] * b, s[2] * b, depth])
  })
}

///|
/// The number of examples of class `i` that were predicted to be of class `j`.
pub fn confusion_matrix(
  labels : Tensor,
  predictions : Tensor,
  num_classes : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    guard labels.rank() == 1 && labels.shape == predictions.shape else {
      raise TfError::ShapeMismatch(
        "Labels and predictions should be vectors with the same number of elements.",
      )
    }
    labels
    .one_hot(num_classes)
    .mat_mul(predictions.one_hot(num_classes), transpose_a=true)
    .cast(I32)
  })
}
