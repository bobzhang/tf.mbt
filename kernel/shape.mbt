///|
pub fn size_of(shape : Array[Int32]) -> Int32 {
  let mut n = 1
  for d in shape {
    n *= d
  }
  n
}

///|
pub fn show_shape(shape : Array[Int32]) -> String {
  "[" + shape.map(d => d.to_string()).join(",") + "]"
}

///|
/// Row-major strides, one per dimension.
pub fn strides_of(shape : Array[Int32]) -> Array[Int32] {
  let r = Array::make(shape.length(), 1)
  for i = shape.length() - 2; i >= 0; i = i - 1 {
    r[i] = r[i + 1] * shape[i + 1]
  }
  r
}

///|
/// Shape of the result of broadcasting `a` and `b` together.
pub fn broadcast_shape(
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise TfError {
  let n = Int32::max(a.length(), b.length())
  let r = Array::make(n, 1)
  for i in 0..<n {
    let da = if i < a.length() { a[a.length() - 1 - i] } else { 1 }
    let db = if i < b.length() { b[b.length() - 1 - i] } else { 1 }
    guard da == db || da == 1 || db == 1 else {
      raise ShapeMismatch(
        "Operands could not be broadcast together with shapes \{show_shape(a)} and \{show_shape(b)}.",
      )
    }
    r[n - 1 - i] = if da == 1 { db } else { da }
  }
  r
}

///|
/// Strides that read a tensor of shape `shape` as if it had shape `out_shape`.
pub fn broadcast_strides(
  shape : Array[Int32],
  out_shape : Array[Int32],
) -> Array[Int32] {
  let s = strides_of(shape)
  let pad = out_shape.length() - shape.length()
  Array::makei(out_shape.length(), i => {
    if i < pad || shape[i - pad] == 1 {
      0
    } else {
      s[i - pad]
    }
  })
}

///|
/// Axes of `out_shape` to sum over to undo broadcasting from `in_shape`.
pub fn reduction_axes(
  in_shape : Array[Int32],
  out_shape : Array[Int32],
) -> Array[Int32] {
  let r = []
  let pad = out_shape.length() - in_shape.length()
  for i in 0..<out_shape.length() {
    if i < pad || (in_shape[i - pad] == 1 && out_shape[i] > 1) {
      r.push(i)
    }
  }
  r
}

///|
/// Resolves a possibly negative axis.
pub fn normalize_axis(axis : Int32, rank : Int32) -> Int32 raise TfError {
  guard axis >= -rank && axis < rank else {
    raise InvalidArgument(
      "Axis \{axis} is out of range [-\{rank}, \{rank}) for a tensor of rank \{rank}",
    )
  }
  if axis < 0 {
    axis + rank
  } else {
    axis
  }
}

///|
/// Resolves negative axes and sorts them. An empty list means every axis.
pub fn normalize_axes(
  axes : Array[Int32],
  rank : Int32,
) -> Array[Int32] raise TfError {
  if axes.is_empty() {
    return Array::makei(rank, i => i)
  }
  let r = []
  for a in axes {
    let a = normalize_axis(a, rank)
    if !r.contains(a) {
      r.push(a)
    }
  }
  r.sort()
  r
}

///|
/// Shape after reducing over `axes` (which must be normalized).
pub fn reduced_shape(
  shape : Array[Int32],
  axes : Array[Int32],
  keep_dims : Bool,
) -> Array[Int32] {
  let r = []
  for i, d in shape {
    if !axes.contains(i) {
      r.push(d)
    } else if keep_dims {
      r.push(1)
    }
  }
  r
}

///|
/// The permutation that undoes `perm`.
pub fn undo_permutation(perm : Array[Int32]) -> Array[Int32] {
  let r = Array::make(perm.length(), 0)
  for i, p in perm {
    r[p] = i
  }
  r
}

///|
/// Flat source indices of a strided view: element `loc` of the result is found at
/// `offset + sum(loc[d] * strides[d])`. Covers transposing, broadcasting, slicing
/// and reversing.
fn strided_index(
  shape : Array[Int32],
  strides : Array[Int32],
  offset : Int32,
) -> FixedArray[Int32] {
  let n = size_of(shape)
  let r = alloc_i32(n)
  if n == 0 {
    return r
  }
  let rank = shape.length()
  if rank == 0 {
    r[0] = offset
    return r
  }
  let inner = shape[rank - 1]
  let step = strides[rank - 1]
  let loc = Array::make(rank, 0)
  let mut base = offset
  let mut o = 0
  while o < n {
    for k in 0..<inner {
      r[o + k] = base + k * step
    }
    o += inner
    // Advance the odometer over the outer dimensions.
    for d = rank - 2; d >= 0; d = d - 1 {
      loc[d] += 1
      base += strides[d]
      if loc[d] < shape[d] {
        break
      }
      base -= strides[d] * shape[d]
      loc[d] = 0
    }
  }
  r
}
