///|
fn sparse_fill_empty_rows(
  indices : Value,
  values : Value,
  dense_shape : Value,
  default_value : Value,
) -> Array[Value] raise TfError {
  let ids = host(indices).ints()
  let rank = indices.shape[1]
  let count = indices.shape[0]
  let rows = host(dense_shape).ints()[0]
  guard rows > 0 || count == 0 else {
    raise InvalidArgument(
      "Received SparseTensor with denseShape[0] = 0 but indices.shape[0] = \{count}",
    )
  }
  // Where each row starts in the output; empty rows take one entry.
  let filled = Array::make(rows, 0)
  for i in 0..<count {
    let row = ids[i * rank]
    guard row >= 0 && row < rows else {
      raise InvalidArgument(
        "indices(\{i}, 0) is invalid: \{row} is not in [0, \{rows})",
      )
    }
    filled[row] += 1
  }
  let starts = Array::make(rows + 1, 0)
  let empty = alloc_u8(rows)
  for r in 0..<rows {
    starts[r + 1] = starts[r] + Int32::max(filled[r], 1)
    empty[r] = if filled[r] == 0 { 1 } else { 0 }
  }
  let total = starts[rows]
  let out_ids = alloc_i32(total * rank)
  // Index `count` stands for the default value, appended below.
  let from = alloc_i32(total)
  let reverse_map = alloc_i32(count)
  let next = starts.copy()
  for i in 0..<count {
    let row = ids[i * rank]
    let o = next[row]
    next[row] += 1
    for k in 0..<rank {
      out_ids[o * rank + k] = ids[i * rank + k]
    }
    from[o] = i
    reverse_map[i] = o
  }
  for r in 0..<rows {
    if filled[r] == 0 {
      out_ids[starts[r] * rank] = r
      from[starts[r]] = count
    }
  }
  let candidates = concat([values, { ..default_value, shape: [1], }], 0)
  [
    Value::host([total, rank], I32(out_ids)),
    Value::host([total], host(candidates).take(from)),
    Value::host([rows], Bool(empty)),
    Value::host([count], I32(reverse_map)),
  ]
}

///|
fn sparse_reshape(
  indices : Value,
  dense_shape : Value,
  new_shape : Value,
) -> Array[Value] raise TfError {
  let ids = host(indices).ints()
  let from = Array::from_fixed_array(host(dense_shape).ints())
  let to = infer_shape(
    size_of(from),
    Array::from_fixed_array(host(new_shape).ints()),
  )
  let count = indices.shape[0]
  let s = strides_of(from)
  let t = strides_of(to)
  let r = alloc_i32(count * to.length())
  for i in 0..<count {
    let mut id = 0
    for j in 0..<from.length() {
      id += ids[i * from.length() + j] * s[j]
    }
    for j in 0..<to.length() {
      r[i * to.length() + j] = id / t[j]
      id = id % t[j]
    }
  }
  let shape = alloc_i32(to.length())
  for i, d in to {
    shape[i] = d
  }
  [
    Value::host([count, to.length()], I32(r)),
    Value::host([to.length()], I32(shape)),
  ]
}

///|
/// Resolves a `-1` in a requested shape, and checks that the size is right.
pub fn infer_shape(
  size : Int32,
  shape : Array[Int32],
) -> Array[Int32] raise TfError {
  let mut known = 1
  let mut unknown = -1
  for i, d in shape {
    if d == -1 {
      guard unknown < 0 else {
        raise InvalidArgument(
          "Shapes can only have 1 implicit size. Found -1 at dim \{unknown} and dim \{i}",
        )
      }
      unknown = i
    } else if d < 0 {
      raise InvalidArgument("Shapes can not be < 0. Found \{d} at dim \{i}")
    } else {
      known *= d
    }
  }
  let r = shape.copy()
  if unknown >= 0 {
    guard known > 0 && size % known == 0 else {
      raise ShapeMismatch(
        "The implicit shape can't be a fractional number. Got \{size} / \{known}",
      )
    }
    r[unknown] = size / known
  } else {
    guard known == size else {
      raise ShapeMismatch(
        "Size(\{size}) must match the product of shape \{show_shape(shape)}",
      )
    }
  }
  r
}

///|
fn sparse_segment_reduce(
  data : Value,
  indices : Value,
  segment_ids : Value,
  mean : Bool,
) -> Value raise TfError {
  let a = host(data).view()
  let ids = host(indices).ints()
  let segments = host(segment_ids).ints()
  let n = ids.length()
  let rows = if n > 0 { segments[n - 1] + 1 } else { 0 }
  let shape = data.shape.copy()
  shape[0] = rows
  let slice = size_of(data.shape[1:].to_owned())
  let r = alloc_f64(size_of(shape))
  let counts = Array::make(Int32::max(rows, 0), 0)
  for i in 0..<n {
    let s = segments[i]
    guard s >= 0 && (i == 0 || s >= segments[i - 1]) else {
      raise InvalidArgument(
        "segment ids must be non-negative and not decreasing",
      )
    }
    guard ids[i] >= 0 && ids[i] < data.shape[0] else {
      raise InvalidArgument(
        "Bad: indices[\{i}] == \{ids[i]} out of range [0, \{data.shape[0]})",
      )
    }
    counts[s] += 1
    for k in 0..<slice {
      r[s * slice + k] = r[s * slice + k] + a[ids[i] * slice + k]
    }
  }
  if mean {
    for s in 0..<rows {
      if counts[s] > 0 {
        for k in 0..<slice {
          r[s * slice + k] = r[s * slice + k] / counts[s].to_double()
        }
      }
    }
  }
  Value::host(shape, Buffer::seal(data.dtype, r))
}
