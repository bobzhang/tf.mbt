// Ragged tensors: the concatenated rows, and where each of them starts (`splits`).

///|
fn ragged_range(
  starts : Value,
  limits : Value,
  deltas : Value,
) -> Array[Value] raise TfError {
  let mut rows = 1
  let mut known = false
  for x in [starts, limits, deltas] {
    match x.shape {
      [] => ()
      [n] => {
        guard !known || n == rows else {
          raise ShapeMismatch(
            "starts, limits, and deltas must have the same shape",
          )
        }
        rows = n
        known = true
      }
      _ =>
        raise ShapeMismatch(
          "starts, limits and deltas must be scalars or vectors",
        )
    }
  }
  let read = (x : Value) => {
    let view = host(x).view()
    let step = x.shape.length()
    (row : Int32) => view[row * step]
  }
  let (start, limit, delta) = (read(starts), read(limits), read(deltas))
  let splits = [0]
  let values = []
  for row in 0..<rows {
    let (from, to, by) = (start(row), limit(row), delta(row))
    guard by != 0 else { raise InvalidArgument("Requires delta != 0") }
    let size = Double::max(0, ((to - from) / by).ceil())
    guard size + values.length().to_double() <= 2147483647.0 else {
      raise InvalidArgument("Requires ((limit - start) / delta) <= 2147483647")
    }
    for i in 0..<size.to_int() {
      values.push(from + i.to_double() * by)
    }
    splits.push(values.length())
  }
  let dense = if starts.dtype == I32 {
    i32_vector(values.map(x => x.to_int()))
  } else {
    let r = alloc_f32(values.length())
    for i, x in values {
      r[i] = Float::from_double(x)
    }
    Value::host([values.length()], F32(r))
  }
  [i32_vector(splits), dense]
}

///|
fn check_splits(
  splits : FixedArray[Int32],
  values : Int32,
) -> Unit raise TfError {
  let n = splits.length()
  guard n > 0 else { raise InvalidArgument("Ragged splits may not be empty") }
  guard splits[0] >= 0 else {
    raise InvalidArgument("Ragged splits must be non-negative")
  }
  guard splits[n - 1] <= values else {
    raise InvalidArgument("Ragged splits must not point past values")
  }
  for i in 1..<n {
    guard splits[i - 1] <= splits[i] else {
      raise InvalidArgument("Ragged splits must be sorted in ascending order")
    }
  }
}

///|
/// Selects rows of a ragged tensor. `xs` has its splits, from the outermost to the
/// innermost, then the values and the indices of the rows.
fn ragged_gather(xs : Array[Value]) -> Array[Value] raise TfError {
  let depth = xs.length() - 2
  let (values, indices) = (xs[depth], xs[depth + 1])
  guard depth > 0 else {
    raise InvalidArgument("paramsNestedSplits must be non empty")
  }
  guard values.shape is [count, .. element] else {
    raise ShapeMismatch("params.rank must be nonzero")
  }
  let splits = []
  for i in 0..<depth {
    guard xs[i].shape is [_] else {
      raise ShapeMismatch("Split tensors must be vectors")
    }
    splits.push(host(xs[i]).ints())
  }
  for i, s in splits {
    check_splits(
      s,
      if i + 1 < depth {
        splits[i + 1].length() - 1
      } else {
        count
      },
    )
  }
  let ids = host(indices).ints()
  let rows = splits[0].length() - 1
  let out : Array[Array[Int32]] = []
  // Further dimensions of the indices are uniform.
  let mut outer = 1
  for d in 1..<indices.shape.length() {
    outer *= indices.shape[d - 1]
    let length = indices.shape[d]
    out.push(Array::makei(outer + 1, i => i * length))
  }
  // A scalar index removes the outermost dimension.
  let first = if indices.shape.is_empty() { 1 } else { 0 }
  let nested = Array::makei(depth, _ => [0])
  let selected = []
  for i, id in ids {
    guard id >= 0 && id < rows else {
      raise InvalidArgument("indices[\{i}] = \{id} is not in [0, \{rows})")
    }
    let mut start = id
    let mut limit = id + 1
    for d, s in splits {
      let row = nested[d]
      let delta = row[row.length() - 1] - s[start]
      for j in start..<limit {
        row.push(s[j + 1] + delta)
      }
      start = s[start]
      limit = s[limit]
    }
    for j in start..<limit {
      selected.push(j)
    }
  }
  for d in first..<depth {
    out.push(nested[d])
  }
  let r = out.map(i32_vector)
  let size = size_of(element.to_owned())
  let from = alloc_i32(selected.length() * size)
  for i, row in selected {
    for k in 0..<size {
      from[i * size + k] = row * size + k
    }
  }
  r.push(
    Value::host(
      [selected.length()] + element.to_owned(),
      host(values).take(from),
    ),
  )
  r
}

///|
/// The row of every value.
fn Partition::rows(
  self : Partition,
  values : FixedArray[Int32],
  parents : Int32,
) -> Array[Int32] raise TfError {
  match self {
    ValueRowIds => {
      for id in values {
        guard id >= 0 && id < parents else {
          raise InvalidArgument(
            "Got valueRowId=\{id}, which is not less than \{parents}",
          )
        }
      }
      Array::from_fixed_array(values)
    }
    RowSplits => {
      guard values.length() - 1 <= parents else {
        raise InvalidArgument(
          "Row partition size is greater than output size: \{values.length() - 1} > \{parents}",
        )
      }
      check_splits(values, 2147483647)
      let rows = []
      for i in 1..<values.length() {
        for _ in values[i - 1]..<values[i] {
          rows.push(i - 1)
        }
      }
      rows
    }
    FirstDimSize =>
      raise Unsupported("Cannot handle partition type FIRST_DIM_SIZE here")
  }
}

///|
/// Converts a ragged tensor to a dense one. `xs` has the shape, values and default
/// value, followed by the partitions.
fn ragged_to_dense(
  xs : Array[Value],
  partitions : Array[Partition],
) -> Value raise TfError {
  let (shape, values, default) = (xs[0], xs[1], xs[2])
  guard partitions is [first, ..] && xs.length() == partitions.length() + 3 else {
    raise InvalidArgument(
      "No row_partition_types given, or not one per tensor.",
    )
  }
  let first_values = host(xs[3]).ints()
  guard first_values.length() > 0 else {
    raise InvalidArgument(
      "Invalid first partition input. Tensor requires at least one element.",
    )
  }
  let (rows, skipped) = match first {
    FirstDimSize => (first_values[0], 1)
    RowSplits => (first_values.length() - 1, 0)
    ValueRowIds =>
      raise Unsupported("Cannot handle VALUE_ROWIDS in first dimension.")
  }
  let ragged = partitions.length() - skipped
  guard values.shape is [_, .. element] else {
    raise ShapeMismatch("the values of a ragged tensor cannot be a scalar")
  }
  let rank = ragged + 1 + element.length()
  let size = match shape.shape {
    [] => {
      guard host(shape).ints()[0] == -1 else {
        raise InvalidArgument(
          "The only valid scalar shape tensor is the fully unknown shape specified as -1.",
        )
      }
      Array::make(rank, -1)
    }
    _ => Array::from_fixed_array(host(shape).ints())
  }
  guard size.length() == rank && size.all(d => d >= -1) else {
    raise ShapeMismatch(
      "rt input.shape and shape=\{show_shape(size)} are incompatible: rt input.rank = \{rank}",
    )
  }
  for i, d in element {
    let at = ragged + 1 + i
    guard size[at] < 0 || size[at] == d else {
      raise ShapeMismatch(
        "rt input.shape and shape=\{show_shape(size)} are incompatible: rt input.shape[\{at}] = \{d}",
      )
    }
    size[at] = d
  }
  if size[0] < 0 {
    size[0] = rows
  }
  // For every value, its position in the ragged dimensions so far, or -1 if it is
  // outside of the output.
  let mut positions = Array::makei(rows, i => if i < size[0] { i } else { -1 })
  for d in 1..<=ragged {
    let k = d - 1 + skipped
    let parents = partitions[k].rows(host(xs[3 + k]).ints(), positions.length())
    // The column of every value: its number among those of the same row.
    let columns = []
    let mut width = 0
    for i, parent in parents {
      let column = if i > 0 && parents[i - 1] == parent {
        columns[i - 1] + 1
      } else {
        0
      }
      columns.push(column)
      width = Int32::max(width, column + 1)
    }
    if size[d] < 0 {
      size[d] = width
    }
    let limit = size[d]
    let previous = positions
    positions = parents.mapi((i, parent) => {
      if previous[parent] < 0 || columns[i] >= limit {
        -1
      } else {
        previous[parent] * limit + columns[i]
      }
    })
  }
  guard values.shape[0] >= positions.length() else {
    raise InvalidArgument(
      "the partitions describe \{positions.length()} values, but there are \{values.shape[0]}",
    )
  }
  let inner = element.to_owned()
  guard default.shape.length() < values.shape.length() &&
    broadcast_shape(default.shape, inner) == inner else {
    raise ShapeMismatch(
      "defaultValue.shape=\{show_shape(default.shape)} and ragged tensor flatValues.shape=\{show_shape(values.shape)} are incompatible",
    )
  }
  // Everything is taken from the values, followed by the default value.
  let element_size = size_of(inner)
  let total = size_of(size)
  let from = alloc_i32(total)
  let defaults = size_of(values.shape)
  let strides = broadcast_strides(default.shape, inner)
  let inner_strides = strides_of(inner)
  let default_ids = Array::makei(element_size, i => {
    let mut id = defaults
    for d in 0..<inner.length() {
      id += i / inner_strides[d] % inner[d] * strides[d]
    }
    id
  })
  for i in 0..<total {
    from[i] = default_ids[i % element_size]
  }
  for i, position in positions {
    if position >= 0 {
      for k in 0..<element_size {
        from[position * element_size + k] = i * element_size + k
      }
    }
  }
  let all = concat(
    [
      { ..values, shape: [defaults], },
      { ..default, shape: [size_of(default.shape)], },
    ],
    0,
  )
  Value::host(size, host(all).take(from))
}
