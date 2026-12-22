///|
fn transpose(x : Value, perm : Array[Int32]) -> Value raise TfError {
  let strides = strides_of(x.shape)
  let shape = perm.map(p => x.shape[p])
  let index = strided_index(shape, perm.map(p => strides[p]), 0)
  Value::host(shape, host(x).take(index))
}

///|
fn broadcast_to(x : Value, shape : Array[Int32]) -> Value raise TfError {
  let index = strided_index(shape, broadcast_strides(x.shape, shape), 0)
  Value::host(shape, host(x).take(index))
}

///|
fn slice(
  x : Value,
  begin : Array[Int32],
  size : Array[Int32],
) -> Value raise TfError {
  let strides = strides_of(x.shape)
  let mut offset = 0
  for d, b in begin {
    offset += b * strides[d]
  }
  let index = strided_index(size, strides, offset)
  Value::host(size, host(x).take(index))
}

///|
fn concat(xs : Array[Value], axis : Int32) -> Value raise TfError {
  let shape = xs[0].shape.copy()
  shape[axis] = 0
  for x in xs {
    shape[axis] += x.shape[axis]
  }
  let outer = size_of(shape[:axis].to_owned())
  let inner = size_of(shape[axis + 1:].to_owned())
  let r = Buffer::zeros(xs[0].dtype, size_of(shape))
  let row = shape[axis] * inner
  let mut start = 0
  for x in xs {
    let run = x.shape[axis] * inner
    let src = host(x)
    for i in 0..<outer {
      src.blit(i * run, r, i * row + start, run)
    }
    start += run
  }
  Value::host(shape, r)
}

///|
/// Flat source indices when every dimension is remapped on its own: coordinate `i`
/// of dimension `d` reads coordinate `maps[d][i]`, or nothing if that is negative.
fn mapped_index(
  shape : Array[Int32],
  maps : Array[Array[Int32]],
) -> FixedArray[Int32] {
  let strides = strides_of(shape)
  let mut index = FixedArray::make(1, 0)
  for d, map in maps {
    let m = map.length()
    let next = alloc_i32(index.length() * m)
    for i in 0..<index.length() {
      let base = index[i]
      for k in 0..<m {
        next[i * m + k] = if base < 0 || map[k] < 0 {
          -1
        } else {
          base + map[k] * strides[d]
        }
      }
    }
    index = next
  }
  index
}

///|
fn pad(
  x : Value,
  paddings : Array[(Int32, Int32)],
  value : Double,
) -> Value raise TfError {
  let maps = []
  for d, p in paddings {
    let n = x.shape[d]
    maps.push(
      Array::makei(p.0 + n + p.1, i => {
        if i < p.0 || i >= p.0 + n {
          -1
        } else {
          i - p.0
        }
      }),
    )
  }
  let index = mapped_index(x.shape, maps)
  let shape = maps.map(m => m.length())
  let src = host(x)
  if value == 0 {
    return Value::host(shape, src.take(index))
  }
  let a = src.view()
  let r = out(x.dtype, index.length())
  for i in 0..<index.length() {
    let j = index[i]
    r[i] = if j < 0 { value } else { a[j] }
  }
  Value::host(shape, Buffer::seal(x.dtype, r))
}

///|
fn tile(x : Value, reps : Array[Int32]) -> Value raise TfError {
  let maps = []
  for d, r in reps {
    let n = x.shape[d]
    maps.push(Array::makei(n * r, i => i % n))
  }
  Value::host(
    maps.map(m => m.length()),
    host(x).take(mapped_index(x.shape, maps)),
  )
}

///|
fn reverse(x : Value, axes : Array[Int32]) -> Value raise TfError {
  let strides = strides_of(x.shape)
  let mut offset = 0
  for a in axes {
    offset += (x.shape[a] - 1) * strides[a]
    strides[a] = -strides[a]
  }
  Value::host(x.shape, host(x).take(strided_index(x.shape, strides, offset)))
}

///|
fn gather(
  x : Value,
  indices : Value,
  axis : Int32,
  batch_dims : Int32,
) -> Value raise TfError {
  let batch = size_of(x.shape[:batch_dims].to_owned())
  let outer = size_of(x.shape[batch_dims:axis].to_owned())
  let inner = size_of(x.shape[axis + 1:].to_owned())
  let n = x.shape[axis]
  let ids = host(indices).ints()
  let count = if batch == 0 { 0 } else { ids.length() / batch }
  for i in 0..<ids.length() {
    guard ids[i] >= 0 && ids[i] < n else {
      raise InvalidArgument(
        "GatherV2: the index value \{ids[i]} is not in [0, \{n - 1}]",
      )
    }
  }
  let index = alloc_i32(batch * outer * count * inner)
  let mut p = 0
  for b in 0..<batch {
    for o in 0..<outer {
      let base = (b * outer + o) * n * inner
      for i in 0..<count {
        let from = base + ids[b * count + i] * inner
        for k in 0..<inner {
          index[p] = from + k
          p += 1
        }
      }
    }
  }
  let shape = x.shape[:axis].to_owned() +
    indices.shape[batch_dims:].to_owned() +
    x.shape[axis + 1:].to_owned()
  Value::host(shape, host(x).take(index))
}

///|
/// Offsets of the slices addressed by the rows of an index tensor, and the size of
/// one slice.
fn slice_offsets(
  indices : Value,
  shape : Array[Int32],
) -> (Array[Int32], Int32) raise TfError {
  let ids = host(indices).ints()
  let depth = if indices.shape.length() <= 1 {
    if indices.shape.is_empty() || shape.length() > 1 {
      last_dim(indices.shape)
    } else {
      1
    }
  } else {
    last_dim(indices.shape)
  }
  guard depth <= shape.length() else {
    raise ShapeMismatch(
      "Index vectors of length \{depth} are too long for shape \{show_shape(shape)}",
    )
  }
  let strides = strides_of(shape)
  let slice = size_of(shape[depth:].to_owned())
  let n = if depth == 0 { 1 } else { ids.length() / depth }
  let r = []
  for i in 0..<n {
    let mut o = 0
    for d in 0..<depth {
      let v = ids[i * depth + d]
      guard v >= 0 && v < shape[d] else {
        raise InvalidArgument(
          "Invalid indices: \{v} in dimension \{d} does not index into \{show_shape(shape)}",
        )
      }
      o += v * strides[d]
    }
    r.push(o)
  }
  (r, slice)
}

///|
fn gather_nd(x : Value, indices : Value) -> Value raise TfError {
  let (offsets, slice) = slice_offsets(
    // A vector is a single index here, never a list of them.
    if indices.shape.length() == 1 {
      { ..indices, shape: [1, indices.shape[0]], }
    } else {
      indices
    },
    x.shape,
  )
  let index = alloc_i32(offsets.length() * slice)
  for i, o in offsets {
    for k in 0..<slice {
      index[i * slice + k] = o + k
    }
  }
  let rank = indices.shape.length()
  let shape = indices.shape[:rank - 1].to_owned() +
    x.shape[last_dim(indices.shape):].to_owned()
  Value::host(shape, host(x).take(index))
}

///|
/// Writes (or adds) `updates` into a copy of `into`. A scalar update is repeated.
fn scatter(
  into : Value,
  indices : Value,
  updates : Value,
  accumulate~ : Bool,
) -> Value raise TfError {
  let (offsets, slice) = slice_offsets(indices, into.shape)
  if host(into) is Str(_) {
    let r = host(into).copy()
    let src = host(updates)
    for i, o in offsets {
      src.blit(
        if updates.shape.is_empty() {
          0
        } else {
          i * slice
        },
        r,
        o,
        slice,
      )
    }
    return Value::host(into.shape, r)
  }
  let base = host(into).view()
  let u = host(updates).view()
  let r = out(into.dtype, base.length())
  for i in 0..<base.length() {
    r[i] = base[i]
  }
  let single = u.length() == 1
  for i, o in offsets {
    for k in 0..<slice {
      let v = if single { u[0] } else { u[i * slice + k] }
      r[o + k] = if accumulate { r[o + k] + v } else { v }
    }
  }
  Value::host(into.shape, Buffer::seal(into.dtype, r))
}

///|
fn one_hot(
  indices : Value,
  depth : Int32,
  on : Double,
  off : Double,
  dtype : DType,
) -> Value raise TfError {
  let ids = host(indices).ints()
  let r = out(dtype, ids.length() * depth)
  if off != 0 {
    for i in 0..<r.length() {
      r[i] = off
    }
  }
  for i in 0..<ids.length() {
    if ids[i] >= 0 && ids[i] < depth {
      r[i * depth + ids[i]] = on
    }
  }
  Value::host(indices.shape + [depth], Buffer::seal(dtype, r))
}

///|
fn unsorted_segment_sum(
  x : Value,
  segment_ids : Value,
  num_segments : Int32,
) -> Value raise TfError {
  let a = host(x).view()
  let ids = host(segment_ids).ints()
  let dtype = if x.dtype == Bool { DType::I32 } else { x.dtype }
  let slice = if ids.length() == 0 { 0 } else { a.length() / ids.length() }
  let shape = [num_segments] + x.shape[segment_ids.shape.length():].to_owned()
  let r = out(dtype, size_of(shape))
  for i in 0..<ids.length() {
    // Ids outside of the range are dropped.
    if ids[i] >= 0 && ids[i] < num_segments {
      for k in 0..<slice {
        r[ids[i] * slice + k] = r[ids[i] * slice + k] + a[i * slice + k]
      }
    }
  }
  Value::host(shape, Buffer::seal(dtype, r))
}

///|
fn top_k(x : Value, k : Int32) -> Array[Value] raise TfError {
  let a = host(x).view()
  let m = last_dim(x.shape)
  let rows = if m == 0 { 0 } else { a.length() / m }
  let values = out(x.dtype, rows * k)
  let indices = alloc_i32(rows * k)
  for i in 0..<rows {
    let order = Array::makei(m, j => j)
    order.sort_by((p, q) => {
      let c = a[i * m + q].compare(a[i * m + p])
      if c == 0 {
        p.compare(q)
      } else {
        c
      }
    })
    for j in 0..<k {
      values[i * k + j] = a[i * m + order[j]]
      indices[i * k + j] = order[j]
    }
  }
  let shape = x.shape.copy()
  shape[shape.length() - 1] = k
  [
    Value::host(shape, Buffer::seal(x.dtype, values)),
    Value::host(shape, I32(indices)),
  ]
}

///|
fn unique(x : Value, axis : Int32) -> Array[Value] raise TfError {
  let n = x.shape[axis]
  let outer = size_of(x.shape[:axis].to_owned())
  let inner = size_of(x.shape[axis + 1:].to_owned())
  let src = host(x)
  let element : (Int32) -> String = match src {
    Str(a) => i => a[i]
    _ => {
      let a = src.view()
      i => a[i].to_string()
    }
  }
  let seen : Map[String, Int32] = Map([])
  let indices = alloc_i32(n)
  let firsts = []
  for i in 0..<n {
    let key = StringBuilder()
    for o in 0..<outer {
      for k in 0..<inner {
        // Prefix every part with its length, so that keys are unambiguous.
        let part = element((o * n + i) * inner + k)
        key.write_string("\{part.length()}:")
        key.write_string(part)
      }
    }
    let key = key.to_string()
    match seen.get(key) {
      Some(j) => indices[i] = j
      None => {
        indices[i] = firsts.length()
        seen[key] = firsts.length()
        firsts.push(i)
      }
    }
  }
  let picks = alloc_i32(firsts.length())
  for i, f in firsts {
    picks[i] = f
  }
  [
    gather(x, Value::host([firsts.length()], I32(picks)), axis, 0),
    Value::host([n], I32(indices)),
  ]
}

///|
fn search_sorted(
  sorted : Value,
  values : Value,
  right : Bool,
) -> Value raise TfError {
  let a = host(sorted).view()
  let v = host(values).view()
  let n = last_dim(sorted.shape)
  let m = last_dim(values.shape)
  let r = alloc_i32(v.length())
  for i in 0..<v.length() {
    let base = i / m * n
    let mut lo = 0
    let mut hi = n
    while lo < hi {
      let mid = (lo + hi) / 2
      let below = if right {
        a[base + mid] <= v[i]
      } else {
        a[base + mid] < v[i]
      }
      if below {
        lo = mid + 1
      } else {
        hi = mid
      }
    }
    r[i] = lo
  }
  Value::host(values.shape, I32(r))
}

///|
fn bincount(
  x : Value,
  weights : Value,
  size : Int32,
  binary_output : Bool,
) -> Value raise TfError {
  let ids = host(x).ints()
  let w = host(weights).view()
  let cols = last_dim(x.shape)
  let shape = if x.shape.length() == 2 { [x.shape[0], size] } else { [size] }
  let r = out(weights.dtype, size_of(shape))
  for i in 0..<ids.length() {
    guard ids[i] >= 0 else {
      raise InvalidArgument("Input x must be non-negative!")
    }
    if ids[i] < size {
      let row = if x.shape.length() == 2 { i / cols } else { 0 }
      let o = row * size + ids[i]
      r[o] = if binary_output {
        1
      } else if w.length() > 0 {
        r[o] + w[i]
      } else {
        r[o] + 1
      }
    }
  }
  Value::host(shape, Buffer::seal(weights.dtype, r))
}
