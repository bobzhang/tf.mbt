///|
/// Moves `axes` to the end. Returns the elements in that order and the size of the
/// reduced part.
fn axes_last(
  x : Value,
  axes : Array[Int32],
) -> (FixedArray[Double], Int32) raise TfError {
  let rank = x.shape.length()
  let mut size = 1
  let mut in_order = true
  for i, a in axes {
    size *= x.shape[a]
    if a != rank - axes.length() + i {
      in_order = false
    }
  }
  if in_order {
    return (host(x).view(), size)
  }
  let perm = []
  for i in 0..<rank {
    if !axes.contains(i) {
      perm.push(i)
    }
  }
  perm.append(axes)
  (host(transpose(x, perm)).view(), size)
}

///|
fn reduce(op : ReduceOp, x : Value, axes : Array[Int32]) -> Value raise TfError {
  let (a, m) = axes_last(x, axes)
  let shape = reduced_shape(x.shape, axes, false)
  let dtype = match (op, x.dtype) {
    (All | Any, _) => DType::Bool
    (Mean, _) => F32
    (Sum | Prod, Bool) => I32
    (_, t) => t
  }
  let n = size_of(shape)
  let r = out(dtype, n)
  match op {
    Sum | Mean => {
      let scale = if op is Mean { 1.0 / m.to_double() } else { 1.0 }
      for i in 0..<n {
        let mut acc = 0.0
        let o = i * m
        for k in 0..<m {
          acc += a[o + k]
        }
        r[i] = acc * scale
      }
    }
    _ => {
      let (init, f) : (Double, (Double, Double) -> Double) = match op {
        Prod => (1.0, (p, v) => p * v)
        Max => (-1.0 / 0.0, (p, v) => if v > p || v.is_nan() { v } else { p })
        Min => (1.0 / 0.0, (p, v) => if v < p || v.is_nan() { v } else { p })
        All => (1.0, (p, v) => bit(p != 0 && v != 0))
        _ => (0.0, (p, v) => bit(p != 0 || v != 0))
      }
      for i in 0..<n {
        let mut acc = init
        let o = i * m
        for k in 0..<m {
          acc = f(acc, a[o + k])
        }
        r[i] = acc
      }
    }
  }
  Value::host(shape, Buffer::seal(dtype, r))
}

///|
fn arg_reduce(
  x : Value,
  axis : Int32,
  better : (Double, Double) -> Bool,
) -> Value raise TfError {
  let (a, m) = axes_last(x, [axis])
  let shape = reduced_shape(x.shape, [axis], false)
  let r = alloc_i32(size_of(shape))
  for i in 0..<r.length() {
    let o = i * m
    let mut best = 0
    for k in 1..<m {
      if better(a[o + k], a[o + best]) {
        best = k
      }
    }
    r[i] = best
  }
  Value::host(shape, I32(r))
}

///|
fn cumulate(
  x : Value,
  axis : Int32,
  exclusive : Bool,
  reverse : Bool,
  init : Double,
  f : (Double, Double) -> Double,
) -> Value raise TfError {
  let a = host(x).view()
  let dtype = if x.dtype == Bool { DType::I32 } else { x.dtype }
  let r = out(dtype, a.length())
  let m = x.shape[axis]
  let step = strides_of(x.shape)[axis]
  let block = m * step
  for i in 0..<a.length() {
    // Visit the first element of every line along `axis`.
    if i % block >= step {
      continue
    }
    let mut acc = init
    for k in 0..<m {
      let j = i + (if reverse { m - 1 - k } else { k }) * step
      let next = f(acc, a[j])
      r[j] = if exclusive { acc } else { next }
      // Continue from the stored value, so that rounding matches tfjs.
      acc = if exclusive { next } else { r[j] }
    }
  }
  Value::host(x.shape, Buffer::seal(dtype, r))
}

///|
fn last_dim(shape : Array[Int32]) -> Int32 {
  if shape.is_empty() {
    1
  } else {
    shape[shape.length() - 1]
  }
}

///|
fn row_max(a : FixedArray[Double], o : Int32, m : Int32) -> Double {
  let mut hi = -1.0 / 0.0
  for k in 0..<m {
    if a[o + k] > hi {
      hi = a[o + k]
    }
  }
  hi
}

///|
fn softmax(x : Value) -> Value raise TfError {
  let a = host(x).view()
  let r = out(F32, a.length())
  let m = last_dim(x.shape)
  for o = 0; o < a.length(); o = o + m {
    // Subtracting the maximum keeps the exponentials finite.
    let hi = row_max(a, o, m)
    let mut sum = 0.0
    for k in 0..<m {
      let e = @math.exp(a[o + k] - hi)
      r[o + k] = e
      sum += e
    }
    for k in 0..<m {
      r[o + k] = r[o + k] / sum
    }
  }
  Value::host(x.shape, Buffer::seal(F32, r))
}

///|
fn log_softmax(x : Value) -> Value raise TfError {
  let a = host(x).view()
  let r = out(F32, a.length())
  let m = last_dim(x.shape)
  for o = 0; o < a.length(); o = o + m {
    let hi = row_max(a, o, m)
    let mut sum = 0.0
    for k in 0..<m {
      sum += @math.exp(a[o + k] - hi)
    }
    let log_sum = @math.ln(sum)
    for k in 0..<m {
      r[o + k] = a[o + k] - hi - log_sum
    }
  }
  Value::host(x.shape, Buffer::seal(F32, r))
}
