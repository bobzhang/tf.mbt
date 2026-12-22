///|
/// Sums in double precision, like the CPU backend: adding up many floats loses too
/// many digits otherwise.
fn sum_floats(a : FixedArray[Float], from : Int32, n : Int32) -> Double {
  check_floats(a, from, n)
  let src = as_bytes(a)
  let mut s0 = @simd.f64x2_splat(0)
  let mut s1 = s0
  let whole = n & -4
  for k = 0; k < whole; k = k + 4 {
    let v = load(src, from + k)
    s0 = @simd.f64x2_add(s0, @simd.f64x2_promote_low_f32x4(v))
    s1 = @simd.f64x2_add(s1, @simd.f64x2_promote_low_f32x4(high_half(v)))
  }
  let s = @simd.f64x2_add(s0, s1)
  let mut sum = @simd.f64x2_extract_lane(s, 0) + @simd.f64x2_extract_lane(s, 1)
  for k in whole..<n {
    sum += a[from + k].to_double()
  }
  sum
}

///|
/// Moves the last two floats to the front.
#inline
fn high_half(v : V128) -> V128 {
  @simd.i8x16_shuffle(
    v, v, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15,
  )
}

///|
/// `acc[k] += a[from + k]`
fn accumulate_row(
  acc : FixedArray[Double],
  a : FixedArray[Float],
  from : Int32,
) -> Unit {
  let n = acc.length()
  check_floats(a, from, n)
  let src = as_bytes(a)
  let dst = f64_as_bytes(acc)
  let whole = n & -4
  for k = 0; k < whole; k = k + 4 {
    let v = load(src, from + k)
    let o = k * 8
    @simd.v128_store(
      dst,
      o,
      @simd.f64x2_add(@simd.v128_load(dst, o), @simd.f64x2_promote_low_f32x4(v)),
    )
    @simd.v128_store(
      dst,
      o + 16,
      @simd.f64x2_add(
        @simd.v128_load(dst, o + 16),
        @simd.f64x2_promote_low_f32x4(high_half(v)),
      ),
    )
  }
  for k in whole..<n {
    acc[k] = acc[k] + a[from + k].to_double()
  }
}

///|
/// The largest (or smallest) element; NaN if there is any.
fn extreme(
  a : FixedArray[Float],
  from : Int32,
  n : Int32,
  max~ : Bool,
) -> Float {
  check_floats(a, from, n)
  let src = as_bytes(a)
  let start = splat(if max { -1.0 / 0.0 } else { 1.0 / 0.0 })
  let mut m = start
  let whole = n & -4
  if max {
    for k = 0; k < whole; k = k + 4 {
      m = @simd.f32x4_max(m, load(src, from + k))
    }
  } else {
    for k = 0; k < whole; k = k + 4 {
      m = @simd.f32x4_min(m, load(src, from + k))
    }
  }
  let mut result = @simd.f32x4_extract_lane(m, 0)
  let take = (v : Float) => {
    if v.is_nan() || (if max { v > result } else { v < result }) {
      result = v
    }
  }
  take(@simd.f32x4_extract_lane(m, 1))
  take(@simd.f32x4_extract_lane(m, 2))
  take(@simd.f32x4_extract_lane(m, 3))
  for k in whole..<n {
    take(a[from + k])
  }
  result
}

///|
/// Handles reductions over the leading or the trailing dimensions.
fn simd_reduce(
  op : ReduceOp,
  x : Value,
  axes : Array[Int32],
) -> Value? raise TfError {
  guard op is (Sum | Mean | Max | Min) else { return None }
  guard floats(x) is Some(a) else { return None }
  let rank = x.shape.length()
  let trailing = Array::makei(axes.length(), i => rank - axes.length() + i)
  let leading = Array::makei(axes.length(), i => i)
  let shape = reduced_shape(x.shape, axes, false)
  let n = size_of(shape)
  let m = axes.fold(init=1, (p, d) => p * x.shape[d])
  let scale = if op is Mean { 1.0 / m.to_double() } else { 1.0 }
  if axes == trailing {
    let r = alloc_f32(n)
    for i in 0..<n {
      r[i] = match op {
        Max => extreme(a, i * m, m, max=true)
        Min => extreme(a, i * m, m, max=false)
        _ => Float::from_double(sum_floats(a, i * m, m) * scale)
      }
    }
    return Some(Value::host(shape, F32(r)))
  }
  guard axes == leading else { return None }
  let r = alloc_f32(n)
  match op {
    Sum | Mean => {
      let acc = alloc_f64(n)
      for i in 0..<m {
        accumulate_row(acc, a, i * n)
      }
      for i in 0..<n {
        r[i] = Float::from_double(acc[i] * scale)
      }
    }
    _ => {
      let max = op is Max
      let start = Float::from_double(if max { -1.0 / 0.0 } else { 1.0 / 0.0 })
      r.fill(start)
      for i in 0..<m {
        if max {
          zip_floats(r, 0, 1, a, i * n, 1, r, 0, n, (u, v) => {
            @simd.f32x4_max(u, v)
          })
        } else {
          zip_floats(r, 0, 1, a, i * n, 1, r, 0, n, (u, v) => {
            @simd.f32x4_min(u, v)
          })
        }
      }
    }
  }
  Some(Value::host(shape, F32(r)))
}

///|
fn simd_softmax(x : Value) -> Value? raise TfError {
  guard floats(x) is Some(a) else { return None }
  let r = alloc_f32(a.length())
  let m = last_dim(x.shape)
  for o = 0; o < a.length(); o = o + m {
    // Subtracting the maximum keeps the exponentials finite.
    let hi = @simd.f32x4_splat(extreme(a, o, m, max=true))
    map_floats(a, o, r, o, m, v => exp_ps(@simd.f32x4_sub(v, hi)))
    let sum = splat(sum_floats(r, o, m))
    map_floats(r, o, r, o, m, v => @simd.f32x4_div(v, sum))
  }
  Some(Value::host(x.shape, F32(r)))
}
