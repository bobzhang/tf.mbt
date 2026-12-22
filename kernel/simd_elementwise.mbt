///|
/// Applies `f` to `n` elements. The remainder goes through `f` as well, so results do
/// not depend on the position of an element.
#inline
fn map_floats(
  a : FixedArray[Float],
  from : Int32,
  r : FixedArray[Float],
  to : Int32,
  n : Int32,
  f : (V128) -> V128,
) -> Unit {
  check_floats(a, from, n)
  check_floats(r, to, n)
  let src = as_bytes(a)
  let dst = as_bytes(r)
  let whole = n & -4
  for k = 0; k < whole; k = k + 4 {
    store(dst, to + k, f(load(src, from + k)))
  }
  if whole < n {
    let rest = n - whole
    store_part(r, to + whole, rest, f(load_part(a, from + whole, rest)))
  }
}

///|
/// `exp`, accurate to about 1 unit in the last place (Cephes' `expf`).
#inline
fn exp_ps(x : V128) -> V128 {
  // Everything outside of this range is 0 or infinity anyway.
  let x = @simd.f32x4_min(@simd.f32x4_max(x, splat(-104)), splat(89))
  // x = n * ln 2 + r, with ln 2 split in two to keep `r` exact.
  let n = @simd.f32x4_nearest(@simd.f32x4_mul(x, splat(1.44269504088896341)))
  let r = @simd.f32x4_sub(x, @simd.f32x4_mul(n, splat(0.693359375)))
  let r = @simd.f32x4_add(r, @simd.f32x4_mul(n, splat(2.12194440e-4)))
  let p = splat(1.9875691500e-4)
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, r), splat(1.3981999507e-3))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, r), splat(8.3334519073e-3))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, r), splat(4.1665795894e-2))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, r), splat(1.6666665459e-1))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, r), splat(5.0000001201e-1))
  let p = @simd.f32x4_mul(@simd.f32x4_mul(p, r), r)
  let y = @simd.f32x4_add(@simd.f32x4_add(p, r), splat(1))
  // Multiply by 2^n in two steps: 2^n alone may not be a normal number.
  let n = @simd.i32x4_trunc_sat_f32x4_s(n)
  let half = @simd.i32x4_shr_s(n, 1)
  let y = @simd.f32x4_mul(y, power_of_two(half))
  @simd.f32x4_mul(y, power_of_two(@simd.i32x4_sub(n, half)))
}

///|
#inline
fn power_of_two(n : V128) -> V128 {
  @simd.i32x4_shl(@simd.i32x4_add(n, @simd.i32x4_splat(127)), 23)
}

///|
#inline
fn sigmoid_ps(x : V128) -> V128 {
  // Using e^-|x| keeps the precision of tiny results.
  let e = exp_ps(@simd.f32x4_neg(@simd.f32x4_abs(x)))
  let one = splat(1)
  let numerator = @simd.v128_bitselect(e, one, @simd.f32x4_lt(x, splat(0)))
  @simd.f32x4_div(numerator, @simd.f32x4_add(one, e))
}

///|
/// Cephes' `tanhf`.
#inline
fn tanh_ps(x : V128) -> V128 {
  let a = @simd.f32x4_abs(x)
  let z = @simd.f32x4_mul(x, x)
  let p = splat(-5.70498872745e-3)
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, z), splat(2.06390887954e-2))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, z), splat(-5.37397155531e-2))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, z), splat(1.33314422036e-1))
  let p = @simd.f32x4_add(@simd.f32x4_mul(p, z), splat(-3.33332819422e-1))
  let small = @simd.f32x4_add(@simd.f32x4_mul(@simd.f32x4_mul(p, z), x), x)
  let one = splat(1)
  let e = exp_ps(@simd.f32x4_add(a, a))
  let large = @simd.f32x4_sub(
    one,
    @simd.f32x4_div(splat(2), @simd.f32x4_add(e, one)),
  )
  let sign = @simd.v128_and_(x, @simd.i32x4_splat(0x80000000))
  let large = @simd.v128_or_(large, sign)
  @simd.v128_bitselect(small, large, @simd.f32x4_lt(a, splat(0.625)))
}

///|
fn simd_unary(op : UnaryOp, x : Value) -> Value? raise TfError {
  guard floats(x) is Some(a) else { return None }
  let n = a.length()
  let zero = splat(0)
  let one = splat(1)
  // Operations without a vector version must not allocate.
  match op {
    Abs
    | Ceil
    | Exp
    | Floor
    | Neg
    | Reciprocal
    | Relu
    | Relu6
    | Round
    | Rsqrt
    | Sigmoid
    | Sqrt
    | Square
    | Tanh
    | Step(_)
    | LeakyRelu(_)
    | ClipByValue(_, _) => ()
    _ => return None
  }
  let r = alloc_f32(n)
  match op {
    Abs => map_floats(a, 0, r, 0, n, v => @simd.f32x4_abs(v))
    Ceil => map_floats(a, 0, r, 0, n, v => @simd.f32x4_ceil(v))
    Exp => map_floats(a, 0, r, 0, n, v => exp_ps(v))
    Floor => map_floats(a, 0, r, 0, n, v => @simd.f32x4_floor(v))
    Neg => map_floats(a, 0, r, 0, n, v => @simd.f32x4_neg(v))
    Reciprocal => map_floats(a, 0, r, 0, n, v => @simd.f32x4_div(one, v))
    Relu => map_floats(a, 0, r, 0, n, v => @simd.f32x4_max(v, zero))
    Relu6 => {
      let six = splat(6)
      map_floats(a, 0, r, 0, n, v => {
        @simd.f32x4_min(@simd.f32x4_max(v, zero), six)
      })
    }
    // Rounds halves to even.
    Round => map_floats(a, 0, r, 0, n, v => @simd.f32x4_nearest(v))
    Rsqrt =>
      map_floats(a, 0, r, 0, n, v => @simd.f32x4_div(one, @simd.f32x4_sqrt(v)))
    Sigmoid => map_floats(a, 0, r, 0, n, v => sigmoid_ps(v))
    Sqrt => map_floats(a, 0, r, 0, n, v => @simd.f32x4_sqrt(v))
    Square => map_floats(a, 0, r, 0, n, v => @simd.f32x4_mul(v, v))
    Tanh => map_floats(a, 0, r, 0, n, v => tanh_ps(v))
    Step(alpha) => {
      let alpha = splat(alpha)
      map_floats(a, 0, r, 0, n, v => {
        let y = @simd.v128_bitselect(one, alpha, @simd.f32x4_gt(v, zero))
        @simd.v128_bitselect(y, v, @simd.f32x4_eq(v, v))
      })
    }
    LeakyRelu(alpha) => {
      let alpha = splat(alpha)
      map_floats(a, 0, r, 0, n, v => {
        @simd.v128_bitselect(
          @simd.f32x4_mul(alpha, v),
          v,
          @simd.f32x4_lt(v, zero),
        )
      })
    }
    ClipByValue(lo, hi) => {
      let lo = splat(lo)
      let hi = splat(hi)
      map_floats(a, 0, r, 0, n, v => @simd.f32x4_min(@simd.f32x4_max(v, lo), hi))
    }
    _ => return None
  }
  Some(Value::host(x.shape, F32(r)))
}

///|
/// Combines two rows of `n` elements. A step of 0 repeats the first element.
#inline
fn zip_floats(
  a : FixedArray[Float],
  i : Int32,
  si : Int32,
  b : FixedArray[Float],
  j : Int32,
  sj : Int32,
  r : FixedArray[Float],
  o : Int32,
  n : Int32,
  f : (V128, V128) -> V128,
) -> Unit {
  if n <= 0 {
    return
  }
  check_floats(a, i, if si == 0 { 1 } else { n })
  check_floats(b, j, if sj == 0 { 1 } else { n })
  check_floats(r, o, n)
  let x = as_bytes(a)
  let y = as_bytes(b)
  let dst = as_bytes(r)
  let whole = n & -4
  let rest = n - whole
  if si == 0 {
    let u = @simd.f32x4_splat(a[i])
    for k = 0; k < whole; k = k + 4 {
      let v = if sj == 0 { @simd.f32x4_splat(b[j]) } else { load(y, j + k) }
      store(dst, o + k, f(u, v))
    }
    if rest > 0 {
      let v = if sj == 0 {
        @simd.f32x4_splat(b[j])
      } else {
        load_part(b, j + whole, rest)
      }
      store_part(r, o + whole, rest, f(u, v))
    }
  } else if sj == 0 {
    let v = @simd.f32x4_splat(b[j])
    for k = 0; k < whole; k = k + 4 {
      store(dst, o + k, f(load(x, i + k), v))
    }
    if rest > 0 {
      store_part(r, o + whole, rest, f(load_part(a, i + whole, rest), v))
    }
  } else {
    for k = 0; k < whole; k = k + 4 {
      store(dst, o + k, f(load(x, i + k), load(y, j + k)))
    }
    if rest > 0 {
      let u = load_part(a, i + whole, rest)
      let v = load_part(b, j + whole, rest)
      store_part(r, o + whole, rest, f(u, v))
    }
  }
}

///|
fn simd_binary(op : BinaryOp, a : Value, b : Value) -> Value? raise TfError {
  match op {
    Add | Sub | Mul | RealDiv | Maximum | Minimum | SquaredDifference => ()
    _ => return None
  }
  guard floats(a) is Some(x) && floats(b) is Some(y) else { return None }
  let shape = broadcast_shape(a.shape, b.shape)
  guard size_of(shape) < 0x1fffffff else { return None }
  let r = alloc_f32(size_of(shape))
  let run : (Int32, Int32, Int32, Int32, Int32, Int32) -> Unit = match op {
    Add =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_add(u, v))
      }
    Sub =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_sub(u, v))
      }
    Mul =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_mul(u, v))
      }
    RealDiv =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_div(u, v))
      }
    Maximum =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_max(u, v))
      }
    Minimum =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => @simd.f32x4_min(u, v))
      }
    _ =>
      (o, i, si, j, sj, n) => {
        zip_floats(x, i, si, y, j, sj, r, o, n, (u, v) => {
          let d = @simd.f32x4_sub(u, v)
          @simd.f32x4_mul(d, d)
        })
      }
  }
  broadcast_rows(shape, a.shape, b.shape, run)
  Some(Value::host(shape, F32(r)))
}

///|
/// Batch normalization with one set of statistics per channel.
fn simd_batch_norm(
  x : Value,
  mean : Value,
  variance : Value,
  offset : Value,
  scale : Value,
  epsilon : Double,
) -> Value? raise TfError {
  guard floats(x) is Some(a) &&
    floats(mean) is Some(m) &&
    floats(variance) is Some(v) &&
    floats(offset) is Some(o) &&
    floats(scale) is Some(s) else {
    return None
  }
  let c = last_dim(x.shape)
  guard c >= 4 else { return None }
  // Statistics of a single element apply to all channels.
  let per_channel = (p : FixedArray[Float]) => {
    if p.length() == c {
      Some(p)
    } else if p.length() == 1 {
      Some(FixedArray::make(c, p[0]))
    } else {
      None
    }
  }
  guard per_channel(m) is Some(m) &&
    per_channel(v) is Some(v) &&
    per_channel(o) is Some(o) &&
    per_channel(s) is Some(s) else {
    return None
  }
  let factor = alloc_f32(c)
  for i in 0..<c {
    factor[i] = Float::from_double(
      s[i].to_double() / (v[i].to_double() + epsilon).sqrt(),
    )
  }
  let r = alloc_f32(a.length())
  for at = 0; at < a.length(); at = at + c {
    normalize_row(a, m, factor, o, r, at, c)
  }
  Some(Value::host(x.shape, F32(r)))
}

///|
/// `r[at + k] = (a[at + k] - m[k]) * f[k] + o[k]`
fn normalize_row(
  a : FixedArray[Float],
  m : FixedArray[Float],
  f : FixedArray[Float],
  o : FixedArray[Float],
  r : FixedArray[Float],
  at : Int32,
  n : Int32,
) -> Unit {
  check_floats(a, at, n)
  check_floats(r, at, n)
  check_floats(m, 0, n)
  check_floats(f, 0, n)
  check_floats(o, 0, n)
  let (x, y) = (as_bytes(a), as_bytes(r))
  let (mb, fb, ob) = (as_bytes(m), as_bytes(f), as_bytes(o))
  let whole = n & -4
  for k = 0; k < whole; k = k + 4 {
    let d = @simd.f32x4_sub(load(x, at + k), load(mb, k))
    store(
      y,
      at + k,
      @simd.f32x4_add(@simd.f32x4_mul(d, load(fb, k)), load(ob, k)),
    )
  }
  for k in whole..<n {
    r[at + k] = (a[at + k] - m[k]) * f[k] + o[k]
  }
}
