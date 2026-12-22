///|
/// Constants of the self-normalizing activation, from
/// https://arxiv.org/abs/1706.02515
pub const SELU_SCALE_ALPHA : Double = 1.7580993408473768599402175208123

///|
pub const SELU_SCALE : Double = 1.0507009873554804934193349852946

///|
fn erf(x : Double) -> Double {
  let sign = if x < 0 { -1.0 } else { 1.0 }
  let v = x.abs()
  let t = 1.0 / (1.0 + 0.3275911 * v)
  sign *
  (
    1.0 -
    (
      (((1.061405429 * t + -1.453152027) * t + 1.421413741) * t + -0.284496736) *
      t +
      0.254829592
    ) *
    t *
    @math.exp(-v * v)
  )
}

///|
/// Rounds halves to the nearest even number.
fn round_half_even(x : Double) -> Double {
  let base = x.floor()
  let diff = x - base
  if diff < 0.5 {
    base
  } else if diff > 0.5 {
    x.ceil()
  } else if base % 2.0 == 0.0 {
    base
  } else {
    base + 1.0
  }
}

///|
fn softplus(x : Double) -> Double {
  // Avoid overflowing `exp` for large inputs and losing precision for small ones.
  let threshold = @math.ln(1.1920928955078125e-7) + 2.0
  if x > -threshold {
    x
  } else if x < threshold {
    @math.exp(x)
  } else {
    @math.ln(1.0 + @math.exp(x))
  }
}

///|
fn bit(b : Bool) -> Double {
  if b {
    1
  } else {
    0
  }
}

///|
fn UnaryOp::function(self : UnaryOp) -> (Double) -> Double {
  match self {
    Abs => x => x.abs()
    Acos => @math.acos
    Acosh => @math.acosh
    Asin => @math.asin
    Asinh => @math.asinh
    Atan => @math.atan
    Atanh => @math.atanh
    Ceil => x => x.ceil()
    Cos => @math.cos
    Cosh => @math.cosh
    Elu => x => if x >= 0 { x } else { @math.exp(x) - 1 }
    Erf => erf
    Exp => @math.exp
    Expm1 => @math.expm1
    Floor => x => x.floor()
    Log => @math.ln
    Log1p => @math.ln_1p
    Neg => x => -x
    Reciprocal => x => 1 / x
    Relu => x => if x <= 0 { 0 } else { x }
    Relu6 => x => if x <= 0 { 0 } else if x >= 6 { 6 } else { x }
    Round => round_half_even
    Rsqrt => x => 1 / x.sqrt()
    Selu =>
      x => {
        if x >= 0 {
          SELU_SCALE * x
        } else {
          SELU_SCALE_ALPHA * (@math.exp(x) - 1)
        }
      }
    Sigmoid => x => 1 / (1 + @math.exp(-x))
    // NaN has no sign and becomes 0, as in tfjs.
    Sign => x => if x < 0 { -1 } else if x > 0 { 1 } else { 0 }
    Sin => @math.sin
    Sinh => @math.sinh
    Softplus => softplus
    Sqrt => x => x.sqrt()
    Square => x => x * x
    Tan => @math.tan
    Tanh => @math.tanh
    IsFinite => x => bit(!x.is_nan() && !x.is_inf())
    IsInf => x => bit(x.is_inf())
    IsNaN => x => bit(x.is_nan())
    LogicalNot => x => bit(x == 0)
    Step(alpha) => x => if x.is_nan() { x } else if x > 0 { 1 } else { alpha }
    LeakyRelu(alpha) => x => if x < 0 { alpha * x } else { x }
    ClipByValue(lo, hi) =>
      x => if x > hi { hi } else if x < lo { lo } else { x }
  }
}

///|
fn unary(op : UnaryOp, x : Value) -> Value raise TfError {
  let a = host(x).view()
  let n = a.length()
  let dtype = match op {
    IsFinite | IsInf | IsNaN | LogicalNot => DType::Bool
    _ => x.dtype
  }
  let r = out(dtype, n)
  // The cheapest operations get their own loops: calling a closure for every
  // element would dominate their cost.
  match op {
    Neg =>
      for i in 0..<n {
        r[i] = -a[i]
      }
    Relu =>
      for i in 0..<n {
        let v = a[i]
        r[i] = if v <= 0 { 0 } else { v }
      }
    Square =>
      for i in 0..<n {
        let v = a[i]
        r[i] = v * v
      }
    Sqrt =>
      for i in 0..<n {
        r[i] = a[i].sqrt()
      }
    _ => {
      let f = op.function()
      for i in 0..<n {
        r[i] = f(a[i])
      }
    }
  }
  Value::host(x.shape, Buffer::seal(dtype, r))
}

///|
fn floor_mod(a : Double, b : Double) -> Double {
  let r = a % b
  if (a < 0 && b < 0) || (a >= 0 && b >= 0) {
    r
  } else {
    (r + b) % b
  }
}

///|
fn BinaryOp::function(self : BinaryOp) -> (Double, Double) -> Double {
  match self {
    Add => (a, b) => a + b
    Sub => (a, b) => a - b
    Mul => (a, b) => a * b
    RealDiv => (a, b) => a / b
    FloorDiv => (a, b) => (a / b).floor()
    Mod => floor_mod
    Pow => @math.pow
    Maximum => (a, b) => if a.is_nan() || a > b { a } else { b }
    Minimum => (a, b) => if a.is_nan() || a < b { a } else { b }
    SquaredDifference => (a, b) => (a - b) * (a - b)
    Atan2 => @math.atan2
    Prelu => (x, alpha) => if x < 0 { alpha * x } else { x }
    EluGrad => (dy, y) => if y >= 0 { dy } else { dy * (y + 1) }
    Equal => (a, b) => bit(a == b)
    NotEqual => (a, b) => bit(a != b)
    Less => (a, b) => bit(a < b)
    LessEqual => (a, b) => bit(a <= b)
    Greater => (a, b) => bit(a > b)
    GreaterEqual => (a, b) => bit(a >= b)
    LogicalAnd => (a, b) => bit(a != 0 && b != 0)
    LogicalOr => (a, b) => bit(a != 0 || b != 0)
    BitwiseAnd => (a, b) => (a.to_int() & b.to_int()).to_double()
  }
}

///|
/// Calls `run(out, a, a_step, b, b_step, len)` for every innermost row of the
/// broadcast shape.
fn broadcast_rows(
  shape : Array[Int32],
  a_shape : Array[Int32],
  b_shape : Array[Int32],
  run : (Int32, Int32, Int32, Int32, Int32, Int32) -> Unit,
) -> Unit {
  let n = size_of(shape)
  if n == 0 {
    return
  }
  // Without actual broadcasting everything is a single row.
  if a_shape == b_shape {
    run(0, 0, 1, 0, 1, n)
    return
  }
  if size_of(b_shape) == 1 && size_of(a_shape) == n {
    run(0, 0, 1, 0, 0, n)
    return
  }
  if size_of(a_shape) == 1 && size_of(b_shape) == n {
    run(0, 0, 0, 0, 1, n)
    return
  }
  let rank = shape.length()
  let sa = broadcast_strides(a_shape, shape)
  let sb = broadcast_strides(b_shape, shape)
  let inner = shape[rank - 1]
  let outer = shape[:rank - 1].to_owned()
  let ia = strided_index(outer, sa[:rank - 1].to_owned(), 0)
  let ib = strided_index(outer, sb[:rank - 1].to_owned(), 0)
  for i in 0..<ia.length() {
    run(i * inner, ia[i], sa[rank - 1], ib[i], sb[rank - 1], inner)
  }
}

///|
fn binary(op : BinaryOp, a : Value, b : Value) -> Value raise TfError {
  let shape = broadcast_shape(a.shape, b.shape)
  match (host(a), host(b)) {
    (Complex64(ar, ai), Complex64(br, bi)) =>
      return complex_binary(op, a.shape, b.shape, shape, ar, ai, br, bi)
    (Str(x), Str(y)) => return string_binary(op, a, b, shape, x, y)
    _ => ()
  }
  let x = host(a).view()
  let y = host(b).view()
  let dtype = match op {
    Equal
    | NotEqual
    | Less
    | LessEqual
    | Greater
    | GreaterEqual
    | LogicalAnd
    | LogicalOr => DType::Bool
    RealDiv => F32
    _ => a.dtype
  }
  let r = out(dtype, size_of(shape))
  // As for unary operations, basic arithmetic is not worth a call per element.
  match op {
    Add =>
      broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
        for k in 0..<n {
          r[o + k] = x[i + k * si] + y[j + k * sj]
        }
      })
    Sub =>
      broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
        for k in 0..<n {
          r[o + k] = x[i + k * si] - y[j + k * sj]
        }
      })
    Mul =>
      broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
        for k in 0..<n {
          r[o + k] = x[i + k * si] * y[j + k * sj]
        }
      })
    RealDiv =>
      broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
        for k in 0..<n {
          r[o + k] = x[i + k * si] / y[j + k * sj]
        }
      })
    _ => {
      let f = op.function()
      broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
        for k in 0..<n {
          r[o + k] = f(x[i + k * si], y[j + k * sj])
        }
      })
    }
  }
  Value::host(shape, Buffer::seal(dtype, r))
}

///|
fn string_binary(
  op : BinaryOp,
  a : Value,
  b : Value,
  shape : Array[Int32],
  x : FixedArray[String],
  y : FixedArray[String],
) -> Value raise TfError {
  let r = alloc_u8(size_of(shape))
  let expected = match op {
    Equal => true
    NotEqual => false
    _ => raise Unsupported("String tensors can only be compared for equality")
  }
  broadcast_rows(shape, a.shape, b.shape, (o, i, si, j, sj, n) => {
    for k in 0..<n {
      if (x[i + k * si] == y[j + k * sj]) == expected {
        r[o + k] = 1
      }
    }
  })
  Value::host(shape, Bool(r))
}

///|
fn complex_binary(
  op : BinaryOp,
  a_shape : Array[Int32],
  b_shape : Array[Int32],
  shape : Array[Int32],
  ar : FixedArray[Float],
  ai : FixedArray[Float],
  br : FixedArray[Float],
  bi : FixedArray[Float],
) -> Value raise TfError {
  let f : (Double, Double, Double, Double) -> (Double, Double) = match op {
    Add => (a, b, c, d) => (a + c, b + d)
    Sub => (a, b, c, d) => (a - c, b - d)
    Mul => (a, b, c, d) => (a * c - b * d, a * d + b * c)
    RealDiv =>
      (a, b, c, d) => {
        let m = c * c + d * d
        ((a * c + b * d) / m, (b * c - a * d) / m)
      }
    _ => raise Unsupported("this operation does not support complex64 tensors")
  }
  let n = size_of(shape)
  let re = alloc_f32(n)
  let im = alloc_f32(n)
  broadcast_rows(shape, a_shape, b_shape, (o, i, si, j, sj, n) => {
    for k in 0..<n {
      let p = i + k * si
      let q = j + k * sj
      let (x, y) = f(
        ar[p].to_double(),
        ai[p].to_double(),
        br[q].to_double(),
        bi[q].to_double(),
      )
      re[o + k] = Float::from_double(x)
      im[o + k] = Float::from_double(y)
    }
  })
  Value::host(shape, Complex64(re, im))
}

///|
fn cast(x : Buffer, dtype : DType) -> Buffer raise TfError {
  if x.dtype() == dtype {
    return x
  }
  match (x, dtype) {
    (Str(_), _) | (_, Str) =>
      raise InvalidArgument(
        "Can not cast \{x.dtype().name()} to \{dtype.name()}",
      )
    // Dropping the imaginary part is what TensorFlow does as well.
    (Complex64(re, _), _) => cast(F32(re), dtype)
    (_, Complex64) => {
      let re = seal_f32(x.view())
      Complex64(re, alloc_f32(re.length()))
    }
    _ => {
      let a = x.view()
      let r = out(dtype, a.length())
      match dtype {
        Bool =>
          for i in 0..<a.length() {
            r[i] = bit(a[i] != 0)
          }
        I32 =>
          for i in 0..<a.length() {
            r[i] = a[i].trunc()
          }
        _ =>
          for i in 0..<a.length() {
            r[i] = a[i]
          }
      }
      Buffer::seal(dtype, r)
    }
  }
}

///|
fn select(cond : Value, t : Value, e : Value) -> Value raise TfError {
  let c = host(cond).view()
  let a = host(t).view()
  let b = host(e).view()
  let r = out(t.dtype, a.length())
  for i in 0..<r.length() {
    r[i] = if c[i] != 0 { a[i] } else { b[i] }
  }
  Value::host(t.shape, Buffer::seal(t.dtype, r))
}
