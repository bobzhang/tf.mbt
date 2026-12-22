// Element-wise shaders are written for a type `T`, which is `f32` (or `i32`) when the
// arguments have to be looked up one by one, and a vector of four otherwise.

///|
/// Declares `T` and helpers that work on both scalars and vectors.
fn element_types(dtype : DType, vec4 : Bool) -> String {
  let t = wgsl_type(dtype)
  let (wrap, all) = if vec4 {
    ((t : String) => "vec4<\{t}>", "vec4<bool>")
  } else {
    ((t : String) => t, "bool")
  }
  (
    $|alias T = \{wrap(t)};
    $|alias F = \{wrap("f32")};
    $|alias I = \{wrap("i32")};
    $|alias U = \{wrap("u32")};
    $|alias B = \{all};
    $|fn nans(x: F) -> B { return (bitcast<U>(x) & U(0x7fffffffu)) > U(0x7f800000u); }
    $|fn infs(x: F) -> B { return (bitcast<U>(x) & U(0x7fffffffu)) == U(0x7f800000u); }
    $|
  )
}

///|
/// Accurate versions of functions that are unreliable for small or large arguments.
const FLOAT_FUNCTIONS : String =
  #|fn log1p_(x: F) -> F {
  #|  let small = x * (F(1) - x * (F(0.5) - x * (F(0.33333333) - x * (F(0.25)
  #|    - x * (F(0.2) - x * (F(0.16666667) - x * F(0.14285714)))))));
  #|  return select(log(F(1) + x), small, abs(x) < F(0.06));
  #|}
  #|fn expm1_(x: F) -> F {
  #|  let small = x * (F(1) + x * (F(0.5) + x * (F(0.16666667) + x * (F(0.041666667)
  #|    + x * (F(0.0083333333) + x * (F(0.0013888889) + x * F(0.00019841270)))))));
  #|  return select(exp(x) - F(1), small, abs(x) < F(0.3));
  #|}
  #|

///|
/// The body of `fn f(x: T) -> R` for float arguments that are not NaN.
fn float_unary(op : UnaryOp) -> String {
  match op {
    Abs => "return abs(x);"
    Acos => "return select(acos(x), F(nan()), abs(x) > F(1));"
    Acosh =>
      "let t = x - F(1); return select(log1p_(t + sqrt(t * (t + F(2)))), F(nan()), x < F(1));"
    Asin => "return select(asin(x), F(nan()), abs(x) > F(1));"
    Asinh =>
      (
        #|let a = abs(x);
        #|let y = log1p_(a + a * a / (F(1) + sqrt(F(1) + a * a)));
        #|return sign(x) * select(y, log(a) + F(0.69314718), a > F(1e4));
      )
    Atan => "return atan(x);"
    Atanh =>
      (
        #|let a = abs(x);
        #|let y = sign(x) * F(0.5) * log1p_(F(2) * a / (F(1) - a));
        #|let edge = select(F(nan()), sign(x) * F(infinity()), a == F(1));
        #|return select(edge, y, a < F(1));
      )
    Ceil => "return ceil(x);"
    Cos => "return cos(x);"
    Cosh => "let a = abs(x) - F(0.69314718); return exp(a) + F(0.25) * exp(-a);"
    Elu => "return select(expm1_(x), x, x >= F(0));"
    Erf =>
      (
        #|let a = abs(x);
        #|let t = F(1) / (F(1) + F(0.3275911) * a);
        #|let p = (((F(1.061405429) * t - F(1.453152027)) * t + F(1.421413741)) * t
        #|  - F(0.284496736)) * t + F(0.254829592);
        #|return select(F(1), F(-1), x < F(0)) * (F(1) - p * t * exp(-a * a));
      )
    Exp => "return exp(x);"
    Expm1 => "return expm1_(x);"
    Floor => "return floor(x);"
    Log =>
      (
        #|let y = select(log(x), F(-infinity()), x == F(0));
        #|return select(select(y, x, infs(x)), F(nan()), x < F(0));
      )
    Log1p =>
      (
        #|let y = select(log1p_(x), F(-infinity()), x == F(-1));
        #|return select(select(y, x, infs(x)), F(nan()), x < F(-1));
      )
    Neg => "return -x;"
    Reciprocal => "return F(1) / x;"
    Relu => "return max(x, F(0));"
    Relu6 => "return clamp(x, F(0), F(6));"
    Round => "return round(x);"
    Rsqrt =>
      (
        #|let y = select(inverseSqrt(x), F(infinity()), x == F(0));
        #|return select(y, F(nan()), x < F(0));
      )
    Selu =>
      "return select(F(1.7580993408473768) * expm1_(x), F(1.0507009873554805) * x, x >= F(0));"
    Sigmoid => "return F(1) / (F(1) + exp(-x));"
    Sign => "return sign(x);"
    Sin => "return sin(x);"
    Sinh =>
      (
        #|let a = abs(x);
        #|let e = expm1_(min(a, F(20)));
        #|let y = select(F(0.5) * (e + e / (e + F(1))), exp(a - F(0.69314718)), a > F(20));
        #|return sign(x) * y;
      )
    Softplus =>
      (
        #|let limit = F(13.942385);
        #|let y = select(log1p_(exp(min(x, limit))), exp(x), x < -limit);
        #|return select(y, x, x > limit);
      )
    Sqrt => "return select(sqrt(x), F(nan()), x < F(0));"
    Square => "return x * x;"
    Tan => "return tan(x);"
    // Some GPUs return NaN for large arguments.
    Tanh => "return tanh(clamp(x, F(-20), F(20)));"
    IsFinite => "return select(I(1), I(0), nans(x) | infs(x));"
    IsInf => "return select(I(0), I(1), infs(x));"
    IsNaN => "return select(I(0), I(1), nans(x));"
    LogicalNot => "return select(I(0), I(1), (x == F(0)) & !nans(x));"
    Step(_) => "return select(F(u.a), F(1), x > F(0));"
    LeakyRelu(_) => "return select(x, F(u.a) * x, x < F(0));"
    ClipByValue(_, _) => "return min(max(x, F(u.a)), F(u.b));"
  }
}

///|
/// The operation without its arguments.
fn op_name(repr : String) -> String {
  match repr.find("(") {
    Some(i) => repr[:i].to_owned()
    None => repr
  }
}

///|
fn WebGpuBackend::unary(
  self : WebGpuBackend,
  op : UnaryOp,
  x : Value,
) -> Value? raise TfError {
  let (out, body) = match (x.dtype, op) {
    (F32, IsFinite | IsInf | IsNaN | LogicalNot) =>
      (DType::Bool, float_unary(op))
    // NaN has no sign.
    (F32, Sign) => (F32, "return select(sign(x), F(0), nans(x));")
    (F32, _) => (F32, float_unary(op))
    (I32 | Bool, LogicalNot) => (Bool, "return select(I(0), I(1), x == I(0));")
    (I32, Abs) => (I32, "return abs(x);")
    (I32, Neg) => (I32, "return -x;")
    (I32, Relu) => (I32, "return max(x, I(0));")
    (I32, Sign) => (I32, "return sign(x);")
    (I32, Square) => (I32, "return x * x;")
    (I32, Ceil | Floor | Round) => (I32, "return x;")
    // The others are rounded in ways that are easier to match on the CPU.
    _ => return None
  }
  let params : Array[(String, Param)] = match op {
    Step(alpha) | LeakyRelu(alpha) => [("a", Num(alpha))]
    ClipByValue(lo, hi) => [("a", Num(lo)), ("b", Num(hi))]
    _ => []
  }
  let keeps_nan = x.dtype == F32 && out == F32 && !(op is Sign)
  let name = "unary.\{op_name(Repr(op).to_string())}"
  let j = job(name, [("x", x)], params, vec4=true)
  let code = () => {
    let result = if out == F32 { "F" } else { "I" }
    let functions = if x.dtype == F32 { FLOAT_FUNCTIONS } else { "" }
    let value = if keeps_nan { "select(f(v), v, nans(v))" } else { "f(v)" }
    (
      $|\{element_types(x.dtype, true)}\{functions}fn f(x: T) -> \{result} {
      $|\{body}
      $|}
      $|fn element(i: i32) { let v = x[i]; r[i] = \{value}; }
    )
  }
  Some(self.each(j, out, x.shape, code))
}

///|
fn WebGpuBackend::cast(
  self : WebGpuBackend,
  x : Value,
  dtype : DType,
) -> Value? raise TfError {
  let value = match (x.dtype, dtype) {
    (F32, I32) => "vec4<i32>(v)"
    (I32 | Bool, F32) => "vec4<f32>(v)"
    (F32, Bool) =>
      "select(vec4<i32>(0), vec4<i32>(1), (v != vec4<f32>(0)) | ((bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u)))"
    (I32, Bool) => "select(vec4<i32>(0), vec4<i32>(1), v != vec4<i32>(0))"
    (a, b) if wgsl_type(a) == wgsl_type(b) &&
      a is (F32 | I32 | Bool) &&
      b is (F32 | I32) => "v"
    _ => return None
  }
  let j = job(
    "cast.\{x.dtype.name()}.\{dtype.name()}",
    [("x", x)],
    [],
    vec4=true,
  )
  Some(
    self.each(j, dtype, x.shape, () => {
      "fn element(i: i32) { let v = x[i]; r[i] = \{value}; }"
    }),
  )
}

///|
fn WebGpuBackend::select(
  self : WebGpuBackend,
  condition : Value,
  a : Value,
  b : Value,
) -> Value raise TfError {
  let j = job("select", [("c", condition), ("a", a), ("b", b)], [], vec4=true)
  let zero = "vec4<\{wgsl_type(condition.dtype)}>(0)"
  self.each(j, a.dtype, a.shape, () => {
    "fn element(i: i32) { r[i] = select(b[i], a[i], c[i] != \{zero}); }"
  })
}

///|
/// The body of `fn f(a: T, b: T) -> R`, and whether the result is a boolean.
fn binary_body(op : BinaryOp, dtype : DType) -> (String, Bool)? {
  let is_float = dtype == F32
  // NaN is unordered, whatever the compiler assumes.
  let compare = (test_ : String) => {
    if is_float {
      "return select(I(0), I(1), (\{test_}) & !nans(a) & !nans(b));"
    } else {
      "return select(I(0), I(1), \{test_});"
    }
  }
  let truthy = (x : String) => {
    if is_float {
      "((\{x} != T(0)) | nans(\{x}))"
    } else {
      "(\{x} != T(0))"
    }
  }
  match op {
    Equal => return Some((compare("a == b"), true))
    NotEqual => {
      let body = if is_float {
        "return select(I(0), I(1), (a != b) | nans(a) | nans(b));"
      } else {
        "return select(I(0), I(1), a != b);"
      }
      return Some((body, true))
    }
    Less => return Some((compare("a < b"), true))
    LessEqual => return Some((compare("a <= b"), true))
    Greater => return Some((compare("a > b"), true))
    GreaterEqual => return Some((compare("a >= b"), true))
    LogicalAnd =>
      return Some(
        ("return select(I(0), I(1), \{truthy("a")} & \{truthy("b")});", true),
      )
    LogicalOr =>
      return Some(
        ("return select(I(0), I(1), \{truthy("a")} | \{truthy("b")});", true),
      )
    _ => ()
  }
  let body = match (op, dtype) {
    (Add, F32 | I32) => "return a + b;"
    (Sub, F32 | I32) => "return a - b;"
    (Mul, F32 | I32) => "return a * b;"
    (RealDiv, F32) => "return a / b;"
    (RealDiv, I32 | Bool) => "return F(a) / F(b);"
    (Maximum, F32) =>
      "return select(select(max(a, b), b, nans(b)), a, nans(a));"
    (Minimum, F32) =>
      "return select(select(min(a, b), b, nans(b)), a, nans(a));"
    (Maximum, I32) => "return max(a, b);"
    (Minimum, I32) => "return min(a, b);"
    (SquaredDifference, F32 | I32) => "return (a - b) * (a - b);"
    // Division may be off by a bit, which matters when rounding down.
    (FloorDiv, F32) =>
      (
        #|let q = floor(a / b);
        #|let rest = a - q * b;
        #|let same_sign = (rest < F(0)) == (b < F(0));
        #|let up = select(F(0), F(1), (abs(rest) >= abs(b)) & same_sign & (b != F(0)));
        #|let down = select(F(0), F(1), (rest != F(0)) & !same_sign & (b != F(0)));
        #|return select(q + up - down, q, nans(q) | infs(q) | infs(b));
      )
    (FloorDiv, I32) =>
      (
        #|let d = select(b, T(1), b == T(0));
        #|let q = a / d;
        #|let down = select(T(0), T(1), (q * d != a) & ((a < T(0)) != (d < T(0))));
        #|return select(q - down, T(0), b == T(0));
      )
    (Mod, F32) =>
      (
        #|let rest = a % b;
        #|let same_sign = ((a < F(0)) & (b < F(0))) | ((a >= F(0)) & (b >= F(0)));
        #|let y = select((rest + b) % b, rest, same_sign);
        #|return select(y, F(nan()), nans(a) | nans(b) | (b == F(0)));
      )
    (Mod, I32) =>
      (
        #|let d = select(b, T(1), b == T(0));
        #|let rest = a % d;
        #|let same_sign = ((a < T(0)) & (d < T(0))) | ((a >= T(0)) & (d >= T(0)));
        #|return select(select((rest + d) % d, rest, same_sign), T(0), b == T(0));
      )
    (Pow, F32) =>
      (
        #|let whole = floor(b) == b;
        #|let odd = whole & (abs(b) < F(16777216)) & ((I(b) & I(1)) == I(1));
        #|let y = pow(abs(a), b) * select(F(1), F(-1), (a < F(0)) & odd);
        #|let zero = select(F(0), F(infinity()), b < F(0));
        #|let defined = select(select(y, zero, a == F(0)), F(nan()), (a < F(0)) & !whole);
        #|return select(select(defined, F(nan()), nans(a) | nans(b)), F(1), b == F(0));
      )
    (Atan2, F32) =>
      (
        #|let y = select(atan2(a, b), F(0), (a == F(0)) & (b >= F(0)));
        #|return select(y, F(nan()), nans(a) | nans(b));
      )
    (Prelu, F32) => "return select(a, a * b, a < F(0));"
    (EluGrad, F32) => "return select(a * (b + F(1)), a, b >= F(0));"
    (BitwiseAnd, I32) => "return a & b;"
    _ => return None
  }
  Some((body, false))
}

///|
fn WebGpuBackend::binary(
  self : WebGpuBackend,
  op : BinaryOp,
  a : Value,
  b : Value,
) -> Value? raise TfError {
  guard binary_body(op, a.dtype) is Some((body, is_bool)) else { return None }
  let out = if is_bool {
    DType::Bool
  } else if op is RealDiv {
    F32
  } else {
    a.dtype
  }
  let shape = @kernel.broadcast_shape(a.shape, b.shape)
  let (sizes, strides) = merge_dims(shape, [
    @kernel.broadcast_strides(a.shape, shape),
    @kernel.broadcast_strides(b.shape, shape),
  ])
  let name = "binary.\{op_name(Repr(op).to_string())}.\{a.dtype.name()}"
  let header = (vec4 : Bool) => {
    let result = if out == F32 { "F" } else { "I" }
    (
      $|\{element_types(a.dtype, vec4)}fn f(a: T, b: T) -> \{result} {
      $|\{body}
      $|}
      $|
    )
  }
  let inputs = [("x", a), ("y", b)]
  // At most one of the arguments is a single number, all else is read in order.
  if sizes.length() <= 1 {
    let step = (k : Int32) => sizes.is_empty() || strides[k][0] == 1
    let read = (name : String, k : Int32) => {
      if step(k) {
        "\{name}[i]"
      } else {
        "T(\{name}[0].x)"
      }
    }
    let kind = "\{if step(0) { 1 } else { 0 }}\{if step(1) { 1 } else { 0 }}"
    let j = job("\{name}.\{kind}", inputs, [], vec4=true)
    return Some(
      self.each(j, out, shape, () => {
        "\{header(true)}fn element(i: i32) { r[i] = f(\{read("x", 0)}, \{read("y", 1)}); }"
      }),
    )
  }
  let rank = sizes.length()
  let j = job(
    "\{name}.rank\{rank}",
    inputs,
    [
      ..numbered("o", @kernel.strides_of(sizes)),
      ..numbered("s", strides[0]),
      ..numbered("t", strides[1]),
    ],
  )
  Some(
    self.each(j, out, shape, () => {
      (
        $|\{header(false)}fn element(i: i32) {
        $|\{coordinates(rank)}
        $|  r[i] = f(x[\{dot_strides("s", rank)}], y[\{dot_strides("t", rank)}]);
        $|}
      )
    }),
  )
}

///|
fn WebGpuBackend::batch_norm(
  self : WebGpuBackend,
  xs : Array[Value],
  epsilon : Double,
) -> Value? raise TfError {
  let x = xs[0]
  let j = job(
    "batch_norm",
    [("x", x), ("m", xs[1]), ("v", xs[2]), ("o", xs[3]), ("s", xs[4])],
    [
      ("nm", Int(size_of(xs[1].shape))),
      ("nv", Int(size_of(xs[2].shape))),
      ("no", Int(size_of(xs[3].shape))),
      ("ns", Int(size_of(xs[4].shape))),
      ("epsilon", Num(epsilon)),
    ],
  )
  guard xs.iter().all(v => v.dtype == F32) else { return None }
  Some(
    self.each(j, F32, x.shape, () => {
      (
        #|fn element(i: i32) {
        #|  r[i] = o[i % u.no]
        #|    + (x[i] - m[i % u.nm]) * s[i % u.ns] * inverseSqrt(v[i % u.nv] + u.epsilon);
        #|}
      )
    }),
  )
}
