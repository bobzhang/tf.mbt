// Element-wise operations are functions in the language of shaders. They are written for
// types `F` and `I`, which are `f32` and `i32` or vectors of four of them, see `aliases`.
// Fusion puts them together.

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
/// The body of a function of `x` for floats that are not NaN. `a` and `b` are the options
/// of the operation.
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
    Step(_) => "return select(a, F(1), x > F(0));"
    LeakyRelu(_) => "return select(x, a * x, x < F(0));"
    ClipByValue(_, _) => "return min(max(x, a), b);"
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
fn UnaryOp::shader_name(self : UnaryOp) -> String {
  match self {
    // The most frequent ones, for which speed matters
    Neg => "Neg"
    Relu => "Relu"
    Square => "Square"
    Sqrt => "Sqrt"
    Exp => "Exp"
    Step(_) => "Step"
    ClipByValue(_, _) => "ClipByValue"
    LeakyRelu(_) => "LeakyRelu"
    _ => op_name(Repr(self).to_string())
  }
}

///|
fn BinaryOp::shader_name(self : BinaryOp) -> String {
  match self {
    Add => "Add"
    Sub => "Sub"
    Mul => "Mul"
    RealDiv => "RealDiv"
    _ => op_name(Repr(self).to_string())
  }
}

///|
/// Whether the number is an integer that shaders get without rounding.
fn is_exact(x : Double) -> Bool {
  x.floor() == x && x.abs() <= 16777216
}

///|
fn WebGpuBackend::unary(
  self : WebGpuBackend,
  op : UnaryOp,
  x : Value,
) -> Value? raise TfError {
  let is_float = x.dtype == F32
  let out = match (x.dtype, op) {
    (F32, IsFinite | IsInf | IsNaN | LogicalNot) => DType::Bool
    (F32, _) => F32
    (I32 | Bool, LogicalNot) => Bool
    (I32, Abs | Neg | Relu | Relu6 | Sign | Square | Ceil | Floor | Round) =>
      I32
    (I32, Step(alpha)) if is_exact(alpha) => I32
    (I32, ClipByValue(lo, hi)) if is_exact(lo) && is_exact(hi) => I32
    // The others are rounded in ways that are easier to match on the CPU.
    _ => return None
  }
  let body = () => {
    match op {
      // NaN has no sign.
      Sign if is_float => "return select(sign(x), F(0), nans(x));"
      LogicalNot if !is_float => "return select(I(0), I(1), x == I(0));"
      Ceil | Floor | Round if !is_float => "return x;"
      Relu if !is_float => "return max(x, I(0));"
      Relu6 if !is_float => "return clamp(x, I(0), I(6));"
      Step(_) if !is_float => "return select(I(a), I(1), x > I(0));"
      ClipByValue(_, _) if !is_float => "return clamp(x, I(a), I(b));"
      _ => float_unary(op)
    }
  }
  let numbers = match op {
    Step(alpha) | LeakyRelu(alpha) => [alpha]
    ClipByValue(lo, hi) => [lo, hi]
    _ => []
  }
  let name = op.shader_name() + (if is_float { "_f" } else { "_i" })
  let keeps_nan = is_float && out == F32 && !(op is Sign)
  Some(self.call({ name, numbers, keeps_nan, body, }, out, x.shape, [x]))
}

///|
fn simple(name : String, body : () -> String) -> Function {
  { name, numbers: [], keeps_nan: false, body, }
}

///|
/// The plan to apply a function to every element.
fn WebGpuBackend::call(
  self : WebGpuBackend,
  f : Function,
  out : DType,
  shape : Array[Int32],
  xs : Array[Value],
) -> Value raise TfError {
  let operands = xs.map(x => self.operand(x, shape))
  self.plan(out, shape, Call(f), operands)
}

///|
fn WebGpuBackend::cast(
  self : WebGpuBackend,
  x : Value,
  dtype : DType,
) -> Value? raise TfError {
  let body = match (x.dtype, dtype) {
    (F32, I32) => "return I(x);"
    (I32 | Bool, F32) => "return F(x);"
    (F32, Bool) => "return select(I(0), I(1), (x != F(0)) | nans(x));"
    (I32, Bool) => "return select(I(0), I(1), x != I(0));"
    (F32, F32) | (I32 | Bool, I32) => "return x;"
    _ => return None
  }
  let name = "Cast_\{x.dtype.name()}_\{dtype.name()}"
  Some(self.call(simple(name, () => body), dtype, x.shape, [x]))
}

///|
fn WebGpuBackend::select(
  self : WebGpuBackend,
  condition : Value,
  a : Value,
  b : Value,
) -> Value raise TfError {
  let letter = (x : Value) => if x.dtype == F32 { "F" } else { "I" }
  let zero = letter(condition)
  let name = "Select_\{zero}\{letter(a)}"
  let f = simple(name, () => "return select(c, b, a != \{zero}(0));")
  self.call(f, a.dtype, a.shape, [condition, a, b])
}

///|
/// The body of a function of `a` and `b`, both of type `T`, and whether the result is a boolean.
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
  let letter = if a.dtype == F32 { "F" } else { "I" }
  let name = "\{op.shader_name()}_\{letter}"
  Some(
    self.call(
      simple(name, () => body.replace_all(old="T(", new=letter + "(")),
      out,
      shape,
      [a, b],
    ),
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
