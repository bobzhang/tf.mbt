// Element-wise operations.

///|
fn unary(op : @kernel.UnaryOp, x : Tensor) -> Tensor raise TfError {
  run1(Unary(op), [x])
}

///|
/// Applies a function that is only meaningful on real numbers; integers and
/// booleans are converted first.
fn real_unary(op : @kernel.UnaryOp, x : Tensor) -> Tensor raise TfError {
  tidy(() => unary(op, x.to_float()))
}

///|
/// Applies a function that maps integers to integers.
fn numeric_unary(op : @kernel.UnaryOp, x : Tensor) -> Tensor raise TfError {
  tidy(() => unary(op, if x.dtype == Bool { x.cast(I32) } else { x }))
}

///|
fn Tensor::to_float(self : Tensor) -> Tensor raise TfError {
  match self.dtype {
    I32 | Bool => self.cast(F32)
    _ => self
  }
}

///|
/// Converts the elements to another type. Floats are truncated towards zero when
/// converting to integers.
pub fn Tensor::cast(self : Tensor, dtype : DType) -> Tensor raise TfError {
  tidy(() => {
    if self.dtype == dtype {
      return self.clone()
    }
    run1(Cast(dtype), [self])
  })
}

///|
/// A new tensor with the same value.
pub fn Tensor::clone(self : Tensor) -> Tensor raise TfError {
  run1(Identity, [self])
}

///|
/// The absolute value; the magnitude for complex tensors.
pub fn Tensor::abs(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    if self.dtype == Complex64 {
      run1(ComplexAbs, [self])
    } else {
      numeric_unary(Abs, self)
    }
  })
}

///|
pub fn Tensor::acos(self : Tensor) -> Tensor raise TfError {
  real_unary(Acos, self)
}

///|
pub fn Tensor::acosh(self : Tensor) -> Tensor raise TfError {
  real_unary(Acosh, self)
}

///|
pub fn Tensor::asin(self : Tensor) -> Tensor raise TfError {
  real_unary(Asin, self)
}

///|
pub fn Tensor::asinh(self : Tensor) -> Tensor raise TfError {
  real_unary(Asinh, self)
}

///|
pub fn Tensor::atan(self : Tensor) -> Tensor raise TfError {
  real_unary(Atan, self)
}

///|
pub fn Tensor::atanh(self : Tensor) -> Tensor raise TfError {
  real_unary(Atanh, self)
}

///|
pub fn Tensor::ceil(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Ceil, self)
}

///|
pub fn Tensor::cos(self : Tensor) -> Tensor raise TfError {
  real_unary(Cos, self)
}

///|
pub fn Tensor::cosh(self : Tensor) -> Tensor raise TfError {
  real_unary(Cosh, self)
}

///|
/// Exponential linear unit: `x` if positive, else `e^x - 1`.
pub fn Tensor::elu(self : Tensor) -> Tensor raise TfError {
  real_unary(Elu, self)
}

///|
/// Gauss error function.
pub fn Tensor::erf(self : Tensor) -> Tensor raise TfError {
  real_unary(Erf, self)
}

///|
pub fn Tensor::exp(self : Tensor) -> Tensor raise TfError {
  real_unary(Exp, self)
}

///|
/// `e^x - 1`, precise for small `x`.
pub fn Tensor::expm1(self : Tensor) -> Tensor raise TfError {
  real_unary(Expm1, self)
}

///|
pub fn Tensor::floor(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Floor, self)
}

///|
/// Natural logarithm.
pub fn Tensor::log(self : Tensor) -> Tensor raise TfError {
  real_unary(Log, self)
}

///|
/// `ln(1 + x)`, precise for small `x`.
pub fn Tensor::log1p(self : Tensor) -> Tensor raise TfError {
  real_unary(Log1p, self)
}

///|
pub fn Tensor::neg(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Neg, self)
}

///|
pub fn Tensor::reciprocal(self : Tensor) -> Tensor raise TfError {
  real_unary(Reciprocal, self)
}

///|
pub fn Tensor::relu(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Relu, self)
}

///|
/// `min(max(x, 0), 6)`
pub fn Tensor::relu6(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Relu6, self)
}

///|
/// Rounds to the nearest integer, and halves to the nearest even one.
pub fn Tensor::round(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Round, self)
}

///|
pub fn Tensor::rsqrt(self : Tensor) -> Tensor raise TfError {
  real_unary(Rsqrt, self)
}

///|
/// Scaled exponential linear unit.
pub fn Tensor::selu(self : Tensor) -> Tensor raise TfError {
  real_unary(Selu, self)
}

///|
pub fn Tensor::sigmoid(self : Tensor) -> Tensor raise TfError {
  real_unary(Sigmoid, self)
}

///|
pub fn Tensor::log_sigmoid(self : Tensor) -> Tensor raise TfError {
  tidy(() => self.neg().softplus().neg())
}

///|
pub fn Tensor::sign(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Sign, self)
}

///|
pub fn Tensor::sin(self : Tensor) -> Tensor raise TfError {
  real_unary(Sin, self)
}

///|
pub fn Tensor::sinh(self : Tensor) -> Tensor raise TfError {
  real_unary(Sinh, self)
}

///|
/// `ln(1 + e^x)`
pub fn Tensor::softplus(self : Tensor) -> Tensor raise TfError {
  real_unary(Softplus, self)
}

///|
pub fn Tensor::sqrt(self : Tensor) -> Tensor raise TfError {
  real_unary(Sqrt, self)
}

///|
pub fn Tensor::square(self : Tensor) -> Tensor raise TfError {
  numeric_unary(Square, self)
}

///|
/// 1 for positive elements, `alpha` for the others.
pub fn Tensor::step(self : Tensor, alpha~ : Double = 0) -> Tensor raise TfError {
  numeric_unary(Step(alpha), self)
}

///|
pub fn Tensor::tan(self : Tensor) -> Tensor raise TfError {
  real_unary(Tan, self)
}

///|
pub fn Tensor::tanh(self : Tensor) -> Tensor raise TfError {
  real_unary(Tanh, self)
}

///|
pub fn Tensor::is_finite(self : Tensor) -> Tensor raise TfError {
  tidy(() => unary(IsFinite, self))
}

///|
pub fn Tensor::is_inf(self : Tensor) -> Tensor raise TfError {
  tidy(() => unary(IsInf, self))
}

///|
pub fn Tensor::is_nan(self : Tensor) -> Tensor raise TfError {
  tidy(() => unary(IsNaN, self))
}

///|
pub fn Tensor::logical_not(self : Tensor) -> Tensor raise TfError {
  tidy(() => unary(LogicalNot, self.cast(Bool)))
}

///|
/// `x` if positive, else `alpha * x`.
pub fn Tensor::leaky_relu(
  self : Tensor,
  alpha~ : Double = 0.2,
) -> Tensor raise TfError {
  real_unary(LeakyRelu(alpha), self)
}

///|
/// Limits all elements to the range from `min` to `max`.
pub fn Tensor::clip_by_value(
  self : Tensor,
  min : Double,
  max : Double,
) -> Tensor raise TfError {
  tidy(() => {
    guard min <= max else {
      raise TfError::InvalidArgument(
        "Error in clip: min (\{min}) must be less than or equal to max (\{max}).",
      )
    }
    numeric_unary(ClipByValue(min, max), self)
  })
}

///|
/// Runs a broadcasting operation after converting both operands to a common type.
fn arithmetic(
  op : @kernel.BinaryOp,
  a : Tensor,
  b : Tensor,
) -> Tensor raise TfError {
  let dtype = match @kernel.upcast_type(a.dtype, b.dtype) {
    // Unlike tfjs, never compute numbers in one-byte booleans.
    Bool => DType::I32
    t => t
  }
  run1(Binary(op), [a.cast(dtype), b.cast(dtype)])
}

///|
fn compare(
  op : @kernel.BinaryOp,
  a : Tensor,
  b : Tensor,
) -> Tensor raise TfError {
  let dtype = @kernel.upcast_type(a.dtype, b.dtype)
  run1(Binary(op), [a.cast(dtype), b.cast(dtype)])
}

///|
pub fn[B : Operand] Tensor::add(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Add, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::sub(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Sub, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::mul(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Mul, self, b.to_tensor()))
}

///|
/// Divides; two integer tensors are divided with `floor_div`.
pub fn[B : Operand] Tensor::div(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => {
    let b = b.to_tensor()
    match (self.dtype, b.dtype) {
      (I32 | Bool, I32 | Bool) => arithmetic(FloorDiv, self, b)
      _ => arithmetic(RealDiv, self, b)
    }
  })
}

///|
/// Divides, giving 0 wherever `b` is 0.
pub fn[B : Operand] Tensor::div_no_nan(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => {
    let b = b.to_tensor()
    let q = self.div(b)
    b.equal(0).broadcast_to(q.shape).where_(zeros(q.shape, dtype=q.dtype), q)
  })
}

///|
/// Divides and rounds towards negative infinity.
pub fn[B : Operand] Tensor::floor_div(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => arithmetic(FloorDiv, self, b.to_tensor()).cast(I32))
}

///|
/// The remainder, with the sign of the divisor.
pub fn[B : Operand] Tensor::mod(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Mod, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::pow(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Pow, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::maximum(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => arithmetic(Maximum, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::minimum(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => arithmetic(Minimum, self, b.to_tensor()))
}

///|
/// `(a - b)^2`
pub fn[B : Operand] Tensor::squared_difference(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => arithmetic(SquaredDifference, self, b.to_tensor()))
}

///|
/// The angle of the point `(b, self)`.
pub fn[B : Operand] Tensor::atan2(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => arithmetic(Atan2, self.to_float(), b.to_tensor()))
}

///|
/// Leaky ReLU with a slope per element, broadcast to the shape of the input.
pub fn Tensor::prelu(self : Tensor, alpha : Tensor) -> Tensor raise TfError {
  tidy(() => arithmetic(Prelu, self.to_float(), alpha))
}

///|
pub fn[B : Operand] Tensor::equal(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => compare(Equal, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::not_equal(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => compare(NotEqual, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::less(self : Tensor, b : B) -> Tensor raise TfError {
  tidy(() => compare(Less, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::less_equal(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => compare(LessEqual, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::greater(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => compare(Greater, self, b.to_tensor()))
}

///|
pub fn[B : Operand] Tensor::greater_equal(
  self : Tensor,
  b : B,
) -> Tensor raise TfError {
  tidy(() => compare(GreaterEqual, self, b.to_tensor()))
}

///|
pub fn Tensor::logical_and(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => run1(Binary(LogicalAnd), [self.cast(Bool), b.cast(Bool)]))
}

///|
pub fn Tensor::logical_or(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => run1(Binary(LogicalOr), [self.cast(Bool), b.cast(Bool)]))
}

///|
pub fn Tensor::logical_xor(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => self.cast(Bool).not_equal(b.cast(Bool)))
}

///|
/// Bit-wise "and" of two `I32` tensors.
pub fn Tensor::bitwise_and(self : Tensor, b : Tensor) -> Tensor raise TfError {
  tidy(() => {
    guard self.dtype == I32 && b.dtype == I32 else {
      raise TfError::InvalidArgument("bitwise_and expects int32 tensors")
    }
    run1(Binary(BitwiseAnd), [self, b])
  })
}

///|
/// Sums tensors of the same shape.
pub fn add_n(xs : Array[Tensor]) -> Tensor raise TfError {
  tidy(() => {
    guard xs is [first, ..] else {
      raise TfError::InvalidArgument("Must pass at least one tensor to add_n()")
    }
    let mut sum = first.clone()
    for x in xs[1:] {
      guard x.shape == first.shape && x.dtype == first.dtype else {
        raise TfError::ShapeMismatch(
          "All tensors passed to add_n() must have the same shape and dtype",
        )
      }
      sum = sum.add(x)
    }
    sum
  })
}

///|
/// For every element of a condition: the element of `t` where it holds, else the one
/// of `e`. All three are broadcast together.
pub fn[T : Operand, E : Operand] Tensor::where_(
  self : Tensor,
  t : T,
  e : E,
) -> Tensor raise TfError {
  tidy(() => {
    let (t, e) = (t.to_tensor(), e.to_tensor())
    let dtype = @kernel.upcast_type(t.dtype, e.dtype)
    let shape = broadcast_shape(broadcast_shape(self.shape, t.shape), e.shape)
    run1(Select, [
      self.cast(Bool).broadcast_to(shape),
      t.cast(dtype).broadcast_to(shape),
      e.cast(dtype).broadcast_to(shape),
    ])
  })
}

///|
fn or_abort(f : () -> Tensor raise TfError) -> Tensor {
  f() catch {
    e => abort(e.message())
  }
}

///|
/// Operators abort when the operands do not fit, as they can not raise errors. Use
/// the methods `add`, `sub`, ... to handle them.
pub impl Add for Tensor with fn add(a, b) {
  or_abort(() => arithmetic(Add, a, b))
}

///|
pub impl Sub for Tensor with fn sub(a, b) {
  or_abort(() => arithmetic(Sub, a, b))
}

///|
pub impl Mul for Tensor with fn mul(a, b) {
  or_abort(() => arithmetic(Mul, a, b))
}

///|
pub impl Div for Tensor with fn div(a, b) {
  or_abort(() => Tensor::div(a, b))
}

///|
pub impl Neg for Tensor with fn neg(a) {
  or_abort(() => numeric_unary(Neg, a))
}
