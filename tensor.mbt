///|
/// Nested arrays (or scalars) that a tensor can be created from.
pub(open) trait TensorLike {
  /// The shape, judged by the first element of every level.
  fn like_shape(Self) -> Array[Int32]
  /// Appends all elements in row-major order.
  fn like_flatten(Self, Array[Double]) -> Unit
  fn like_dtype() -> DType
}

///|
pub impl TensorLike for Double with fn like_shape(_) {
  []
}

///|
pub impl TensorLike for Double with fn like_flatten(self, acc) {
  acc.push(self)
}

///|
pub impl TensorLike for Double with fn like_dtype() {
  F32
}

///|
pub impl TensorLike for Float with fn like_shape(_) {
  []
}

///|
pub impl TensorLike for Float with fn like_flatten(self, acc) {
  acc.push(self.to_double())
}

///|
pub impl TensorLike for Float with fn like_dtype() {
  F32
}

///|
pub impl TensorLike for Int32 with fn like_shape(_) {
  []
}

///|
pub impl TensorLike for Int32 with fn like_flatten(self, acc) {
  acc.push(self.to_double())
}

///|
pub impl TensorLike for Int32 with fn like_dtype() {
  I32
}

///|
pub impl TensorLike for Bool with fn like_shape(_) {
  []
}

///|
pub impl TensorLike for Bool with fn like_flatten(self, acc) {
  acc.push(if self { 1 } else { 0 })
}

///|
pub impl TensorLike for Bool with fn like_dtype() {
  Bool
}

///|
pub impl[T : TensorLike] TensorLike for Array[T] with fn like_shape(self) {
  match self {
    [] => [0]
    [x, ..] => [self.length()] + x.like_shape()
  }
}

///|
pub impl[T : TensorLike] TensorLike for Array[T] with fn like_flatten(self, acc) {
  for x in self {
    x.like_flatten(acc)
  }
}

///|
pub impl[T : TensorLike] TensorLike for Array[T] with fn like_dtype() {
  T::like_dtype()
}

///|
/// Creates a tensor from a scalar or from (nested) arrays.
///
/// The element type follows the MoonBit type: `Double` and `Float` give `F32`, `Int`
/// gives `I32` and `Bool` gives `Bool`. Pass `dtype` to convert, and `shape` to
/// arrange the elements differently.
///
/// ```mbt check
/// test {
///   let x = @tf.tensor([[1.0, 2.0], [3.0, 4.0]])
///   assert_eq(x.shape, [2, 2])
///   let y = @tf.tensor([1.0, 2.0, 3.0, 4.0], shape=[2, -1])
///   assert_eq(y.shape, [2, 2])
/// }
/// ```
pub fn[T : TensorLike] tensor(
  values : T,
  shape? : Array[Int32],
  dtype~ : DType = T::like_dtype(),
) -> Tensor raise TfError {
  let flat = []
  values.like_flatten(flat)
  let shape = @kernel.infer_shape(
    flat.length(),
    match shape {
      Some(s) => s
      None => values.like_shape()
    },
  )
  make(flat, shape, dtype)
}

///|
/// Creates a tensor of `F32`, `I32` or `Bool` elements from doubles.
fn make(
  values : Array[Double],
  shape : Array[Int32],
  dtype : DType,
) -> Tensor raise TfError {
  let n = values.length()
  let buffer : Buffer = match dtype {
    F32 | Complex64 => {
      let a = @kernel.alloc_f32(n)
      for i, v in values {
        a[i] = Float::from_double(v)
      }
      if dtype == F32 {
        F32(a)
      } else {
        Complex64(a, @kernel.alloc_f32(n))
      }
    }
    I32 => {
      let a = @kernel.alloc_i32(n)
      for i, v in values {
        a[i] = v.to_int()
      }
      I32(a)
    }
    Bool => {
      let a = @kernel.alloc_u8(n)
      for i, v in values {
        a[i] = if v != 0 { 1 } else { 0 }
      }
      Bool(a)
    }
    Str => raise InvalidArgument("Use string_tensor to create string tensors")
  }
  from_buffer(shape, buffer)
}

///|
/// Creates a tensor of strings.
pub fn string_tensor(
  values : Array[String],
  shape~ : Array[Int32] = [values.length()],
) -> Tensor raise TfError {
  let shape = @kernel.infer_shape(values.length(), shape)
  from_buffer(shape, Str(FixedArray::makei(values.length(), i => values[i])))
}

///|
/// Wraps existing storage without copying it. On the JS backend this accepts typed
/// arrays: a `Float32Array` for `F32`, an `Int32Array` for `I32` and a `Uint8Array`
/// for `Bool`. The storage must not be modified afterwards.
pub fn Tensor::from_buffer(
  buffer : Buffer,
  shape : Array[Int32],
) -> Tensor raise TfError {
  from_buffer(@kernel.infer_shape(buffer.length(), shape), buffer)
}

///|
/// Creates a scalar.
pub fn scalar(value : Double, dtype~ : DType = F32) -> Tensor {
  let buffer : Buffer = match dtype {
    I32 => {
      let a = @kernel.alloc_i32(1)
      a[0] = value.to_int()
      I32(a)
    }
    Bool => {
      let a = @kernel.alloc_u8(1)
      a[0] = if value != 0 { 1 } else { 0 }
      Bool(a)
    }
    _ => {
      let a = @kernel.alloc_f32(1)
      a[0] = Float::from_double(value)
      F32(a)
    }
  }
  from_buffer([], buffer)
}

///|
/// Operands of binary operations: tensors, variables, and plain numbers. Numbers
/// become scalars, `F32` for `Double` and `I32` for `Int`.
pub(open) trait Operand {
  fn to_tensor(Self) -> Tensor
}

///|
pub impl Operand for Tensor with fn to_tensor(self) {
  self
}

///|
pub impl Operand for Double with fn to_tensor(self) {
  scalar(self)
}

///|
pub impl Operand for Int32 with fn to_tensor(self) {
  scalar(self.to_double(), dtype=I32)
}

///|
pub impl Operand for Bool with fn to_tensor(self) {
  scalar(if self { 1 } else { 0 }, dtype=Bool)
}

///|
pub fn Tensor::rank(self : Tensor) -> Int32 {
  self.shape.length()
}

///|
/// Number of elements.
pub fn Tensor::size(self : Tensor) -> Int32 {
  size_of(self.shape)
}

///|
/// The underlying storage, which must not be modified.
pub fn Tensor::buffer(self : Tensor) -> Buffer raise TfError {
  self.check_alive()
  find_backend(self.store.backend).download(self.store.data)
}

///|
/// The elements in row-major order.
pub fn Tensor::data(self : Tensor) -> Array[Double] raise TfError {
  Array::from_fixed_array(self.buffer().view())
}

///|
/// Like `buffer`, but does not block the thread while a GPU is still computing. Prefer
/// it to `buffer`, `data` and the like on such backends.
pub async fn Tensor::read(self : Tensor) -> Buffer {
  self.check_alive()
  find_backend(self.store.backend).read(self.store.data)
}

///|
/// `data`, without blocking the thread. See `read`.
pub async fn Tensor::read_data(self : Tensor) -> Array[Double] {
  Array::from_fixed_array(self.read().view())
}

///|
/// The elements in row-major order, truncated to integers.
pub fn Tensor::ints(self : Tensor) -> Array[Int32] raise TfError {
  Array::from_fixed_array(self.buffer().ints())
}

///|
pub fn Tensor::bools(self : Tensor) -> Array[Bool] raise TfError {
  self.data().map(v => v != 0)
}

///|
pub fn Tensor::strings(self : Tensor) -> Array[String] raise TfError {
  match self.buffer() {
    Str(a) => Array::from_fixed_array(a)
    _ =>
      raise InvalidArgument(
        "Expected a string tensor but got \{self.dtype.name()}",
      )
  }
}

///|
/// The value of a tensor with exactly one element.
pub fn Tensor::item(self : Tensor) -> Double raise TfError {
  guard self.size() == 1 else {
    raise ShapeMismatch(
      "item() needs a single element, but the shape is \{show_shape(self.shape)}",
    )
  }
  self.data()[0]
}

///|
/// Formats a number like tfjs does: at most 7 significant decimals.
fn show_number(v : Double, dtype : DType) -> String {
  match dtype {
    Bool => if v != 0 { "true" } else { "false" }
    I32 => v.to_int().to_string()
    _ =>
      if v.is_nan() || v.is_inf() || v.abs() >= 1.0e15 {
        v.to_string()
      } else {
        let scale = if v.abs() >= 1000000 {
          1.0
        } else if v.abs() >= 1 {
          10000000.0
        } else {
          1000000000.0
        }
        ((v * scale).round() / scale).to_string()
      }
  }
}

///|
fn Tensor::show_cells(self : Tensor) -> Array[String] raise TfError {
  match self.buffer() {
    Str(a) => Array::from_fixed_array(a).map(s => "\"\{s}\"")
    Complex64(a, b) =>
      Array::makei(a.length(), i => {
        "\{show_number(a[i].to_double(), F32)} + \{show_number(b[i].to_double(), F32)}j"
      })
    b => Array::from_fixed_array(b.view()).map(x => show_number(x, self.dtype))
  }
}

///|
pub impl Show for Tensor with fn output(self, logger) {
  if self.disposed {
    logger.write_string("Tensor(disposed)")
    return
  }
  let cells = self.show_cells() catch { _ => [] }
  // Long dimensions show their first and last three entries.
  fn go(
    dim : Int32,
    offset : Int32,
    stride : Int32,
    indent : String,
  ) -> String {
    if dim == self.shape.length() {
      return cells[offset]
    }
    let n = self.shape[dim]
    let stride = if n == 0 { 0 } else { stride / n }
    let parts = []
    for i in 0..<n {
      if n > 20 && i >= 3 && i < n - 3 {
        if i == 3 {
          parts.push("...")
        }
        continue
      }
      parts.push(go(dim + 1, offset + i * stride, stride, indent + " "))
    }
    let sep = if dim == self.shape.length() - 1 {
      ", "
    } else {
      ",\n" + indent + " "
    }
    "[" + parts.join(sep) + "]"
  }

  logger.write_string(
    "Tensor(\{self.dtype.name()}, \{show_shape(self.shape)}\n    " +
    go(0, 0, self.size(), "    ") +
    ")",
  )
}

///|
/// A mutable tensor, usually holding trainable parameters.
pub struct Variable {
  name : String
  mut trainable : Bool
  priv mut current : Tensor
}

///|
/// Creates a variable. Its value is a copy, so `initial` can be disposed.
pub fn variable(
  initial : Tensor,
  trainable~ : Bool = true,
  name? : String,
) -> Variable raise TfError {
  let name = match name {
    Some(n) => n
    None => {
      engine.next_variable += 1
      "variable_\{engine.next_variable}"
    }
  }
  guard !engine.variables.contains(name) else {
    raise InvalidArgument("Variable with name \{name} was already registered")
  }
  initial.check_alive()
  let v = { name, trainable, current: untracked_copy(initial), }
  v.settle()
  engine.variables[name] = v
  v
}

///|
/// A new tensor sharing the data of `x` that belongs to no scope.
fn untracked_copy(x : Tensor) -> Tensor {
  let t = handle(engine.next_id, x.dtype, x.shape, x.store)
  engine.next_id += 1
  t.kept = true
  t
}

///|
/// The current value. It is only valid until the next `assign`.
pub fn Variable::value(self : Variable) -> Tensor {
  self.current
}

///|
pub fn Variable::shape(self : Variable) -> Array[Int32] {
  self.current.shape
}

///|
pub fn Variable::dtype(self : Variable) -> DType {
  self.current.dtype
}

///|
/// Replaces the value. Shape and element type must stay the same.
pub fn Variable::assign(self : Variable, value : Tensor) -> Unit raise TfError {
  value.check_alive()
  guard value.dtype == self.current.dtype else {
    raise InvalidArgument(
      "dtype of the new value (\{value.dtype.name()}) and previous value (\{self.current.dtype.name()}) must match",
    )
  }
  guard value.shape == self.current.shape else {
    raise ShapeMismatch(
      "shape of the new value (\{show_shape(value.shape)}) and previous value (\{show_shape(self.current.shape)}) must match",
    )
  }
  let next = untracked_copy(value)
  self.current.dispose()
  self.current = next
  self.settle()
}

///|
/// Tells the backend that the value will be there for a while.
fn Variable::settle(self : Variable) -> Unit {
  let { store, .. } = self.current
  if engine.backends.get(store.backend) is Some((backend, _)) {
    backend.settle(store.data)
  }
}

///|
/// Replaces the part of the value that starts at the position `begin` and has the shape of
/// `part`. Like `assign`, this ends the validity of the former `value()`. Backends that can
/// do so change their memory instead of making a new tensor, so that a small part of a large
/// variable is cheap to change.
pub fn Variable::write(
  self : Variable,
  begin : Array[Int32],
  part : Tensor,
) -> Unit raise TfError {
  let shape = self.current.shape
  guard part.dtype == self.current.dtype else {
    raise InvalidArgument(
      "dtype of the part (\{part.dtype.name()}) and the variable (\{self.current.dtype.name()}) must match",
    )
  }
  guard begin.length() == shape.length() &&
    part.rank() == shape.length() &&
    begin
    .mapi((d, b) => {
      b >= 0 && part.shape[d] <= shape[d] && b <= shape[d] - part.shape[d]
    })
    .all(ok => ok) else {
    raise ShapeMismatch(
      "a part of shape \{show_shape(part.shape)} at \{show_shape(begin)} is not inside of \{show_shape(shape)}",
    )
  }
  if part.size() == 0 {
    return
  }
  let old = self.current.value()
  let part_value = part.value()
  if self.current.store.refs == 1 &&
    find_backend(engine.backend).overwrite(old, begin~, part_value) {
    // The old handle ends here as well, whatever the backend does.
    let next = untracked_copy(self.current)
    self.current.dispose()
    self.current = next
    return
  }
  let next = tidy(() => {
    no_grad(() => {
      let paddings = begin.mapi((d, b) => (b, shape[d] - b - part.shape[d]))
      let inside = ones(part.shape, dtype=Bool).pad(paddings)
      inside.where_(part.pad(paddings), self.current)
    })
  })
  self.assign(next)
  next.dispose()
}

///|
/// Whether `variable_grads` and `minimize` include the variable by default.
pub fn Variable::set_trainable(self : Variable, trainable : Bool) -> Unit {
  self.trainable = trainable
}

///|
/// Frees the value and allows the name to be used again.
pub fn Variable::dispose(self : Variable) -> Unit {
  self.current.dispose()
  if engine.variables.get(self.name) is Some(v) && physical_equal(v, self) {
    engine.variables.remove(self.name)
  }
}

///|
pub impl Operand for Variable with fn to_tensor(self) {
  self.current
}

///|
pub impl TensorContainer for Variable with fn tensors(self) {
  [self.current]
}

///|
/// Disposes all variables.
pub fn dispose_variables() -> Unit {
  for v in engine.variables.values().collect() {
    v.dispose()
  }
}
