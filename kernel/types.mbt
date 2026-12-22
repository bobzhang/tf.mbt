///|
/// Everything that can go wrong while building or running a computation.
#derive(Debug)
pub(all) suberror TfError {
  /// Operand shapes are incompatible.
  ShapeMismatch(String)
  /// An argument is out of range or otherwise invalid.
  InvalidArgument(String)
  /// The active backend, or a gradient, does not support the operation.
  Unsupported(String)
  /// A tensor was used after `dispose()`.
  Disposed(String)
}

///|
pub fn TfError::message(self : TfError) -> String {
  match self {
    ShapeMismatch(s) | InvalidArgument(s) | Unsupported(s) | Disposed(s) => s
  }
}

///|
pub impl Show for TfError with fn output(self, logger) {
  logger.write_string(self.message())
}

///|
/// Element type of a tensor.
#derive(Eq, Debug, Hash)
pub(all) enum DType {
  F32
  I32
  Bool
  Complex64
  Str
}

///|
/// The tfjs name of the type (`"float32"`, `"int32"`, ...).
pub fn DType::name(self : DType) -> String {
  match self {
    F32 => "float32"
    I32 => "int32"
    Bool => "bool"
    Complex64 => "complex64"
    Str => "string"
  }
}

///|
pub fn DType::from_name(name : String) -> DType raise TfError {
  match name {
    "float32" => F32
    "int32" => I32
    "bool" => Bool
    "complex64" => Complex64
    "string" => Str
    _ => raise InvalidArgument("Unknown dtype '\{name}'")
  }
}

///|
/// Bytes used by one element, following tfjs' accounting. Strings report 0.
pub fn DType::byte_size(self : DType) -> Int32 {
  match self {
    F32 | I32 => 4
    Bool => 1
    Complex64 => 8
    Str => 0
  }
}

///|
/// Smallest type both arguments can be converted to.
pub fn upcast_type(a : DType, b : DType) -> DType raise TfError {
  match (a, b) {
    (Str, Str) => Str
    (Str, _) | (_, Str) =>
      raise InvalidArgument("Can not upcast \{a.name()} with \{b.name()}")
    (Complex64, _) | (_, Complex64) => Complex64
    (F32, _) | (_, F32) => F32
    (I32, _) | (_, I32) => I32
    (Bool, Bool) => Bool
  }
}

///|
/// Host memory holding the elements of a tensor in row-major order.
pub(all) enum Buffer {
  F32(FixedArray[Float])
  I32(FixedArray[Int32])
  Bool(FixedArray[Byte])
  /// Real and imaginary parts.
  Complex64(FixedArray[Float], FixedArray[Float])
  Str(FixedArray[String])
}

///|
/// `length` times the same number.
pub fn Buffer::filled(dtype : DType, length : Int32, value : Double) -> Buffer {
  // Typed arrays start with zeros.
  if value == 0 && 1.0 / value > 0 && dtype is (F32 | I32 | Bool) {
    return Buffer::zeros(dtype, length)
  }
  Buffer::seal(dtype, FixedArray::make(length, value))
}

///|
pub fn Buffer::zeros(dtype : DType, n : Int32) -> Buffer {
  match dtype {
    F32 => F32(alloc_f32(n))
    I32 => I32(alloc_i32(n))
    Bool => Bool(alloc_u8(n))
    Complex64 => Complex64(alloc_f32(n), alloc_f32(n))
    Str => Str(FixedArray::make(n, ""))
  }
}

///|
pub fn Buffer::dtype(self : Buffer) -> DType {
  match self {
    F32(_) => F32
    I32(_) => I32
    Bool(_) => Bool
    Complex64(_, _) => Complex64
    Str(_) => Str
  }
}

///|
pub fn Buffer::length(self : Buffer) -> Int32 {
  match self {
    F32(a) => a.length()
    I32(a) => a.length()
    Bool(a) => a.length()
    Complex64(a, _) => a.length()
    Str(a) => a.length()
  }
}

///|
/// Reads the elements as doubles. **The result may alias the buffer**, so it must
/// not be written to. Only numeric buffers have such a view.
pub fn Buffer::view(self : Buffer) -> FixedArray[Double] raise TfError {
  match self {
    F32(a) => view_f32(a)
    I32(a) => view_i32(a)
    Bool(a) => view_u8(a)
    Complex64(_, _) =>
      raise Unsupported("this kernel does not support complex64 tensors")
    Str(_) => raise Unsupported("this kernel does not support string tensors")
  }
}

///|
/// Reads the elements as integers (used for index tensors).
pub fn Buffer::ints(self : Buffer) -> FixedArray[Int32] raise TfError {
  match self {
    I32(a) => a
    _ => {
      let v = self.view()
      let r = alloc_i32(v.length())
      for i in 0..<v.length() {
        r[i] = v[i].to_int()
      }
      r
    }
  }
}

///|
/// Zeroed scratch storage to be turned into a buffer of type `dtype` by `seal`.
fn out(dtype : DType, n : Int32) -> FixedArray[Double] {
  match dtype {
    I32 => out_i32(n)
    Bool => out_u8(n)
    _ => out_f32(n)
  }
}

///|
/// Converts doubles to a numeric buffer, reusing the storage when possible.
pub fn Buffer::seal(dtype : DType, a : FixedArray[Double]) -> Buffer {
  match dtype {
    I32 => I32(seal_i32(a))
    Bool => Bool(seal_u8(a))
    _ => F32(seal_f32(a))
  }
}

///|
/// `result[i] = self[index[i]]`, or the zero value where `index[i] < 0`.
pub fn Buffer::take(self : Buffer, index : FixedArray[Int32]) -> Buffer {
  let n = index.length()
  match self {
    F32(a) => {
      let r = alloc_f32(n)
      gather_into(r, a, index)
      F32(r)
    }
    I32(a) => {
      let r = alloc_i32(n)
      gather_into(r, a, index)
      I32(r)
    }
    Bool(a) => {
      let r = alloc_u8(n)
      gather_into(r, a, index)
      Bool(r)
    }
    Complex64(a, b) => {
      let r = alloc_f32(n)
      let i = alloc_f32(n)
      gather_into(r, a, index)
      gather_into(i, b, index)
      Complex64(r, i)
    }
    Str(a) => {
      let r = FixedArray::make(n, "")
      gather_into(r, a, index)
      Str(r)
    }
  }
}

///|
fn[T] gather_into(
  dst : FixedArray[T],
  src : FixedArray[T],
  index : FixedArray[Int32],
) -> Unit {
  for i in 0..<index.length() {
    let j = index[i]
    if j >= 0 {
      dst[i] = src[j]
    }
  }
}

///|
/// Copies `len` elements between buffers of the same type.
fn Buffer::blit(
  self : Buffer,
  src_offset : Int32,
  dst : Buffer,
  dst_offset : Int32,
  len : Int32,
) -> Unit raise TfError {
  match (self, dst) {
    (F32(a), F32(b)) => copy_run(a, src_offset, b, dst_offset, len)
    (I32(a), I32(b)) => copy_run(a, src_offset, b, dst_offset, len)
    (Bool(a), Bool(b)) => copy_run(a, src_offset, b, dst_offset, len)
    (Complex64(a, c), Complex64(b, d)) => {
      copy_run(a, src_offset, b, dst_offset, len)
      copy_run(c, src_offset, d, dst_offset, len)
    }
    (Str(a), Str(b)) => copy_run(a, src_offset, b, dst_offset, len)
    _ =>
      raise InvalidArgument(
        "Can not copy \{self.dtype().name()} elements into a \{dst.dtype().name()} buffer",
      )
  }
}

///|
fn[T] copy_run(
  src : FixedArray[T],
  src_offset : Int32,
  dst : FixedArray[T],
  dst_offset : Int32,
  len : Int32,
) -> Unit {
  for i in 0..<len {
    dst[dst_offset + i] = src[src_offset + i]
  }
}

///|
pub fn Buffer::copy(self : Buffer) -> Buffer raise TfError {
  let r = Buffer::zeros(self.dtype(), self.length())
  self.blit(0, r, 0, self.length())
  r
}

///|
/// Where the elements of a tensor live.
///
/// `Host` data is ordinary garbage-collected memory. A backend with its own memory
/// (wasm linear memory, a GPU, ...) hands out a `Handle` instead and frees it in
/// `Backend::dispose`.
pub(all) enum Data {
  Host(Buffer)
  Handle(Int32)
}

///|
/// An untracked tensor, as consumed and produced by backends.
pub(all) struct Value {
  dtype : DType
  shape : Array[Int32]
  data : Data
}

///|
pub fn Value::host(shape : Array[Int32], buffer : Buffer) -> Value {
  { dtype: buffer.dtype(), shape, data: Host(buffer), }
}
