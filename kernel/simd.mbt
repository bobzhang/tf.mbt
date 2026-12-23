// A backend for targets with 128-bit vector instructions. It works on 32-bit floats
// directly instead of going through doubles, and leaves everything it has no faster
// kernel for to the CPU backend.

///|
priv struct SimdBackend {}

///|
/// The backend using vector instructions, on targets that have them.
pub fn simd_backend() -> &Backend? {
  Some(SimdBackend::{ })
}

///|
impl Backend for SimdBackend with fn run(_, kernel, xs) {
  match simd_run(kernel, xs) {
    Some(value) => [value]
    None => Backend::run(CpuBackend::{ }, kernel, xs)
  }
}

///|
/// Returns `None` for everything that is left to the CPU backend.
fn simd_run(kernel : Kernel, xs : Array[Value]) -> Value? raise TfError {
  match kernel {
    Unary(op) => simd_unary(op, xs[0])
    Binary(op) => simd_binary(op, xs[0], xs[1])
    Reduce(op, axes~) => simd_reduce(op, xs[0], axes)
    Softmax => simd_softmax(xs[0])
    Transpose(perm) => simd_transpose(xs[0], perm)
    MatMul(transpose_a~, transpose_b~) =>
      simd_mat_mul(xs[0], xs[1], transpose_a, transpose_b)
    Conv(info) => simd_conv(xs[0], xs[1], info)
    ConvBackpropInput(info) => simd_conv_backprop_input(xs[0], xs[1], info)
    ConvBackpropFilter(info) => simd_conv_backprop_filter(xs[0], xs[1], info)
    DepthwiseConv(info) => simd_depthwise(xs[0], xs[1], info, Output)
    DepthwiseConvBackpropInput(info) =>
      simd_depthwise(xs[0], xs[1], info, Input)
    DepthwiseConvBackpropFilter(info) =>
      simd_depthwise(xs[0], xs[1], info, Filter)
    MaxPool(info) => simd_max_pool(xs[0], info)
    AvgPool(info) => simd_avg_pool(xs[0], info)
    AvgPoolGrad(info) => simd_avg_pool_grad(xs[0], info)
    BatchNorm(epsilon~) =>
      simd_batch_norm(xs[0], xs[1], xs[2], xs[3], xs[4], epsilon)
    _ => None
  }
}

///|
/// The elements of a float32 tensor whose byte offsets fit in an `Int32`.
fn floats(x : Value) -> FixedArray[Float]? raise TfError {
  match host(x) {
    F32(a) if a.length() < 0x1fffffff => Some(a)
    _ => None
  }
}

///|
/// The same array as bytes, which is what vector loads and stores take. Both have
/// the same representation on these targets, but **the length is that of the original
/// array**: check ranges before making the view.
fn as_bytes(a : FixedArray[Float]) -> FixedArray[Byte] {
  pointer_as_bytes(floats_as_pointer(a))
}

///|
fn f64_as_bytes(a : FixedArray[Double]) -> FixedArray[Byte] {
  pointer_as_bytes(doubles_as_pointer(a))
}

///|
/// `void*` in C. Going through it makes the conversion legal there: GCC 14 rejects a
/// `float*` where it expects an `unsigned char*`.
#external
priv type Pointer

///|
fn floats_as_pointer(a : FixedArray[Float]) -> Pointer = "%identity"

///|
fn doubles_as_pointer(a : FixedArray[Double]) -> Pointer = "%identity"

///|
fn pointer_as_bytes(a : Pointer) -> FixedArray[Byte] = "%identity"

///|
/// Vector loads and stores are not checked. Every kernel verifies the ranges it is
/// about to use with this function first.
fn check_floats(a : FixedArray[Float], at : Int32, n : Int32) -> Unit {
  guard n <= 0 || (at >= 0 && n <= a.length() && at <= a.length() - n) else {
    abort("index out of bounds")
  }
}

///|
/// Loads the four floats starting at element `i`.
#inline
fn load(a : FixedArray[Byte], i : Int32) -> V128 {
  @simd.v128_load(a, i * 4)
}

///|
#inline
fn store(a : FixedArray[Byte], i : Int32, v : V128) -> Unit {
  @simd.v128_store(a, i * 4, v)
}

///|
/// Loads `n < 4` floats, followed by zeros.
fn load_part(a : FixedArray[Float], i : Int32, n : Int32) -> V128 {
  let mut v = @simd.f32x4_splat(0)
  if n > 0 {
    v = @simd.f32x4_replace_lane(v, a[i], 0)
  }
  if n > 1 {
    v = @simd.f32x4_replace_lane(v, a[i + 1], 1)
  }
  if n > 2 {
    v = @simd.f32x4_replace_lane(v, a[i + 2], 2)
  }
  v
}

///|
/// Stores the first `n < 4` lanes.
fn store_part(a : FixedArray[Float], i : Int32, n : Int32, v : V128) -> Unit {
  if n > 0 {
    a[i] = @simd.f32x4_extract_lane(v, 0)
  }
  if n > 1 {
    a[i + 1] = @simd.f32x4_extract_lane(v, 1)
  }
  if n > 2 {
    a[i + 2] = @simd.f32x4_extract_lane(v, 2)
  }
}

///|
#inline
fn splat(v : Double) -> V128 {
  @simd.f32x4_splat(Float::from_double(v))
}
