///|
using @kernel {
  type TfError,
  type DType,
  type Buffer,
  type Data,
  type Value,
  type Kernel,
  type UnaryOp,
  type BinaryOp,
  type ReduceOp,
  type ConvInfo,
  type Interpolation,
  type FillMode,
  type Canvas,
  trait Backend,
  size_of,
}

///|
/// The elements of a tensor on the host, on the GPU, or both, or a plan how to compute
/// them. Only `overwrite` changes them, so copies stay valid otherwise.
priv struct Entry {
  dtype : DType
  length : Int32
  mut host : Buffer?
  mut gpu : GpuBuffer?
  mut plan : Plan?
  /// The tensor, unless it is disposed, and all operands of plans
  mut owners : Int32
  /// Will be needed for a long time, see `settle`.
  mut lasting : Bool
  /// How often the elements were changed
  mut changes : Int32
  /// Was computed as a part of something else already.
  mut fused : Bool
  /// At most this many steps are in the plan, including those of its operands.
  mut steps : Int32
  /// When it was visited, and its position among everything visited then
  mut visited : Double
  mut position : Int32
}

///|
fn Entry::new(
  dtype : DType,
  length : Int32,
  host? : Buffer,
  gpu? : GpuBuffer,
) -> Entry {
  {
    dtype,
    length,
    host,
    gpu,
    plan: None,
    owners: 1,
    lasting: false,
    changes: 0,
    fused: false,
    steps: 1,
    visited: 0,
    position: 0,
  }
}

///|
/// Runs kernels as WebGPU compute shaders.
///
/// Kernels without a shader (see `fallbacks`) run on the CPU. So do those on a few
/// numbers that are on the host already, where a round trip to the GPU would take
/// longer than the computation.
struct WebGpuBackend {
  gpu : Gpu
  entries : Map[Int32, Entry]
  mut next_id : Int32
  forward_small : Bool
  fallbacks : Map[String, Int32]
  /// How many tensors a shader can use
  max_buffers : Int32
  /// Counts how often plans were visited. An `Int32` could overflow.
  mut stamp : Double
}

///|
/// Uses an existing device. With `forward_small=false`, even tiny computations are
/// done by the GPU.
pub fn WebGpuBackend::from_device(
  device : Device,
  forward_small~ : Bool = true,
) -> WebGpuBackend {
  let gpu = Gpu::new(device)
  {
    gpu,
    entries: Map([]),
    next_id: 0,
    forward_small,
    fallbacks: Map([]),
    max_buffers: gpu.max_buffers(),
    stamp: 0,
  }
}

///|
/// Acquires a GPU. Returns `None` if there is none that can be used.
///
/// ```mbt nocheck
/// if @webgpu.WebGpuBackend::create() is Some(gpu) {
///   @tf.register_backend("webgpu", gpu, priority=3)
/// }
/// ```
pub async fn WebGpuBackend::create() -> WebGpuBackend? {
  Device::request().map(d => WebGpuBackend::from_device(d))
}

///|
/// How often every kind of kernel had to run on the CPU for lack of a shader.
pub fn WebGpuBackend::fallbacks(self : WebGpuBackend) -> Map[String, Int32] {
  self.fallbacks
}

///|
/// Errors reported by the device so far, like running out of memory.
pub fn WebGpuBackend::errors(self : WebGpuBackend) -> Array[String] {
  Array::from_fixed_array(self.gpu.errors())
}

///|
fn WebGpuBackend::add(self : WebGpuBackend, entry : Entry) -> Data {
  let id = self.next_id
  self.next_id += 1
  self.entries[id] = entry
  Handle(id)
}

///|
fn WebGpuBackend::add_host(self : WebGpuBackend, buffer : Buffer) -> Data {
  self.add(Entry::new(buffer.dtype(), buffer.length(), host=buffer))
}

///|
fn WebGpuBackend::entry(
  self : WebGpuBackend,
  data : Data,
) -> Entry raise TfError {
  match data {
    Handle(id) if self.entries.get(id) is Some(entry) => entry
    Handle(id) => raise Unsupported("Unknown data handle \{id}")
    Host(_) => raise Unsupported("Expected data of the WebGPU backend")
  }
}

///|
/// The tensor's memory on the GPU, after computing it or copying it there if necessary.
fn WebGpuBackend::on_gpu(
  self : WebGpuBackend,
  v : Value,
) -> GpuBuffer raise TfError {
  self.realize(self.entry(v.data))
}

///|
fn WebGpuBackend::on_host(
  self : WebGpuBackend,
  data : Data,
) -> Buffer raise TfError {
  let entry = self.entry(data)
  match entry.host {
    Some(host) => host
    None => {
      let buffer = self.realize(entry)
      let host = self.gpu.read_sync(buffer, entry.dtype, entry.length)
      entry.host = Some(host)
      host
    }
  }
}

///|
/// Frees intermediate results.
fn WebGpuBackend::drop(self : WebGpuBackend, v : Value) -> Unit {
  Backend::dispose(self, v.data)
}

///|
pub impl Backend for WebGpuBackend with fn upload(self, buffer) {
  self.add_host(buffer)
}

///|
pub impl Backend for WebGpuBackend with fn download(self, data) {
  self.on_host(data)
}

///|
pub impl Backend for WebGpuBackend with fn read(self, data) {
  let entry = self.entry(data)
  match entry.host {
    Some(host) => host
    None => {
      let buffer = self.realize(entry)
      let { changes, .. } = entry
      let host = self.gpu.read(buffer, entry.dtype, entry.length)
      if entry.changes == changes {
        entry.host = Some(host)
      }
      host
    }
  }
}

///|
pub impl Backend for WebGpuBackend with fn dispose(self, data) {
  if data is Handle(id) && self.entries.get(id) is Some(entry) {
    self.entries.remove(id)
    self.release(entry)
  }
}

///|
pub impl Backend for WebGpuBackend with fn fill(self, dtype, length, value) {
  if length <= SMALL || !(dtype is (F32 | I32 | Bool)) {
    return self.add_host(Buffer::filled(dtype, length, value))
  }
  let entry = Entry::new(dtype, length)
  entry.plan = Some({ step: Fill(value), operands: [], })
  self.add(entry)
}

///|
pub impl Backend for WebGpuBackend with fn random(
  self,
  distribution,
  length,
  seed~,
) {
  guard length > SMALL else { return None }
  let entry = Entry::new(F32, length)
  entry.plan = Some({ step: Random(distribution, seed), operands: [], })
  Some(self.add(entry))
}

///|
pub impl Backend for WebGpuBackend with fn settle(self, data) {
  if data is Handle(id) && self.entries.get(id) is Some(entry) {
    entry.lasting = true
  }
}

///|
fn WebGpuBackend::run_on_cpu(
  self : WebGpuBackend,
  kernel : Kernel,
  xs : Array[Value],
) -> Array[Value] raise TfError {
  let inputs = xs.map(x => { ..x, data: Data::Host(self.on_host(x.data)), })
  let outputs = Backend::run(@kernel.CpuBackend::{ }, kernel, inputs)
  outputs.map(y => {
    match y.data {
      Host(buffer) => { ..y, data: self.add_host(buffer), }
      Handle(_) => y
    }
  })
}

///|
/// Total number of elements up to which a computation is not worth sending away.
const SMALL : Int32 = 128

///|
/// Whether a kernel can make a large tensor from a few numbers, like the gradient of a
/// sum does. The host would need long for that, and then has to upload the result.
fn is_large(kernel : Kernel, xs : Array[Value]) -> Bool {
  let size = match kernel {
    BroadcastTo(shape) | ScatterNd(shape) | SparseToDense(shape) =>
      size_of(shape)
    Tile(reps) => size_of(xs[0].shape) * size_of(reps)
    Pad(paddings, ..) => {
      let shape = xs[0].shape.mapi((i, n) => n + paddings[i].0 + paddings[i].1)
      size_of(shape)
    }
    OneHot(depth~, ..) => size_of(xs[0].shape) * depth
    UnsortedSegmentSum(num_segments~) => {
      let ids = Int32::max(1, size_of(xs[1].shape))
      size_of(xs[0].shape) / ids * num_segments
    }
    ConvBackpropInput(info)
    | DepthwiseConvBackpropInput(info)
    | AvgPoolGrad(info) => size_of(info.in_shape)
    Resize(_, size~, ..) | Transform(_, size~, ..) =>
      xs[0].shape[0] * size.0 * size.1 * xs[0].shape[3]
    // One picture for every box
    CropAndResize(_, size~, ..) =>
      xs[1].shape[0] * size.0 * size.1 * xs[0].shape[3]
    _ => 0
  }
  size > SMALL
}

///|
pub impl Backend for WebGpuBackend with fn run(self, kernel, xs) {
  // Empty tensors would go to the CPU below, together with everything else that they
  // are combined with. Caches of `TransformerDecoder` start and end with these cases.
  let xs = match kernel {
    Slice(size~, ..) if size_of(size) == 0 => {
      let empty = @kernel.Buffer::zeros(xs[0].dtype, 0)
      return [{ ..xs[0], shape: size, data: self.add_host(empty), }]
    }
    Concat(_) if xs.iter().any(x => size_of(x.shape) > 0) =>
      xs.filter(x => size_of(x.shape) > 0)
    _ => xs
  }
  let mut total = 0
  let mut supported = true
  let mut all_on_host = true
  for x in xs {
    let n = size_of(x.shape)
    total += n
    // Buffers can not be empty, and strings and complex numbers stay on the host.
    if n == 0 || !(x.dtype is (F32 | I32 | Bool)) {
      supported = false
    }
    if self.entry(x.data).host is None {
      all_on_host = false
    }
  }
  if self.forward_small &&
    all_on_host &&
    total <= SMALL &&
    !is_large(kernel, xs) {
    return self.run_on_cpu(kernel, xs)
  }
  if supported && self.dispatch(kernel, xs) is Some(result) {
    return result
  }
  if supported {
    let name = Repr(kernel).to_string()
    let name = match name.find("(") {
      Some(i) => name[:i].to_owned()
      None => name
    }
    self.fallbacks[name] = self.fallbacks.get(name).unwrap_or(0) + 1
  }
  self.run_on_cpu(kernel, xs)
}

///|
/// Runs the kernel's shader, or returns `None` if there is none for these arguments.
/// Inputs are never empty.
fn WebGpuBackend::dispatch(
  self : WebGpuBackend,
  kernel : Kernel,
  xs : Array[Value],
) -> Array[Value]? raise TfError {
  let one : (Value) -> Array[Value]? = v => Some([v])
  match kernel {
    Unary(op) => self.unary(op, xs[0]).map(v => [v])
    Binary(op) => self.binary(op, xs[0], xs[1]).map(v => [v])
    Cast(dtype) => self.cast(xs[0], dtype).map(v => [v])
    Select => one(self.select(xs[0], xs[1], xs[2]))
    Reduce(op, axes~) => self.reduce(op, xs[0], axes).map(v => [v])
    ArgMax(axis~) => one(self.arg_reduce(xs[0], axis, max=true))
    ArgMin(axis~) => one(self.arg_reduce(xs[0], axis, max=false))
    Cumsum(axis~, exclusive~, reverse~) =>
      one(self.cumulate(xs[0], axis, exclusive, reverse, product=false))
    Cumprod(axis~, exclusive~, reverse~) =>
      one(self.cumulate(xs[0], axis, exclusive, reverse, product=true))
    Softmax => one(self.softmax(xs[0], log=false))
    LogSoftmax => one(self.softmax(xs[0], log=true))
    Transpose(perm) => one(self.transpose(xs[0], perm))
    BroadcastTo(shape) => {
      guard size_of(shape) > 0 else { return None }
      one(self.broadcast(xs[0], shape))
    }
    Slice(begin~, size~) => {
      guard size_of(size) > 0 else { return None }
      one(self.slice(xs[0], begin, size))
    }
    Concat(axis~) => one(self.concat(xs, axis))
    Pad(paddings, value~) => one(self.pad(xs[0], paddings, value))
    Tile(reps) => {
      guard reps.iter().all(r => r > 0) else { return None }
      one(self.tile(xs[0], reps))
    }
    Reverse(axes~) => one(self.reverse(xs[0], axes))
    Gather(axis~, batch_dims~) =>
      self.gather(xs[0], xs[1], axis, batch_dims).map(v => [v])
    GatherNd => self.gather_nd(xs[0], xs[1]).map(v => [v])
    ScatterNd(shape) =>
      self.scatter(None, shape, xs[0], xs[1], accumulate=true).map(v => [v])
    TensorScatterUpdate =>
      self
      .scatter(Some(xs[0]), xs[0].shape, xs[1], xs[2], accumulate=false)
      .map(v => [v])
    SparseToDense(shape) =>
      self
      .scatter(Some(xs[2]), shape, xs[0], xs[1], accumulate=false)
      .map(v => [v])
    OneHot(depth~, on~, off~, dtype~) =>
      self.one_hot(xs[0], depth, on, off, dtype).map(v => [v])
    UnsortedSegmentSum(num_segments~) =>
      self.unsorted_segment_sum(xs[0], xs[1], num_segments).map(v => [v])
    TopK(k~) => self.top_k(xs[0], k)
    SearchSorted(right~) => one(self.search_sorted(xs[0], xs[1], right))
    MatMul(transpose_a~, transpose_b~) =>
      self.mat_mul(xs[0], xs[1], transpose_a, transpose_b).map(v => [v])
    PackedMatMul(packing) =>
      self.packed_mat_mul(xs[0], xs[1], xs[2], packing).map(v => [v])
    PackedGather(packing) =>
      self.packed_gather(xs[0], xs[1], xs[2], packing).map(v => [v])
    Conv(info) => self.conv(xs[0], xs[1], info).map(v => [v])
    ConvBackpropInput(info) =>
      self.conv_backprop_input(xs[0], xs[1], info).map(v => [v])
    ConvBackpropFilter(info) =>
      self.conv_backprop_filter(xs[0], xs[1], info).map(v => [v])
    DepthwiseConv(info) => self.depthwise(xs[0], xs[1], info).map(v => [v])
    DepthwiseConvBackpropInput(info) =>
      self.depthwise_backprop_input(xs[0], xs[1], info).map(v => [v])
    DepthwiseConvBackpropFilter(info) =>
      self.depthwise_backprop_filter(xs[0], xs[1], info).map(v => [v])
    MaxPool(info) => self.max_pool(xs[0], info).map(v => [v])
    MaxPoolGrad(info) => self.max_pool_grad(xs[0], xs[1], info).map(v => [v])
    MaxPoolWithArgmax(info, include_batch~) =>
      self.max_pool_with_argmax(xs[0], info, include_batch)
    AvgPool(info) => self.avg_pool(xs[0], info).map(v => [v])
    AvgPoolGrad(info) => self.avg_pool_grad(xs[0], info).map(v => [v])
    Dilation2D(info) => self.dilation2d(xs[0], xs[1], info).map(v => [v])
    BatchNorm(epsilon~) => self.batch_norm(xs, epsilon).map(v => [v])
    LRN(depth_radius~, bias~, alpha~, beta~) =>
      self.lrn(xs[0], depth_radius, bias, alpha, beta).map(v => [v])
    LRNGrad(depth_radius~, bias~, alpha~, beta~) =>
      self.lrn_grad(xs, depth_radius, bias, alpha, beta).map(v => [v])
    Resize(mode, size~, align_corners~, half_pixel_centers~) =>
      self
      .resize(xs[0], mode, size, align_corners, half_pixel_centers)
      .map(v => [v])
    ResizeGrad(mode, align_corners~, half_pixel_centers~) =>
      self
      .resize_grad(xs[0], xs[1], mode, align_corners, half_pixel_centers)
      .map(v => [v])
    CropAndResize(mode, size~, extrapolation_value~) =>
      self.crop_and_resize(xs, mode, size, extrapolation_value).map(v => [v])
    RotateWithOffset(radians~, fill~, center~) =>
      self.rotate_with_offset(xs[0], radians, fill, center).map(v => [v])
    Transform(mode, fill_mode~, fill_value~, size~) =>
      self
      .transform(xs[0], xs[1], mode, fill_mode, fill_value, size)
      .map(v => [v])
    // These need data-dependent output sizes, sorting, random numbers that match the
    // CPU backend, or complex numbers.
    _ => None
  }
}
