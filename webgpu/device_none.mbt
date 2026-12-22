// WebGPU is only available to JavaScript. These stubs let packages that support it be
// built for the other targets.

///|
/// A `GPUDevice`.
#external
pub type Device

///|
#external
priv type Gpu

///|
#external
priv type GpuBuffer

///|
const REASON : String = "WebGPU is only available on the JS target"

///|
/// The device to use, or `None` if the environment has no usable GPU.
#warnings("-unused_async")
pub async fn Device::request() -> Device? {
  None
}

///|
fn Gpu::new(_ : Device) -> Gpu {
  abort(REASON)
}

///|
fn Gpu::alloc(_ : Gpu, _ : Int32) -> GpuBuffer {
  abort(REASON)
}

///|
fn Gpu::free(_ : Gpu, _ : GpuBuffer) -> Unit {
  abort(REASON)
}

///|
fn Gpu::write(_ : Gpu, _ : GpuBuffer, _ : Buffer) -> Unit {
  abort(REASON)
}

///|
fn Gpu::run(
  _ : Gpu,
  _ : String,
  _ : () -> String,
  _ : String,
  _ : FixedArray[GpuBuffer],
  _ : FixedArray[Int32],
  _ : Int32,
  _ : Int32,
  _ : Int32,
) -> Unit {
  abort(REASON)
}

///|
fn Gpu::read_sync(
  _ : Gpu,
  _ : GpuBuffer,
  _ : DType,
  _ : Int32,
) -> Buffer raise TfError {
  raise Unsupported(REASON)
}

///|
#warnings("-unused_async")
async fn Gpu::read(_ : Gpu, _ : GpuBuffer, _ : DType, _ : Int32) -> Buffer {
  raise TfError::Unsupported(REASON)
}

///|
fn Gpu::errors(_ : Gpu) -> FixedArray[String] {
  []
}

///|
fn Gpu::counter(_ : Gpu, _ : String) -> Double {
  0
}

///|
fn Gpu::start_profile(_ : Gpu) -> Bool {
  false
}

///|
#warnings("-unused_async")
async fn Gpu::times(_ : Gpu) -> (FixedArray[String], FixedArray[Double]) {
  ([], [])
}

///|
fn Gpu::cancel_profile(_ : Gpu) -> Unit {
  abort(REASON)
}

///|
fn Gpu::max_buffers(_ : Gpu) -> Int32 {
  0
}

///|
#warnings("-unused_async")
async fn Gpu::draw(
  _ : Gpu,
  _ : GpuBuffer,
  _ : Canvas,
  width~ : Int32,
  height~ : Int32,
  stride~ : Int32,
) -> Bool {
  let _ = (width, height, stride)
  false
}

///|
fn Gpu::blue_first(_ : Gpu) -> Bool {
  false
}
