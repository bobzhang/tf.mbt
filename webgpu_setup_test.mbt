// Lets tools/webgpu run all tests on the GPU: the page provides a device before it
// loads the tests. Under `moon test` there is none, and this does nothing.

///|
extern "js" fn has_device() -> Bool =
  #|() => globalThis.tfTestDevice !== undefined

///|
extern "js" fn test_device() -> @webgpu.Device =
  #|() => globalThis.tfTestDevice

///|
extern "js" fn provide_report(report : () -> String) -> Unit =
  #|(report) => { globalThis.tfTestReport = report; }

///|
fn init {
  if has_device() {
    // Tests use tiny tensors, which would never reach the GPU otherwise.
    let gpu = @webgpu.WebGpuBackend::from_device(
      test_device(),
      forward_small=false,
    )
    @tf.register_backend("webgpu", gpu, priority=3)
    least_tolerance.val = 1.0e-4
    provide_report(() => {
      let fallbacks = gpu.fallbacks().iter().map(e => "\{e.0}: \{e.1}")
      "\{fallbacks.collect().join(", ")}\n\{gpu.errors().join("\n")}"
    })
  }
}
