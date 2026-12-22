///|
extern "js" fn frame_promise() -> @js_async.Promise[Unit] =
  #|() => new Promise((resolve) => {
  #|  // Hidden pages get no frames, but should not stop.
  #|  const timer = setTimeout(resolve, 200);
  #|  globalThis.requestAnimationFrame?.(() => { clearTimeout(timer); resolve(); });
  #|})

///|
/// Waits until the browser is about to show the next frame. Programs that compute for a
/// long time should call it now and then, so that the page stays responsive.
pub async fn next_frame() -> Unit {
  frame_promise().wait()
}
