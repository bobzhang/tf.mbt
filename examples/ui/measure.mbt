///|
fn rounded(x : Double, digits : Int32) -> Double {
  let scale = @math.pow(10.0, digits.to_double())
  (x * scale).round() / scale
}

///|
/// Prints how long `f` usually takes, and what the GPU spends the time on. `f` has to wait for
/// its results.
pub async fn measure(
  gpu : @webgpu.WebGpuBackend,
  name : String,
  runs : Int32,
  f : async () -> Unit,
) -> Unit {
  // Compile shaders and fill the pool of buffers first.
  f()
  f()
  let before = gpu.counters()
  let times = []
  for _ in 0..<runs {
    let start = now()
    f()
    times.push(now() - start)
  }
  times.sort()
  let passed = times[runs / 2]
  let after = gpu.counters()
  let jobs = (after.jobs - before.jobs) / runs
  let memory = (after.peak_bytes / 1.0e6).round()
  let times = gpu.profile(f)
  let total = times.fold(init=0.0, (sum, t) => sum + t.milliseconds)
  println(
    "\{name}: \{rounded(passed, 1)} ms, \{jobs} jobs, \{after.shaders} shaders, up to \{memory} MB, \{rounded(total, 1)} ms on the GPU",
  )
  for t in times.iter().take(14) {
    let shader = if t.name.length() > 90 {
      t.name[:90].to_owned()
    } else {
      t.name
    }
    println("  \{rounded(t.milliseconds, 2)} ms, \{t.jobs} times: \{shader}")
  }
  let fallbacks = gpu.fallbacks()
  if !fallbacks.is_empty() {
    println("  on the CPU: \{Repr(fallbacks)}")
  }
}
