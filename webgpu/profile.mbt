// Measuring what the GPU does.

///|
/// What a backend did since it was created.
pub struct Counters {
  /// Compute shaders that were run
  jobs : Int32
  /// Batches in which they were sent to the GPU
  submissions : Int32
  /// Different shaders that had to be compiled
  shaders : Int32
  /// Tensors read back, and how many of them stopped the page until they were there
  reads : Int32
  blocking_reads : Int32
  /// Memory on the GPU, including what is kept for later tensors, now and at most
  bytes : Double
  peak_bytes : Double
}

///|
pub fn WebGpuBackend::counters(self : WebGpuBackend) -> Counters {
  let get = name => self.gpu.counter(name)
  {
    jobs: get("jobs").to_int(),
    submissions: get("submissions").to_int(),
    shaders: get("shaders").to_int(),
    reads: get("reads").to_int(),
    blocking_reads: get("blockingReads").to_int(),
    bytes: get("bytes"),
    peak_bytes: get("peakBytes"),
  }
}

///|
/// The time the GPU spent on one kind of shader.
pub struct ShaderTime {
  name : String
  jobs : Int32
  milliseconds : Double
}

///|
/// Runs `f` and measures the time of every shader on the GPU, longest first. The result is
/// empty if the device can not measure time. Browsers round these times, so they are only
/// meaningful for shaders that ran many times or long.
///
/// This slows the GPU down, because it has to finish every job before the next one.
pub async fn WebGpuBackend::profile(
  self : WebGpuBackend,
  f : async () -> Unit,
) -> Array[ShaderTime] {
  guard self.gpu.start_profile() else {
    f()
    return []
  }
  {
    errdefer self.gpu.cancel_profile()
    f()
  }
  let (names, times) = self.gpu.times()
  let total : Map[String, (Int32, Double)] = Map([])
  for i, name in names {
    let (jobs, ms) = total.get(name).unwrap_or((0, 0))
    total[name] = (jobs + 1, ms + times[i])
  }
  let result = total
    .iter()
    .map(e => { name: e.0, jobs: e.1.0, milliseconds: e.1.1, })
    .collect()
  result.sort_by((a, b) => b.milliseconds.compare(a.milliseconds))
  result
}
