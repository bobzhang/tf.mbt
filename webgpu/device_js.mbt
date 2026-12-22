// The part that talks to the browser. Everything else in this package is plain
// MoonBit that produces shaders.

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
#external
priv type JsArray

///|
/// The device to use, or `None` if the environment has no usable GPU.
pub async fn Device::request() -> Device? {
  let device = request_device().wait()
  if is_null(device) {
    None
  } else {
    Some(device)
  }
}

///|
extern "js" fn is_null(device : Device) -> Bool =
  #|(device) => device === null

///|
extern "js" fn request_device() -> @js_async.Promise[Device] =
  #|async () => {
  #|  if (!globalThis.navigator?.gpu) return null;
  #|  const adapter = await navigator.gpu.requestAdapter({
  #|    powerPreference: 'high-performance',
  #|  });
  #|  if (!adapter) return null;
  #|  // The defaults allow buffers of just 128 MB, and 8 of them at a time.
  #|  const requiredLimits = {};
  #|  for (const name of ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage']) {
  #|    requiredLimits[name] = adapter.limits[name];
  #|  }
  #|  // For `profile`
  #|  const requiredFeatures = ['timestamp-query'].filter((f) => adapter.features.has(f));
  #|  return await adapter.requestDevice({ requiredLimits, requiredFeatures });
  #|}

///|
/// Wraps a device with everything needed to run many small jobs efficiently: jobs are
/// recorded and submitted in batches, and pipelines and buffers are reused.
extern "js" fn Gpu::new(device : Device) -> Gpu =
  #|(device) => {
  #|  const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  #|  const UNIFORM_BYTES = 1 << 16;
  #|  const BATCH = 32;
  #|  const MAX_POOLED = 1 << 29;
  #|  const alignment = device.limits.minUniformBufferOffsetAlignment;
  #|  const pipelines = new Map();
  #|  const layouts = new Map();
  #|  // Free buffers by size, the sizes in the order in which they were last used.
  #|  const pool = new Map();
  #|  let pooled = 0;
  #|  const errors = [];
  #|  device.addEventListener('uncapturederror', (e) => {
  #|    errors.push(e.error.message);
  #|    console.error(e.error.message);
  #|  });
  #|  // Parameters of all recorded jobs, written to the GPU in one go.
  #|  const params = device.createBuffer({
  #|    size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  #|  });
  #|  const paramsHost = new Uint8Array(UNIFORM_BYTES);
  #|  let paramsUsed = 0;
  #|  let encoder = null;
  #|  let pass = null;
  #|  let jobs = 0;
  #|  const counters = { jobs: 0, submissions: 0, shaders: 0, reads: 0, blockingReads: 0, bytes: 0, peakBytes: 0 };
  #|  // While profiling: the times of all jobs, two for each, and the names of the jobs.
  #|  const MAX_TIMES = 4096;
  #|  let profile = null;
  #|  // Buffers used by jobs that are recorded but not submitted.
  #|  let pending = new Set();
  #|
  #|  const ready = () => (encoder ??= device.createCommandEncoder());
  #|  const endPass = () => { pass?.end(); pass = null; };
  #|  const flush = () => {
  #|    if (!encoder) return;
  #|    endPass();
  #|    if (paramsUsed > 0) device.queue.writeBuffer(params, 0, paramsHost, 0, paramsUsed);
  #|    device.queue.submit([encoder.finish()]);
  #|    counters.submissions++;
  #|    encoder = null;
  #|    jobs = 0;
  #|    paramsUsed = 0;
  #|    pending.clear();
  #|  };
  #|  // Four sizes per power of two, so that buffers can be reused for similar tensors.
  #|  const roundSize = (bytes) => {
  #|    if (bytes <= 1024) return Math.max(16, Math.ceil(bytes / 16) * 16);
  #|    const step = 2 ** (Math.floor(Math.log2(bytes - 1)) - 2);
  #|    return Math.ceil(bytes / step) * step;
  #|  };
  #|  const used = (size) => {
  #|    const free = pool.get(size);
  #|    if (free) { pool.delete(size); pool.set(size, free); }
  #|    return free;
  #|  };
  #|  const alloc = (bytes) => {
  #|    const size = roundSize(bytes);
  #|    const free = used(size);
  #|    if (free?.length > 0) {
  #|      pooled -= size;
  #|      return free.pop();
  #|    }
  #|    counters.bytes += size;
  #|    counters.peakBytes = Math.max(counters.peakBytes, counters.bytes);
  #|    return device.createBuffer({ size, usage: STORAGE });
  #|  };
  #|  const release = (buffer) => {
  #|    pooled += buffer.size;
  #|    const free = used(buffer.size);
  #|    if (free) free.push(buffer); else pool.set(buffer.size, [buffer]);
  #|    // Give up sizes that were not needed for the longest time.
  #|    while (pooled > MAX_POOLED) {
  #|      const [size, oldest] = pool.entries().next().value;
  #|      const old = oldest.pop();
  #|      if (oldest.length === 0) pool.delete(size);
  #|      if (!old) continue;
  #|      if (pending.has(old)) flush();
  #|      pooled -= size;
  #|      counters.bytes -= size;
  #|      old.destroy();
  #|    }
  #|  };
  #|  const layoutFor = (kinds) => {
  #|    let layout = layouts.get(kinds);
  #|    if (!layout) {
  #|      const types = { u: 'uniform', r: 'read-only-storage', w: 'storage' };
  #|      const group = device.createBindGroupLayout({
  #|        entries: [...kinds].map((kind, binding) => ({
  #|          binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: types[kind] },
  #|        })),
  #|      });
  #|      layout = { group, pipeline: device.createPipelineLayout({ bindGroupLayouts: [group] }) };
  #|      layouts.set(kinds, layout);
  #|    }
  #|    return layout;
  #|  };
  #|  const run = (key, source, kinds, buffers, values, x, y, z) => {
  #|    const layout = layoutFor(kinds);
  #|    let pipeline = pipelines.get(key);
  #|    if (!pipeline) {
  #|      const code = source();
  #|      pipeline = device.createComputePipeline({
  #|        label: key,
  #|        layout: layout.pipeline,
  #|        compute: { module: device.createShaderModule({ code, label: key }), entryPoint: 'main' },
  #|      });
  #|      pipeline.source = code;
  #|      counters.shaders++;
  #|      pipelines.set(key, pipeline);
  #|    } else if (globalThis.tfCheckShaders && pipeline.source !== source()) {
  #|      errors.push(`Two different shaders share the key ${key}`);
  #|    }
  #|    if (profile && profile.names.length % (MAX_TIMES / 2) === 0) {
  #|      flush();
  #|      profile.sets.push(device.createQuerySet({ type: 'timestamp', count: MAX_TIMES }));
  #|    }
  #|    const bytes = Math.max(16, Math.ceil(values.length / 4) * 16);
  #|    if (paramsUsed + bytes > UNIFORM_BYTES) flush();
  #|    const offset = paramsUsed;
  #|    paramsHost.set(new Uint8Array(Int32Array.from(values).buffer), offset);
  #|    paramsUsed = Math.ceil((offset + bytes) / alignment) * alignment;
  #|    const entries = [{ binding: 0, resource: { buffer: params, offset, size: bytes } }];
  #|    buffers.forEach((buffer, i) => {
  #|      pending.add(buffer);
  #|      entries.push({ binding: i + 1, resource: { buffer } });
  #|    });
  #|    const group = device.createBindGroup({ layout: layout.group, entries });
  #|    if (profile) {
  #|      // Times can only be taken between passes.
  #|      endPass();
  #|      const at = profile.names.length % (MAX_TIMES / 2) * 2;
  #|      const querySet = profile.sets.at(-1);
  #|      profile.names.push(key);
  #|      pass = ready().beginComputePass({
  #|        timestampWrites: { querySet, beginningOfPassWriteIndex: at, endOfPassWriteIndex: at + 1 },
  #|      });
  #|    }
  #|    pass ??= ready().beginComputePass();
  #|    pass.setPipeline(pipeline);
  #|    pass.setBindGroup(0, group);
  #|    pass.dispatchWorkgroups(x, y, z);
  #|    counters.jobs++;
  #|    if (++jobs >= BATCH) flush();
  #|  };
  #|  const write = (buffer, data) => {
  #|    // Writes happen before all jobs that are not submitted yet.
  #|    if (pending.has(buffer)) flush();
  #|    device.queue.writeBuffer(buffer, 0, data);
  #|  };
  #|  const read = async (buffer, bytes) => {
  #|    counters.reads++;
  #|    const staging = device.createBuffer({
  #|      size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  #|    });
  #|    endPass();
  #|    ready().copyBufferToBuffer(buffer, 0, staging, 0, bytes);
  #|    flush();
  #|    await staging.mapAsync(GPUMapMode.READ);
  #|    const result = staging.getMappedRange().slice(0);
  #|    staging.destroy();
  #|    return result;
  #|  };
  #|
  #|  // WebGPU has no way to wait for results, but drawing a canvas does. Buffers are
  #|  // copied to canvases as if they were pixels. Transparent pixels lose their color,
  #|  // so one opaque canvas transfers the colors and another one the alpha channel.
  #|  const SIDE = 256;
  #|  let canvases = null;
  #|  const readSync = (buffer, bytes) => {
  #|    if (typeof OffscreenCanvas === 'undefined') {
  #|      throw new Error('This environment can only read GPU data asynchronously');
  #|    }
  #|    counters.blockingReads++;
  #|    canvases ??= {
  #|      host: new OffscreenCanvas(SIDE, SIDE).getContext('2d', { willReadFrequently: true }),
  #|      gpu: ['opaque', 'premultiplied'].map((alphaMode) => {
  #|        const canvas = new OffscreenCanvas(SIDE, SIDE);
  #|        const context = canvas.getContext('webgpu');
  #|        context.configure({
  #|          device, format: 'bgra8unorm', usage: GPUTextureUsage.COPY_DST, alphaMode,
  #|        });
  #|        return { canvas, context };
  #|      }),
  #|    };
  #|    const { host, gpu } = canvases;
  #|    const pixels = bytes / 4;
  #|    const result = new Uint8Array(bytes);
  #|    for (let from = 0; from < pixels;) {
  #|      // As many whole rows as possible, then the rest of a row.
  #|      const left = pixels - from;
  #|      const height = Math.min(SIDE, Math.max(1, Math.floor(left / SIDE)));
  #|      const width = Math.min(SIDE, left);
  #|      gpu.forEach(({ context }) => {
  #|        endPass();
  #|        ready().copyBufferToTexture(
  #|          { buffer, offset: from * 4, bytesPerRow: SIDE * 4 },
  #|          { texture: context.getCurrentTexture() },
  #|          { width, height },
  #|        );
  #|      });
  #|      flush();
  #|      gpu.forEach(({ canvas }, alpha) => {
  #|        host.clearRect(0, 0, width, height);
  #|        host.drawImage(canvas, 0, 0);
  #|        const data = host.getImageData(0, 0, width, height).data;
  #|        for (let k = 0, o = from * 4; k < data.length; k += 4, o += 4) {
  #|          if (alpha) {
  #|            result[o + 3] = data[k + 3];
  #|          } else {
  #|            result[o] = data[k + 2];
  #|            result[o + 1] = data[k + 1];
  #|            result[o + 2] = data[k];
  #|          }
  #|        }
  #|      });
  #|      from += width * height;
  #|    }
  #|    return result.buffer;
  #|  };
  #|
  #|  // Shows packed pixels, with `stride` of them in a row, on a canvas with a 2D context.
  #|  // The pixels go to a canvas of our own first, because a canvas belongs to one kind of
  #|  // context forever, and pages usually want to draw other things as well.
  #|  const drawFormat = navigator.gpu?.getPreferredCanvasFormat?.() ?? 'rgba8unorm';
  #|  let screen = null;
  #|  const frames = [];
  #|  const draw = async (buffer, canvas, width, height, stride) => {
  #|    const most = device.limits.maxTextureDimension2D;
  #|    if (typeof OffscreenCanvas === 'undefined' || width > most || height > most) return false;
  #|    const target = canvas.getContext('2d');
  #|    if (!target) return false;
  #|    if (screen?.canvas.width !== width || screen.canvas.height !== height) {
  #|      screen = new OffscreenCanvas(width, height).getContext('webgpu');
  #|      screen.configure({
  #|        device, format: drawFormat, usage: GPUTextureUsage.COPY_DST, alphaMode: 'premultiplied',
  #|      });
  #|    }
  #|    endPass();
  #|    ready().copyBufferToTexture(
  #|      { buffer, bytesPerRow: stride * 4 }, { texture: screen.getCurrentTexture() }, { width, height },
  #|    );
  #|    flush();
  #|    if (canvas.width !== width || canvas.height !== height) {
  #|      canvas.width = width;
  #|      canvas.height = height;
  #|    }
  #|    target.save();
  #|    target.resetTransform();
  #|    target.globalAlpha = 1;
  #|    // Replaces what was there, also where the picture is transparent.
  #|    target.globalCompositeOperation = 'copy';
  #|    target.filter = 'none';
  #|    target.drawImage(screen.canvas, 0, 0);
  #|    target.restore();
  #|    // Do not get further ahead of the GPU than one picture.
  #|    frames.push(device.queue.onSubmittedWorkDone());
  #|    if (frames.length > 1) await frames.shift();
  #|    return true;
  #|  };
  #|
  #|  const startProfile = () => {
  #|    if (!device.features.has('timestamp-query')) return false;
  #|    flush();
  #|    profile = { names: [], sets: [] };
  #|    return true;
  #|  };
  #|  // The name and duration in milliseconds of every job since `startProfile`.
  #|  const endProfile = async () => {
  #|    const { names, sets } = profile;
  #|    profile = null;
  #|    const times = [];
  #|    for (const set of sets) {
  #|      const bytes = MAX_TIMES * 8;
  #|      const buffer = device.createBuffer({
  #|        size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  #|      });
  #|      endPass();
  #|      ready().resolveQuerySet(set, 0, MAX_TIMES, buffer, 0);
  #|      const stamps = new BigUint64Array(await read(buffer, bytes));
  #|      for (let i = 0; i < MAX_TIMES && times.length < names.length; i += 2) {
  #|        times.push(Math.max(0, Number(stamps[i + 1] - stamps[i]) / 1e6));
  #|      }
  #|      buffer.destroy();
  #|      set.destroy();
  #|    }
  #|    return [names, times];
  #|  };
  #|  const cancelProfile = () => {
  #|    flush();
  #|    profile.sets.forEach((set) => set.destroy());
  #|    profile = null;
  #|  };
  #|  return {
  #|    alloc, release, write, run, read, readSync, draw, blueFirst: drawFormat === 'bgra8unorm', flush, errors, counters, startProfile, endProfile,
  #|    cancelProfile, maxBuffers: device.limits.maxStorageBuffersPerShaderStage,
  #|  };
  #|}

///|
/// A buffer of at least `bytes` bytes with arbitrary contents.
extern "js" fn Gpu::alloc(self : Gpu, bytes : Int32) -> GpuBuffer =
  #|(gpu, bytes) => gpu.alloc(bytes)

///|
/// Makes the buffer available for later allocations. Recorded jobs may still use it.
extern "js" fn Gpu::free(self : Gpu, buffer : GpuBuffer) -> Unit =
  #|(gpu, buffer) => gpu.release(buffer)

///|
extern "js" fn Gpu::write_f32(
  self : Gpu,
  buffer : GpuBuffer,
  data : FixedArray[Float],
) -> Unit =
  #|(gpu, buffer, data) =>
  #|  gpu.write(buffer, data instanceof Float32Array ? data : Float32Array.from(data))

///|
extern "js" fn Gpu::write_i32(
  self : Gpu,
  buffer : GpuBuffer,
  data : FixedArray[Int32],
) -> Unit =
  #|(gpu, buffer, data) =>
  #|  gpu.write(buffer, data instanceof Int32Array ? data : Int32Array.from(data))

///|
/// Booleans take 32 bits on the GPU.
extern "js" fn Gpu::write_bool(
  self : Gpu,
  buffer : GpuBuffer,
  data : FixedArray[Byte],
) -> Unit =
  #|(gpu, buffer, data) => gpu.write(buffer, Int32Array.from(data))

///|
fn Gpu::write(self : Gpu, buffer : GpuBuffer, data : Buffer) -> Unit {
  match data {
    F32(a) => self.write_f32(buffer, a)
    I32(a) => self.write_i32(buffer, a)
    Bool(a) => self.write_bool(buffer, a)
    _ => abort("strings and complex numbers stay on the host")
  }
}

///|
/// Records a job. `kinds` has a letter for every binding: `u`niform parameters, then
/// `r`ead and `w`ritten buffers. `source` is only called for keys not seen before.
extern "js" fn Gpu::run(
  self : Gpu,
  key : String,
  source : () -> String,
  kinds : String,
  buffers : FixedArray[GpuBuffer],
  params : FixedArray[Int32],
  x : Int32,
  y : Int32,
  z : Int32,
) -> Unit =
  #|(gpu, key, source, kinds, buffers, params, x, y, z) =>
  #|  gpu.run(key, source, kinds, buffers, params, x, y, z)

///|
extern "js" fn Gpu::errors(self : Gpu) -> FixedArray[String] =
  #|(gpu) => gpu.errors

///|
extern "js" fn as_f32(data : JsArray) -> FixedArray[Float] =
  #|(data) => new Float32Array(data)

///|
extern "js" fn as_i32(data : JsArray) -> FixedArray[Int32] =
  #|(data) => new Int32Array(data)

///|
extern "js" fn as_bool(data : JsArray) -> FixedArray[Byte] =
  #|(data) => Uint8Array.from(new Int32Array(data))

///|
fn decode(data : JsArray, dtype : DType) -> Buffer {
  match dtype {
    I32 => I32(as_i32(data))
    Bool => Bool(as_bool(data))
    _ => F32(as_f32(data))
  }
}

///|
extern "js" fn Gpu::try_read_sync(
  self : Gpu,
  buffer : GpuBuffer,
  bytes : Int32,
  failed : (String) -> Unit,
) -> JsArray =
  #|(gpu, buffer, bytes, failed) => {
  #|  try {
  #|    return gpu.readSync(buffer, bytes);
  #|  } catch (e) {
  #|    failed(String(e.message ?? e));
  #|    return null;
  #|  }
  #|}

///|
/// Waits for the GPU. This is slow, prefer `read`.
fn Gpu::read_sync(
  self : Gpu,
  buffer : GpuBuffer,
  dtype : DType,
  length : Int32,
) -> Buffer raise TfError {
  let mut problem = None
  let data = self.try_read_sync(buffer, length * 4, e => problem = Some(e))
  if problem is Some(e) {
    raise Unsupported(e)
  }
  decode(data, dtype)
}

///|
extern "js" fn Gpu::read_promise(
  self : Gpu,
  buffer : GpuBuffer,
  bytes : Int32,
) -> @js_async.Promise[JsArray] =
  #|(gpu, buffer, bytes) => gpu.read(buffer, bytes)

///|
async fn Gpu::read(
  self : Gpu,
  buffer : GpuBuffer,
  dtype : DType,
  length : Int32,
) -> Buffer {
  decode(self.read_promise(buffer, length * 4).wait(), dtype)
}

///|
/// How many buffers a shader can use, apart from the parameters.
extern "js" fn Gpu::max_buffers(self : Gpu) -> Int32 =
  #|(gpu) => gpu.maxBuffers

///|
extern "js" fn Gpu::counter(self : Gpu, name : String) -> Double =
  #|(gpu, name) => gpu.counters[name]

///|
extern "js" fn Gpu::start_profile(self : Gpu) -> Bool =
  #|(gpu) => gpu.startProfile()

///|
extern "js" fn Gpu::cancel_profile(self : Gpu) -> Unit =
  #|(gpu) => gpu.cancelProfile()

///|
#external
priv type JsTimes

///|
extern "js" fn Gpu::end_profile(self : Gpu) -> @js_async.Promise[JsTimes] =
  #|(gpu) => gpu.endProfile()

///|
extern "js" fn JsTimes::names(self : JsTimes) -> FixedArray[String] =
  #|(times) => times[0]

///|
extern "js" fn JsTimes::milliseconds(self : JsTimes) -> FixedArray[Double] =
  #|(times) => times[1]

///|
/// The name and duration of all jobs since `start_profile`.
async fn Gpu::times(self : Gpu) -> (FixedArray[String], FixedArray[Double]) {
  let times = self.end_profile().wait()
  (times.names(), times.milliseconds())
}

///|
extern "js" fn Gpu::draw_promise(
  self : Gpu,
  buffer : GpuBuffer,
  canvas : Canvas,
  width : Int32,
  height : Int32,
  stride : Int32,
) -> @js_async.Promise[Bool] =
  #|(gpu, buffer, canvas, width, height, stride) => gpu.draw(buffer, canvas, width, height, stride)

///|
async fn Gpu::draw(
  self : Gpu,
  buffer : GpuBuffer,
  canvas : Canvas,
  width~ : Int32,
  height~ : Int32,
  stride~ : Int32,
) -> Bool {
  self.draw_promise(buffer, canvas, width, height, stride).wait()
}

///|
/// Whether `draw` expects the colors in the order blue, green, red.
extern "js" fn Gpu::blue_first(self : Gpu) -> Bool =
  #|(gpu) => gpu.blueFirst
