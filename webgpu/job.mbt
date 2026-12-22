// Building blocks for compute shaders.

///|
/// A uniform parameter of a shader, available as `u.name`. Passing shapes this way
/// allows to use a compiled shader for tensors of any size.
priv enum Param {
  Int(Int32)
  Num(Double)
}

///|
/// WGSL type of the elements of a tensor. Booleans are integers.
fn wgsl_type(dtype : DType) -> String {
  match dtype {
    F32 => "f32"
    _ => "i32"
  }
}

///|
/// Functions most shaders need. The compiler may assume that there are no NaNs, so they
/// must be recognized by their bits.
const PRELUDE : String =
  #|var<private> infinity_bits: u32 = 0x7f800000u;
  #|var<private> nan_bits: u32 = 0x7fc00000u;
  #|fn infinity() -> f32 { return bitcast<f32>(infinity_bits); }
  #|fn nan() -> f32 { return bitcast<f32>(nan_bits); }
  #|fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
  #|fn is_inf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
  #|

///|
/// Everything that identifies a shader, and the data to run it on.
priv struct Job {
  /// Must be different for different code. Types and parameter names are added to it.
  name : String
  inputs : Array[(String, Value)]
  params : Array[(String, Param)]
  /// Inputs and outputs are bound as arrays of `vec4`.
  vec4 : Bool
  /// The names of single inputs or outputs that are bound this way
  wide : Array[String]
  /// Elements of the output are atomic `u32` values.
  atomics : Bool
  /// Plans to compute on the way, which bring their own inputs and parameters
  fused : Fused?
  /// Available as `r1`, `r2`, ...
  more_outputs : Array[Entry]
}

///|
fn job(
  name : String,
  inputs : Array[(String, Value)],
  params : Array[(String, Param)],
  vec4~ : Bool = false,
  atomics~ : Bool = false,
) -> Job {
  {
    name,
    inputs,
    params,
    vec4,
    wide: [],
    atomics,
    fused: None,
    more_outputs: [],
  }
}

///|
fn Job::key(self : Job, out : DType) -> String {
  let key = StringBuilder()
  key <+ "\{self.name}|\{wgsl_type(out)}"
  if self.vec4 {
    key <+ "|vec4"
  }
  for name in self.wide {
    key <+ "|wide \{name}"
  }
  for input in self.inputs {
    key <+ "|\{input.0}:\{wgsl_type(input.1.dtype)}"
  }
  key <+ "|"
  for param in self.params {
    key <+ "\{param.0},"
  }
  if self.fused is Some(fused) {
    key.write_string(fused.key())
  }
  key.to_string()
}

///|
fn Job::all_params(self : Job) -> Array[(String, Param)] {
  match self.fused {
    Some(fused) => [..self.params, ..fused.params()]
    None => self.params
  }
}

///|
fn Job::source(self : Job, out : DType, code : String) -> String {
  let s = StringBuilder()
  s <+ "struct Params {\n"
  let params = self.all_params()
  for param in params {
    let t = if param.1 is Int(_) { "i32" } else { "f32" }
    s <+ "  \{param.0}: \{t},\n"
  }
  if params.is_empty() {
    s <+ "  unused: i32,\n"
  }
  s <+ "}\n@group(0) @binding(0) var<uniform> u: Params;\n"
  let element = (name : String, dtype : DType) => {
    let t = wgsl_type(dtype)
    if self.vec4 || self.wide.contains(name) {
      "vec4<\{t}>"
    } else {
      t
    }
  }
  let mut next = 1
  let bind = (access : String, name : String, t : String) => {
    s <+
      "@group(0) @binding(\{next}) var<storage, \{access}> \{name}: array<\{t}>;\n"
    next += 1
  }
  for input in self.inputs {
    bind("read", input.0, element(input.0, input.1.dtype))
  }
  if self.fused is Some(fused) {
    for i, b in fused.bindings {
      let t = wgsl_type(b.entry.dtype)
      bind("read", "b\{i}", if b.wide { "vec4<\{t}>" } else { t })
    }
  }
  bind(
    "read_write",
    "r",
    if self.atomics {
      "atomic<u32>"
    } else {
      element("r", out)
    },
  )
  for i, y in self.more_outputs {
    bind("read_write", "r\{i + 1}", element("r", y.dtype))
  }
  s.write_string(PRELUDE)
  if self.fused is Some(fused) {
    s.write_string(fused.code())
  }
  s.write_string(code)
  s.to_string()
}

///|
/// Runs the job with an explicit number of workgroups. `code` has to define `main`. The
/// result goes to `out`, which must have memory on the GPU. `inputs` are the entries of the
/// inputs, whose tensors may be gone.
fn WebGpuBackend::submit_to(
  self : WebGpuBackend,
  job : Job,
  out : Entry,
  code : () -> String,
  groups : (Int32, Int32, Int32),
  inputs? : Array[Entry],
) -> Unit raise TfError {
  let buffers = match inputs {
    Some(entries) => entries.map(entry => self.realize(entry))
    None => job.inputs.map(input => self.on_gpu(input.1))
  }
  if job.fused is Some(fused) {
    for b in fused.bindings {
      buffers.push(self.realize(b.entry))
    }
  }
  let inputs = buffers.length()
  buffers.push(out.gpu.unwrap())
  for y in job.more_outputs {
    buffers.push(y.gpu.unwrap())
  }
  let params = job.all_params()
  let params = FixedArray::makei(params.length(), i => {
    match params[i].1 {
      Int(v) => v
      Num(v) => Float::from_double(v).reinterpret_as_int()
    }
  })
  self.gpu.run(
    job.key(out.dtype),
    () => job.source(out.dtype, code()),
    "u" + "r".repeat(inputs) + "w".repeat(buffers.length() - inputs),
    FixedArray::from_array(buffers),
    params,
    groups.0,
    groups.1,
    groups.2,
  )
}

///|
/// A tensor with memory for its elements.
fn WebGpuBackend::output(
  self : WebGpuBackend,
  dtype : DType,
  shape : Array[Int32],
) -> Value {
  let length = size_of(shape)
  let gpu = self.gpu.alloc(length * 4)
  { dtype, shape, data: self.add(Entry::new(dtype, length, gpu~)), }
}

///|
/// Limit of WebGPU for the number of workgroups in one direction.
const MAX_GROUPS : Int32 = 65535

///|
/// Runs `fn element(i: i32)`, which is part of `code`, for all `0 <= i < count`; by
/// default for every output element. `into` is a tensor to update instead of making a
/// new one.
fn WebGpuBackend::each(
  self : WebGpuBackend,
  job : Job,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
  count? : Int32,
  into? : Value,
) -> Value raise TfError {
  let result = match into {
    Some(v) => {
      self.on_gpu(v) |> ignore
      v
    }
    None => self.output(out, shape)
  }
  let count = count.unwrap_or(size_of(shape))
  self.each_of(job, self.entry(result.data), count, code)
  result
}

///|
fn WebGpuBackend::each_of(
  self : WebGpuBackend,
  job : Job,
  out : Entry,
  count : Int32,
  code : () -> String,
) -> Unit raise TfError {
  let (job, groups) = job.for_each(count)
  self.submit_to(job, out, () => code() + "\n" + EACH, groups)
}

///|
/// Like `each`, but waits until the result is needed. `code` has to call `finish(i, x)`
/// instead of writing to `r`.
fn WebGpuBackend::hold_each(
  self : WebGpuBackend,
  job : Job,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
) -> Value raise TfError {
  let (job, groups) = job.for_each(size_of(shape))
  self.hold(job, out, shape, () => code() + "\n" + EACH, groups)
}

///|
const EACH : String =
  #|@compute @workgroup_size(64)
  #|fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  #|  let i = i32(id.y) * u.row + i32(id.x);
  #|  if (i < u.invocations) { element(i); }
  #|}
  #|

///|
/// The parameters and workgroups for `EACH`.
fn Job::for_each(self : Job, count : Int32) -> (Job, (Int32, Int32, Int32)) {
  let n = if self.vec4 { (count + 3) / 4 } else { count }
  let groups = (n + 63) / 64
  // Split into several rows if there are too many workgroups for one.
  let rows = (groups + MAX_GROUPS - 1) / MAX_GROUPS
  let row = (groups + rows - 1) / rows
  let job = {
    ..self,
    params: [..self.params, ("invocations", Int(n)), ("row", Int(row * 64))],
  }
  (job, (row, rows, 1))
}

///|
/// Uniform parameters `prefix0`, `prefix1`, ...
fn numbered(prefix : String, values : Array[Int32]) -> Array[(String, Param)] {
  values.mapi((i, v) => ("\{prefix}\{i}", Param::Int(v)))
}

///|
fn last_dim(shape : Array[Int32]) -> Int32 {
  if shape.is_empty() {
    1
  } else {
    shape[shape.length() - 1]
  }
}
