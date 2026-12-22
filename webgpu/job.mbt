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
  /// Elements of the output are atomic `u32` values.
  atomics : Bool
}

///|
fn job(
  name : String,
  inputs : Array[(String, Value)],
  params : Array[(String, Param)],
  vec4~ : Bool = false,
  atomics~ : Bool = false,
) -> Job {
  { name, inputs, params, vec4, atomics, }
}

///|
fn Job::key(self : Job, out : DType) -> String {
  let key = StringBuilder()
  key <+ "\{self.name}|\{wgsl_type(out)}"
  if self.vec4 {
    key <+ "|vec4"
  }
  for input in self.inputs {
    key <+ "|\{input.0}:\{wgsl_type(input.1.dtype)}"
  }
  key <+ "|"
  for param in self.params {
    key <+ "\{param.0},"
  }
  key.to_string()
}

///|
fn Job::source(self : Job, out : DType, code : String) -> String {
  let s = StringBuilder()
  s <+ "struct Params {\n"
  for param in self.params {
    let t = if param.1 is Int(_) { "i32" } else { "f32" }
    s <+ "  \{param.0}: \{t},\n"
  }
  if self.params.is_empty() {
    s <+ "  unused: i32,\n"
  }
  s <+ "}\n@group(0) @binding(0) var<uniform> u: Params;\n"
  let element = (dtype : DType) => {
    let t = wgsl_type(dtype)
    if self.vec4 {
      "vec4<\{t}>"
    } else {
      t
    }
  }
  for i, input in self.inputs {
    let t = element(input.1.dtype)
    s <+
      "@group(0) @binding(\{i + 1}) var<storage, read> \{input.0}: array<\{t}>;\n"
  }
  let t = if self.atomics { "atomic<u32>" } else { element(out) }
  s <+
    "@group(0) @binding(\{self.inputs.length() + 1}) var<storage, read_write> r: array<\{t}>;\n"
  s.write_string(PRELUDE)
  s.write_string(code)
  s.to_string()
}

///|
/// Runs the job with an explicit number of workgroups. `code` has to define `main`.
/// `into` is an existing buffer to update instead of returning a new one.
fn WebGpuBackend::submit(
  self : WebGpuBackend,
  job : Job,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
  groups : (Int32, Int32, Int32),
  into? : Value,
) -> Value raise TfError {
  let buffers = job.inputs.map(input => self.on_gpu(input.1))
  let length = size_of(shape)
  let result = match into {
    Some(v) => v
    None => {
      let data = self.add({
        dtype: out,
        length,
        host: None,
        gpu: Some(self.gpu.alloc(length * 4)),
      })
      { dtype: out, shape, data, }
    }
  }
  buffers.push(self.on_gpu(result))
  let params = FixedArray::makei(job.params.length(), i => {
    match job.params[i].1 {
      Int(v) => v
      Num(v) => Float::from_double(v).reinterpret_as_int()
    }
  })
  self.gpu.run(
    job.key(out),
    () => job.source(out, code()),
    "u" + "r".repeat(job.inputs.length()) + "w",
    FixedArray::from_array(buffers),
    params,
    groups.0,
    groups.1,
    groups.2,
  )
  result
}

///|
/// Limit of WebGPU for the number of workgroups in one direction.
const MAX_GROUPS : Int32 = 65535

///|
/// Runs `fn element(i: i32)`, which is part of `code`, for all `0 <= i < count`; by
/// default for every output element.
fn WebGpuBackend::each(
  self : WebGpuBackend,
  job : Job,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
  count? : Int32,
  into? : Value,
) -> Value raise TfError {
  let n = count.unwrap_or(size_of(shape))
  let n = if job.vec4 { (n + 3) / 4 } else { n }
  let groups = (n + 63) / 64
  // Split into several rows if there are too many workgroups for one.
  let rows = (groups + MAX_GROUPS - 1) / MAX_GROUPS
  let row = (groups + rows - 1) / rows
  let job = {
    ..job,
    params: [..job.params, ("invocations", Int(n)), ("row", Int(row * 64))],
  }
  let main =
    #|@compute @workgroup_size(64)
    #|fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    #|  let i = i32(id.y) * u.row + i32(id.x);
    #|  if (i < u.invocations) { element(i); }
    #|}
  self.submit(
    job,
    out,
    shape,
    () => code() + "\n" + main,
    (row, rows, 1),
    into?,
  )
}

///|
/// Uniform parameters `prefix0`, `prefix1`, ...
fn numbered(prefix : String, values : Array[Int32]) -> Array[(String, Param)] {
  values.mapi((i, v) => ("\{prefix}\{i}", Param::Int(v)))
}

///|
/// Code that splits the flat index `i` into coordinates `c0`, `c1`, ... given the
/// output strides `o0`, `o1`, ...
fn coordinates(rank : Int32) -> String {
  let s = StringBuilder()
  s <+ "  var rest = i;\n"
  for d in 0..<rank {
    s <+ "  let c\{d} = rest / u.o\{d}; rest -= c\{d} * u.o\{d};\n"
  }
  s.to_string()
}

///|
/// `c0 * u.s0 + c1 * u.s1 + ...`
fn dot_strides(prefix : String, rank : Int32) -> String {
  if rank == 0 {
    "0"
  } else {
    Array::makei(rank, d => "c\{d} * u.\{prefix}\{d}").join(" + ")
  }
}

///|
/// Joins dimensions that are adjacent in the output and in all inputs, and drops those
/// of size 1. `strides` has the strides of every input. Fewer dimensions need fewer
/// divisions, and fewer different shaders.
fn merge_dims(
  shape : Array[Int32],
  strides : Array[Array[Int32]],
) -> (Array[Int32], Array[Array[Int32]]) {
  let sizes = []
  let merged = strides.map(_ => [])
  for d, n in shape {
    if n == 1 {
      continue
    }
    let last = sizes.length() - 1
    if last >= 0 {
      let mut adjacent = true
      for k, s in strides {
        if merged[k][last] != s[d] * n {
          adjacent = false
        }
      }
      if adjacent {
        sizes[last] *= n
        for k, s in strides {
          merged[k][last] = s[d]
        }
        continue
      }
    }
    sizes.push(n)
    for k, s in strides {
      merged[k].push(s[d])
    }
  }
  (sizes, merged)
}

///|
fn last_dim(shape : Array[Int32]) -> Int32 {
  if shape.is_empty() {
    1
  } else {
    shape[shape.length() - 1]
  }
}
