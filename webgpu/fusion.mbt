// Fusion: element-wise operations and views are not run right away. Their results remember
// how to compute them, and once a result is needed, one shader does everything that leads
// to it. Intermediate results then never reach the memory of the GPU:
//
//     a.mul(b).add(c).relu()    one shader with three inputs instead of three shaders
//
// All numbers of such a plan belong to the same position `i` of the result. What needs
// numbers from other positions, like a matrix product, is a boundary between plans. But
// matrix products and convolutions wait as well, so that their shaders can continue with
// the operations that follow:
//
//     x.conv2d(w).add(b).relu()    one shader, which only stores the end result
//
// Once something is needed, `internal/schedule` decides about all shaders that lead to it
// before the first one runs. `Fused` writes the code of the parts that run together.

///|
/// How a value that has not been computed yet comes about.
priv struct Plan {
  step : Step
  operands : Array[Operand]
}

///|
priv enum Step {
  /// A single number, repeated
  Fill(Double)
  /// Random numbers, which only depend on the seed and the position
  Random(@kernel.Distribution, Int32)
  /// A rearrangement of the operand
  Look
  /// A function of the operands
  Call(Function)
  /// A shader of its own, whose inputs are the operands. They are in memory already.
  Held(Held)
}

///|
/// A shader that has not been started yet.
priv struct Held {
  job : Job
  /// Calls `finish(i, x)` for every element of the result, or every four of them.
  code : () -> String
  groups : (Int32, Int32, Int32)
}

///|
/// Whether the shader stores four elements at once.
fn Held::is_wide(self : Held) -> Bool {
  self.job.vec4 || self.job.wide.contains("r")
}

///|
/// Runs a job for a new tensor, but only when it is needed, see `Held`.
fn WebGpuBackend::hold(
  self : WebGpuBackend,
  job : Job,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
  groups : (Int32, Int32, Int32),
) -> Value raise TfError {
  let operands = []
  let mut kept = 0
  for input in job.inputs {
    let entry = self.entry(input.1.data)
    // Otherwise whole programs would wait until their end.
    self.realize(entry) |> ignore
    entry.owners += 1
    operands.push({ entry, view: None, })
    if !entry.lasting {
      kept += entry.length
    }
  }
  let length = size_of(shape)
  let entry = Entry::new(out, length)
  entry.plan = Some({ step: Held({ job, code, groups, }), operands, })
  let y : Value = { dtype: out, shape, data: self.add(entry), }
  // A small result should not keep large tensors alive.
  if kept > MAX_KEPT && kept / 8 > length {
    self.realize(entry) |> ignore
  }
  y
}

///|
/// Elements that may wait together with a much smaller result.
const MAX_KEPT : Int32 = 262144

///|
/// A function in the language of shaders.
priv struct Function {
  /// Has to determine the code.
  name : String
  /// Additional arguments, `a` and `b`
  numbers : Array[Double]
  /// If the argument is NaN, so is the result, whatever the code does.
  keeps_nan : Bool
  /// Computes the result from `x`, from `a` and `b`, or from `a`, `b` and `c`.
  body : () -> String
}

///|
/// Where a plan takes its numbers from. With a view, the entry is never a plan itself.
priv struct Operand {
  entry : Entry
  view : View?
}

///|
/// Element `(c0, c1, ...)` of `shape` is element `offset + c0 * strides[0] + ...` of the
/// data. Coordinates outside of `bounds` have the value `outside` instead.
priv struct View {
  shape : Array[Int32]
  strides : Array[Int32]
  offset : Int32
  bounds : Array[(Int32, Int32)]
  outside : Double
}

///|
/// Longer plans take too long to compile, and too much is computed twice.
const MAX_STEPS : Int32 = 48

///|
fn View::whole(shape : Array[Int32]) -> View {
  {
    shape,
    strides: @kernel.strides_of(shape),
    offset: 0,
    bounds: shape.map(n => (0, n)),
    outside: 0,
  }
}

///|
/// Whether coordinate `d` never leaves the bounds.
fn View::is_inside(self : View, d : Int32) -> Bool {
  self.bounds[d].0 <= 0 && self.bounds[d].1 >= self.shape[d]
}

///|
/// The same view with as few dimensions as possible.
fn View::merged(self : View) -> View {
  let shape = []
  let strides = []
  let bounds = []
  // Whether the last dimension so far can absorb the next one.
  let mut open = false
  for d, n in self.shape {
    let inside = self.is_inside(d)
    if n == 1 && inside {
      continue
    }
    let last = shape.length() - 1
    if open && inside && strides[last] == self.strides[d] * n {
      shape[last] *= n
      strides[last] = self.strides[d]
      bounds[last] = (0, shape[last])
    } else {
      shape.push(n)
      strides.push(self.strides[d])
      bounds.push(self.bounds[d])
      open = inside
    }
  }
  { ..self, shape, strides, bounds, }
}

///|
/// Whether the view shows all of the `length` elements in their order.
fn View::is_everything(self : View, length : Int32) -> Bool {
  match self.merged() {
    { shape: [], offset: 0, bounds: [], .. } => length == 1
    { shape: [n], strides: [1], offset: 0, bounds: [(0, m)], .. } =>
      n == length && m == n
    _ => false
  }
}

///|
/// The view of `x`, and the data it is about. Views of views are views of the original.
fn WebGpuBackend::view_of(
  self : WebGpuBackend,
  x : Value,
) -> (Entry, View) raise TfError {
  let entry = self.entry(x.data)
  if entry.plan
    is Some({ step: Look, operands: [{ entry: from, view: Some(view), }], }) &&
    view.shape == x.shape {
    return (from, view)
  }
  (entry, View::whole(x.shape))
}

///|
/// A tensor that shows data of another one. It can be the same data, so nothing may be written
/// to it, see `duplicate`.
fn WebGpuBackend::look(
  self : WebGpuBackend,
  dtype : DType,
  shape : Array[Int32],
  from : Entry,
  view : View,
) -> Value raise TfError {
  if view.is_everything(from.length) {
    // For example a transposition that only moves dimensions of size 1
    from.owners += 1
    return { dtype, shape, data: self.add(from), }
  }
  // Plans are only for positions that stay the same.
  if from.plan is Some(_) {
    self.realize(from) |> ignore
  }
  let y = self.plan(dtype, shape, Look, [{ entry: from, view: Some(view), }])
  // A small part should not keep a large tensor alive.
  if from.length / 4 > size_of(shape) {
    self.realize(self.entry(y.data)) |> ignore
  }
  y
}

///|
/// Tells `x` as an operand for results of the given shape, repeating it if necessary.
fn WebGpuBackend::operand(
  self : WebGpuBackend,
  x : Value,
  shape : Array[Int32],
) -> Operand raise TfError {
  let entry = self.entry(x.data)
  if entry.length == size_of(shape) {
    return { entry, view: None, }
  }
  if entry.plan is Some(_) {
    self.realize(entry) |> ignore
  }
  let view = {
    ..View::whole(shape),
    strides: @kernel.broadcast_strides(x.shape, shape),
  }
  { entry, view: Some(view), }
}

///|
/// Remembers how to compute something.
fn WebGpuBackend::plan(
  self : WebGpuBackend,
  dtype : DType,
  shape : Array[Int32],
  step : Step,
  operands : Array[Operand],
) -> Value raise TfError {
  // This counts steps twice if several operands need them. Usually it is few enough anyway.
  let mut steps = operands.fold(init=1, (n, x) => {
    n + (if x.view is None && x.entry.is_pending() { x.entry.steps } else { 1 })
  })
  while steps > MAX_STEPS {
    self.stamp += 1
    steps = operands.fold(init=1, (n, x) => n + self.steps(x))
    guard steps > MAX_STEPS && self.realize_largest(operands) else { break }
  }
  for x in operands {
    x.entry.owners += 1
  }
  let entry = Entry::new(dtype, size_of(shape))
  entry.plan = Some({ step, operands, })
  entry.steps = steps
  { dtype, shape, data: self.add(entry), }
}

///|
/// Computes the largest part of a plan, so that the rest gets smaller. Returns `false` if
/// all parts are in memory already.
fn WebGpuBackend::realize_largest(
  self : WebGpuBackend,
  operands : Array[Operand],
) -> Bool raise TfError {
  let mut largest = None
  let mut most = 0
  for x in operands {
    self.stamp += 1
    let steps = self.steps(x)
    if x.entry.is_pending() && steps > most {
      most = steps
      largest = Some(x.entry)
    }
  }
  guard largest is Some(entry) else { return false }
  self.realize(entry) |> ignore
  true
}

///|
/// A number that every element of a tensor has, if it is known to the host.
fn Entry::constant(self : Entry) -> Double? {
  match self {
    { plan: Some({ step: Fill(value), .. }), .. } => Some(value)
    { length: 1, host: Some(buffer), .. } =>
      match buffer {
        F32(a) => Some(a[0].to_double())
        I32(a) => Some(a[0].to_double())
        Bool(a) => Some(a[0].to_int().to_double())
        _ => None
      }
    _ => None
  }
}

///|
/// The number that the operand consists of, if it is known to the host.
fn Operand::constant(self : Operand) -> Double? {
  if self.view is Some(view) {
    for d in 0..<view.shape.length() {
      // There is another number outside.
      guard view.is_inside(d) else { return None }
    }
  }
  self.entry.constant()
}

///|
fn Entry::is_pending(self : Entry) -> Bool {
  self.plan is Some(_) && self.gpu is None
}

///|
/// How many steps an operand adds to a plan, not counting what was visited since the last
/// stamp.
fn WebGpuBackend::steps(self : WebGpuBackend, x : Operand) -> Int32 {
  let entry = x.entry
  if x.constant() is Some(_) {
    return 0
  }
  if x.view is Some(_) {
    return 1
  }
  if entry.visited == self.stamp {
    return 0
  }
  entry.visited = self.stamp
  guard entry.is_pending() && entry.plan is Some(plan) else { return 0 }
  if plan.step is Held(_) {
    return 1
  }
  plan.operands.fold(init=1, (n, y) => n + self.steps(y))
}

///|
/// Part of a fused shader. Numbers refer to earlier terms.
priv enum Term {
  Constant(Double, DType)
  Random(@kernel.Distribution, Int32)
  /// Element `i` of a binding
  Read(Int32)
  /// The result of the shader that these plans are a part of
  Given
  /// Another element of a binding
  Lookup(Int32, View, DType)
  /// A function, the type of its result, and its arguments
  Apply(Function, DType, Array[Int32])
}

///|
priv struct Binding {
  entry : Entry
  /// Bound as an array of `vec4`
  wide : Bool
}

///|
/// The code for the parts of a shader that come from plans.
priv struct Fused {
  /// The shader handles four elements at once.
  wide : Bool
  terms : Array[Term]
  bindings : Array[Binding]
  /// The term of the last part, which the shader is for
  result : Int32
}

///|
/// What a dispatch computes, apart from its heavy node.
fn Fused::new(
  dispatch : @schedule.Dispatch,
  entries : Array[Entry],
) -> (Fused, FixedArray[Int32]) {
  let { wide, .. } = dispatch
  let terms = []
  // The terms of nodes, or -1
  let known = FixedArray::make(entries.length(), -1)
  let push = (term : Term) => {
    terms.push(term)
    terms.length() - 1
  }
  let binding = (node : Int32, wide : Bool) => {
    for i, b in dispatch.bindings {
      if b.node == node && b.wide == wide {
        return i
      }
    }
    abort("nothing is bound for an operand")
  }
  let operand = (x : Operand) => {
    let { entry, view, } = x
    if x.constant() is Some(value) {
      return push(Constant(value, entry.dtype))
    }
    let node = entry.position
    if view is Some(view) {
      return push(Lookup(binding(node, false), view.merged(), entry.dtype))
    }
    if known[node] >= 0 {
      return known[node]
    }
    let term = push(
      if dispatch.heavy == Some(node) {
        Given
      } else {
        Read(binding(node, wide))
      },
    )
    known[node] = term
    term
  }
  let mut result = 0
  for node in dispatch.parts {
    let entry = entries[node]
    guard entry.plan is Some({ step, operands, }) else {
      abort("a part without a plan")
    }
    let arguments = operands.map(operand)
    result = match step {
      Fill(value) => push(Constant(value, entry.dtype))
      Random(distribution, seed) => push(Random(distribution, seed))
      Look => arguments[0]
      Call(f) => push(Apply(f, entry.dtype, arguments))
      Held(_) => abort("a heavy shader is not a part")
    }
    known[node] = result
  }
  // What the shader continues may be a result itself.
  if dispatch.heavy is Some(node) && known[node] < 0 {
    known[node] = push(Given)
  }
  let bindings = dispatch.bindings.map(b => Binding::{
    entry: entries[b.node],
    wide: b.wide,
  })
  ({ wide, terms, bindings, result, }, known)
}

///|
fn number_param(value : Double, dtype : DType) -> Param {
  if dtype == F32 {
    Num(value)
  } else {
    Int(value.to_int())
  }
}

///|
/// Whether four adjacent elements only differ in the last coordinate.
fn View::in_fours(self : View) -> Bool {
  let n = self.shape.length()
  n > 0 && self.shape[n - 1] % 4 == 0
}

///|
fn Fused::params(self : Fused) -> Array[(String, Param)] {
  let r : Array[(String, Param)] = []
  for t, term in self.terms {
    match term {
      Constant(value, dtype) => r.push(("t\{t}", number_param(value, dtype)))
      Random(distribution, seed) => {
        let (a, b) = match distribution {
          Uniform(from, to) => (from, to - from)
          Normal(mean, std_dev) => (mean, std_dev)
        }
        r.push(("t\{t}_seed", Int(seed)))
        r.push(("t\{t}_a", Num(a)))
        r.push(("t\{t}_b", Num(b)))
      }
      Read(_) | Given => ()
      Lookup(_, view, dtype) => {
        let strides = @kernel.strides_of(view.shape)
        r.push(("t\{t}_offset", Int(view.offset)))
        let mut bounded = false
        for d in 0..<view.shape.length() {
          r.push(("t\{t}_o\{d}", Int(strides[d])))
          r.push(("t\{t}_s\{d}", Int(view.strides[d])))
          if !view.is_inside(d) {
            r.push(("t\{t}_from\{d}", Int(view.bounds[d].0)))
            r.push(("t\{t}_to\{d}", Int(view.bounds[d].1)))
            bounded = true
          }
        }
        if bounded {
          r.push(("t\{t}_outside", number_param(view.outside, dtype)))
        }
      }
      Apply(f, _, _) =>
        for k, value in f.numbers {
          r.push(("t\{t}_\{k}", Num(value)))
        }
    }
  }
  r
}

///|
/// Describes the code, without sizes and numbers.
fn Fused::key(self : Fused) -> String {
  let key = StringBuilder()
  key.write_string(if self.wide { "fused4" } else { "fused1" })
  for b in self.bindings {
    key.write_string(if b.entry.dtype == F32 { "," } else { ",i" })
  }
  for term in self.terms {
    key.write_char('|')
    match term {
      Constant(_, dtype) =>
        key.write_string(if dtype == F32 { "f32" } else { "i32" })
      Random(Uniform(_, _), _) => key.write_string("uniform")
      Random(Normal(_, _), _) => key.write_string("normal")
      Given => key.write_string("given")
      Read(binding) => {
        key.write_char('x')
        key.write_string(binding.to_string())
      }
      Lookup(binding, view, _) => {
        key.write_string(if view.in_fours() { "looks" } else { "look" })
        key.write_string(binding.to_string())
        key.write_char('.')
        for d in 0..<view.shape.length() {
          key.write_char(if view.is_inside(d) { 'a' } else { 'b' })
        }
      }
      Apply(f, _, arguments) => {
        key.write_string(f.name)
        for a in arguments {
          key.write_char('.')
          key.write_string(a.to_string())
        }
      }
    }
  }
  key.to_string()
}

///|
/// Declares aliases for scalars or vectors, so that the same code works on both.
fn aliases(wide : Bool) -> String {
  let wrap = (t : String) => if wide { "vec4<\{t}>" } else { t }
  (
    $|alias F = \{wrap("f32")};
    $|alias I = \{wrap("i32")};
    $|alias U = \{wrap("u32")};
    $|alias B = \{wrap("bool")};
    $|fn nans(x: F) -> B { return (bitcast<U>(x) & U(0x7fffffffu)) > U(0x7f800000u); }
    $|fn infs(x: F) -> B { return (bitcast<U>(x) & U(0x7fffffffu)) == U(0x7f800000u); }
    $|
  )
}

///|
/// A function that reads through a view: `look3` for term 3.
fn Fused::lookup_code(
  self : Fused,
  t : Int32,
  binding : Int32,
  view : View,
  dtype : DType,
) -> String {
  let rank = view.shape.length()
  let element = wgsl_type(dtype)
  let s = StringBuilder()
  let all = d => "c\{d} * u.t\{t}_s\{d}"
  let outside = d => "c\{d} < u.t\{t}_from\{d} || c\{d} >= u.t\{t}_to\{d}"
  let bounded = d => !view.is_inside(d)
  let split = () => {
    s <+ "  var rest = i;\n"
    for d in 0..<rank {
      s <+
        "  let c\{d} = rest / u.t\{t}_o\{d}; rest -= c\{d} * u.t\{t}_o\{d};\n"
    }
  }
  if self.wide && view.in_fours() {
    let last = rank - 1
    s <+ "fn look\{t}(four: i32) -> vec4<\{element}> {\n  let i = four * 4;\n"
    split()
    for d in 0..<last {
      if bounded(d) {
        s <+
          "  if (\{outside(d)}) { return vec4<\{element}>(u.t\{t}_outside); }\n"
      }
    }
    let base = ["u.t\{t}_offset", ..Array::makei(rank, all)].join(" + ")
    s <+
      "  let at = vec4<i32>(\{base}) + vec4<i32>(0, 1, 2, 3) * u.t\{t}_s\{last};\n"
    let value = "vec4<\{element}>(b\{binding}[at.x], b\{binding}[at.y], b\{binding}[at.z], b\{binding}[at.w])"
    if bounded(last) {
      s <+ "  let c = vec4<i32>(c\{last}) + vec4<i32>(0, 1, 2, 3);\n"
      s <+
        "  let inside = (c >= vec4<i32>(u.t\{t}_from\{last})) & (c < vec4<i32>(u.t\{t}_to\{last}));\n"
      s <+
        "  return select(vec4<\{element}>(u.t\{t}_outside), \{value}, inside);\n}\n"
    } else {
      s <+ "  return \{value};\n}\n"
    }
    return s.to_string()
  }
  let one = if self.wide { "one\{t}" } else { "look\{t}" }
  s <+ "fn \{one}(i: i32) -> \{element} {\n"
  split()
  for d in 0..<rank {
    if bounded(d) {
      s <+ "  if (\{outside(d)}) { return u.t\{t}_outside; }\n"
    }
  }
  let at = ["u.t\{t}_offset", ..Array::makei(rank, all)].join(" + ")
  s <+ "  return b\{binding}[\{at}];\n}\n"
  if self.wide {
    s <+ "fn look\{t}(i: i32) -> vec4<\{element}> {\n"
    s <+
      "  return vec4<\{element}>(one\{t}(i * 4), one\{t}(i * 4 + 1), one\{t}(i * 4 + 2), one\{t}(i * 4 + 3));\n}\n"
  }
  s.to_string()
}

///|
/// The generator is PCG3D from "Hash Functions for GPU Rendering" by Jarzynski and Olano,
/// which turns a position and a seed into bits without any state.
const RANDOM_FUNCTIONS : String =
  #|var<private> bits_x: U;
  #|var<private> bits_y: U;
  #|fn random_bits(i: i32, seed: i32) {
  #|  var x = positions(i) * U(1664525u) + U(1013904223u);
  #|  var y = U(bitcast<u32>(seed)) * U(1664525u) + U(1013904223u);
  #|  var z = U(1013904223u);
  #|  x += y * z; y += z * x; z += x * y;
  #|  x ^= x >> U(16u); y ^= y >> U(16u); z ^= z >> U(16u);
  #|  x += y * z; y += z * x;
  #|  bits_x = x;
  #|  bits_y = y;
  #|}
  #|fn uniform_(i: i32, seed: i32) -> F {
  #|  random_bits(i, seed);
  #|  return F(bits_x >> U(8u)) / F(16777216);
  #|}
  #|// The method of Box and Muller
  #|fn normal_(i: i32, seed: i32) -> F {
  #|  random_bits(i, seed);
  #|  let distance = sqrt(F(-2) * log(F(1) - F(bits_x >> U(8u)) / F(16777216)));
  #|  let angle = F(bits_y >> U(8u)) / F(16777216) * F(6.2831853) - F(3.1415927);
  #|  return distance * cos(angle);
  #|}
  #|

///|
/// Declares functions, and `fn compute(i: i32)`, which assigns the variables `v0`, `v1`,
/// ... for all terms.
fn Fused::code(self : Fused) -> String {
  let s = StringBuilder()
  s.write_string(aliases(self.wide))
  s.write_string(FLOAT_FUNCTIONS)
  let letter = (dtype : DType) => if dtype == F32 { "F" } else { "I" }
  let types = []
  let mut random = false
  let known : Set[String] = Set([])
  let main = StringBuilder()
  for t, term in self.terms {
    let (dtype, value) : (DType, String) = match term {
      Constant(_, dtype) => (dtype, "\{letter(dtype)}(u.t\{t})")
      Random(distribution, _) => {
        random = true
        let name = if distribution is Uniform(_, _) {
          "uniform_"
        } else {
          "normal_"
        }
        (F32, "F(u.t\{t}_a) + \{name}(i, u.t\{t}_seed) * F(u.t\{t}_b)")
      }
      Given => {
        s.write_string("var<private> given: F;\n")
        (F32, "given")
      }
      Read(binding) => (self.bindings[binding].entry.dtype, "b\{binding}[i]")
      Lookup(binding, view, dtype) => {
        s.write_string(self.lookup_code(t, binding, view, dtype))
        (dtype, "look\{t}(i)")
      }
      Apply(f, dtype, arguments) => {
        let { name, numbers, .. } = f
        if !known.contains(name) {
          known.insert(name)
          let names = if arguments.length() == 1 {
            ["x"]
          } else {
            ["a", "b", "c"]
          }
          let parameters = [
            ..arguments.mapi((k, a) => "\{names[k]}: \{letter(types[a])}"),
            ..numbers.mapi((k, _) => "\{["a", "b"][k]}: F"),
          ].join(", ")
          s <+
            "fn \{name}(\{parameters}) -> \{letter(dtype)} {\n\{(f.body)()}\n}\n"
        }
        let values = [
          ..arguments.map(a => "v\{a}"),
          ..numbers.mapi((k, _) => "F(u.t\{t}_\{k})"),
        ].join(", ")
        let y = "\{name}(\{values})"
        if f.keeps_nan {
          let x = "v\{arguments[0]}"
          (dtype, "select(\{y}, \{x}, nans(\{x}))")
        } else {
          (dtype, y)
        }
      }
    }
    types.push(dtype)
    s <+ "var<private> v\{t}: \{letter(dtype)};\n"
    main <+ "  v\{t} = \{value};\n"
  }
  if random {
    s.write_string(RANDOM_FUNCTIONS)
    let positions = if self.wide {
      "U(u32(i) * 4u) + U(0u, 1u, 2u, 3u)"
    } else {
      "u32(i)"
    }
    s <+ "fn positions(i: i32) -> U { return \{positions}; }\n"
  }
  s <+ "fn compute(i: i32) {\n\{main.to_string()}}\n"
  s.to_string()
}

///|
/// The memory of something that has been computed, after copying it to the GPU if
/// necessary.
fn WebGpuBackend::memory(self : WebGpuBackend, entry : Entry) -> GpuBuffer {
  if entry.gpu is Some(buffer) {
    return buffer
  }
  guard entry.host is Some(host) else { abort("not computed yet") }
  let buffer = self.gpu.alloc(entry.length * 4)
  self.gpu.write(buffer, host)
  entry.gpu = Some(buffer)
  buffer
}

///|
/// Computes the entry if necessary, and returns its memory on the GPU.
fn WebGpuBackend::realize(
  self : WebGpuBackend,
  entry : Entry,
) -> GpuBuffer raise TfError {
  if entry.gpu is None && entry.host is None {
    let (dispatches, entries) = self.schedule(entry, inline=false)
    for dispatch in dispatches {
      self.run(dispatch, entries)
    }
  }
  self.memory(entry)
}

///|
/// Decides about all shaders that lead to an entry. The dispatches refer to positions in
/// the array of entries.
fn WebGpuBackend::schedule(
  self : WebGpuBackend,
  entry : Entry,
  inline~ : Bool,
) -> (Array[@schedule.Dispatch], Array[Entry]) {
  self.stamp += 1
  let nodes = []
  let entries = []
  let target = self.describe(entry, nodes, entries)
  let { dispatches, repeated, } = @schedule.schedule(
    nodes,
    target,
    max_buffers=self.max_buffers,
    inline~,
  )
  repeated.each(x => entries[x].fused = true)
  (dispatches, entries)
}

///|
/// Adds nodes for the entry and everything it needs, and returns its position. Constants
/// are not nodes, because shaders get them as parameters.
fn WebGpuBackend::describe(
  self : WebGpuBackend,
  entry : Entry,
  nodes : Array[@schedule.Node],
  entries : Array[Entry],
) -> Int32 {
  if entry.visited == self.stamp {
    return entry.position
  }
  let operands = []
  let kind : @schedule.Kind = match entry {
    { gpu: None, host: None, plan: Some(plan), .. } => {
      let held = plan.step is Held(_)
      for x in plan.operands {
        if held || x.constant() is None {
          let node = self.describe(x.entry, nodes, entries)
          operands.push(@schedule.Operand::{
            node,
            moved: held || x.view is Some(_),
          })
        }
      }
      if plan.step is Held(held) {
        Heavy(wide=held.is_wide())
      } else {
        Element
      }
    }
    _ => Stored
  }
  entry.visited = self.stamp
  entry.position = nodes.length()
  nodes.push({
    kind,
    operands,
    owners: entry.owners,
    keep: entry.lasting || entry.fused,
  })
  entries.push(entry)
  entry.position
}

///|
/// Runs a shader of a schedule.
fn WebGpuBackend::run(
  self : WebGpuBackend,
  dispatch : @schedule.Dispatch,
  entries : Array[Entry],
) -> Unit raise TfError {
  let outputs = dispatch.outputs.map(x => entries[x])
  // Without any parts, a heavy shader only stores its own result.
  let fused = if dispatch.parts.is_empty() {
    None
  } else {
    let (fused, terms) = Fused::new(dispatch, entries)
    Some((fused, dispatch.outputs.map(x => terms[x])))
  }
  for y in outputs {
    y.gpu = Some(self.gpu.alloc(y.length * 4))
  }
  if dispatch.heavy is Some(x) {
    guard entries[x].plan is Some({ step: Held(held), operands, }) else {
      abort("not a heavy shader")
    }
    self.start(held, operands.map(x => x.entry), fused, outputs)
  } else {
    guard fused is Some((fused, terms)) else { abort("nothing to compute") }
    self.compute(fused, terms, outputs)
  }
  outputs.each(y => self.forget_plan(y))
}

///|
/// Tells apart what the same terms are stored as.
fn output_names(outputs : Array[Entry], terms : Array[Int32]) -> String {
  outputs
  .mapi((k, y) => "\{if y.dtype == F32 { "f" } else { "i" }}\{terms[k]}")
  .join(".")
}

///|
/// Stores the terms.
fn output_code(terms : Array[Int32]) -> String {
  terms
  .mapi((k, t) => "  r\{if k == 0 { "" } else { k.to_string() }}[i] = v\{t};\n")
  .join("")
}

///|
/// Runs a shader that waited, together with the plans that use its result.
fn WebGpuBackend::start(
  self : WebGpuBackend,
  held : Held,
  inputs : Array[Entry],
  fused : (Fused, Array[Int32])?,
  outputs : Array[Entry],
) -> Unit raise TfError {
  let (job, finish) = match fused {
    None => (held.job, "  r[i] = x;\n")
    Some((fused, terms)) =>
      (
        {
          ..held.job,
          name: "\{held.job.name}+\{output_names(outputs, terms)}",
          fused: Some(fused),
          more_outputs: outputs[1:].to_owned(),
        },
        "  given = x;\n  compute(i);\n" + output_code(terms),
      )
  }
  let t = if held.is_wide() { "vec4<f32>" } else { "f32" }
  self.submit_to(
    job,
    outputs[0],
    () => "\{(held.code)()}fn finish(i: i32, x: \{t}) {\n\{finish}}\n",
    held.groups,
    inputs~,
  )
}

///|
/// Runs a shader that only consists of plans.
fn WebGpuBackend::compute(
  self : WebGpuBackend,
  fused : Fused,
  terms : Array[Int32],
  outputs : Array[Entry],
) -> Unit raise TfError {
  let j = {
    ..job(output_names(outputs, terms), [], [], vec4=true),
    fused: Some(fused),
    more_outputs: outputs[1:].to_owned(),
  }
  self.each_of(j, outputs[0], outputs[0].length, () => {
    "fn element(i: i32) {\n  compute(i);\n\{output_code(terms)}}"
  })
}

///|
/// The plan is not needed any more, nor are its operands because of it.
fn WebGpuBackend::forget_plan(self : WebGpuBackend, entry : Entry) -> Unit {
  if entry.plan is Some(plan) {
    entry.plan = None
    for x in plan.operands {
      self.release(x.entry)
    }
  }
}

///|
/// One owner less. The last one frees the memory.
fn WebGpuBackend::release(self : WebGpuBackend, entry : Entry) -> Unit {
  entry.owners -= 1
  if entry.owners == 0 {
    if entry.gpu is Some(buffer) {
      self.gpu.free(buffer)
      entry.gpu = None
    }
    self.forget_plan(entry)
  }
}

///|
/// Takes part in the computation of another shader, which calls `compute(i)` to get the
/// elements of `x`. Returns `None` if `x` is in memory, or should better be.
fn WebGpuBackend::inline(
  self : WebGpuBackend,
  x : Value,
) -> Fused? raise TfError {
  let entry = self.entry(x.data)
  guard entry.is_pending() && !entry.fused else { return None }
  if entry.plan is Some({ step: Held(_), .. }) {
    return None
  }
  let (dispatches, entries) = self.schedule(entry, inline=true)
  let own = dispatches.length() - 1
  for dispatch in dispatches[:own] {
    self.run(dispatch, entries)
  }
  Some(Fused::new(dispatches[own], entries).0)
}
