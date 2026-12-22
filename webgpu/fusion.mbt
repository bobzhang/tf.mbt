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
/// A tensor that shows data of another one.
fn WebGpuBackend::look(
  self : WebGpuBackend,
  dtype : DType,
  shape : Array[Int32],
  from : Entry,
  view : View,
) -> Value raise TfError {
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
  while true {
    self.stamp += 1
    let size = operands.fold(init=PlanSize::{ steps: 1, buffers: 1, }, (a, x) => {
      a + self.measure(x)
    })
    if size.steps <= MAX_STEPS && size.buffers <= self.max_buffers {
      break
    }
    guard self.realize_largest(operands) else { break }
  }
  for x in operands {
    x.entry.owners += 1
  }
  let entry = Entry::new(dtype, size_of(shape))
  entry.plan = Some({ step, operands, })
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
    let { steps, .. } = self.measure(x)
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
priv struct PlanSize {
  steps : Int32
  buffers : Int32
}

///|
impl Add for PlanSize with fn add(a, b) {
  { steps: a.steps + b.steps, buffers: a.buffers + b.buffers, }
}

///|
/// What an operand adds to a plan, not counting what was visited since the last stamp.
fn WebGpuBackend::measure(self : WebGpuBackend, x : Operand) -> PlanSize {
  let entry = x.entry
  if x.constant() is Some(_) {
    return { steps: 0, buffers: 0, }
  }
  // The same buffer is bound once for access in order, and once for any other.
  if x.view is Some(_) {
    let seen = entry.viewed == self.stamp
    entry.viewed = self.stamp
    return { steps: 1, buffers: if seen { 0 } else { 1 }, }
  }
  if entry.visited == self.stamp {
    return { steps: 0, buffers: 0, }
  }
  entry.visited = self.stamp
  guard entry.gpu is None && entry.plan is Some(plan) else {
    return { steps: 0, buffers: 1, }
  }
  if plan.step is Held(_) {
    return { steps: 1, buffers: plan.operands.length(), }
  }
  plan.operands.fold(init={ steps: 1, buffers: 0, }, (a, y) => {
    a + self.measure(y)
  })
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
/// Everything that is necessary to compute one or more plans in one shader.
priv struct Fused {
  /// The shader handles four elements at once.
  wide : Bool
  terms : Array[Term]
  bindings : Array[Binding]
  /// The plans that take part, with their terms
  planned : Array[(Entry, Int32)]
  /// Whether these plans may be a part of a shader that waits
  joins : Bool
  /// That shader, with the term of its result
  mut held : (Entry, Held, Int32)?
}

///|
/// `at` gives the number of the term for the entry.
fn WebGpuBackend::fuse(
  self : WebGpuBackend,
  entry : Entry,
  wide~ : Bool,
  joins~ : Bool = false,
) -> Fused {
  self.stamp += 1
  let fused = { wide, terms: [], bindings: [], planned: [], joins, held: None, }
  fused.visit(self.stamp, { entry, view: None, }) |> ignore
  fused
}

///|
fn Fused::bind(self : Fused, entry : Entry, wide : Bool) -> Int32 {
  for i, b in self.bindings {
    if physical_equal(b.entry, entry) && b.wide == wide {
      return i
    }
  }
  self.bindings.push({ entry, wide, })
  self.bindings.length() - 1
}

///|
/// Adds the terms for an operand and returns the last one.
fn Fused::visit(self : Fused, stamp : Int32, x : Operand) -> Int32 {
  let entry = x.entry
  let push = (term : Term) => {
    self.terms.push(term)
    self.terms.length() - 1
  }
  if x.view is None {
    if entry.visited == stamp {
      entry.uses += 1
      return entry.term
    }
    entry.visited = stamp
    entry.uses = 1
  }
  if x.constant() is Some(value) {
    let term = push(Constant(value, entry.dtype))
    entry.term = term
    return term
  }
  if x.view is Some(view) {
    let binding = self.bind(entry, false)
    return push(Lookup(binding, view.merged(), entry.dtype))
  }
  let term = match entry {
    { gpu: None, plan: Some({ step: Held(held), .. }), .. } =>
      if self.joins && self.held is None {
        let term = push(Given)
        self.held = Some((entry, held, term))
        term
      } else {
        push(Read(self.bind(entry, self.wide)))
      }
    { gpu: None, plan: Some({ step, operands, }), .. } => {
      let arguments = operands.map(y => self.visit(stamp, y))
      let term = match step {
        // Constants are above.
        Fill(value) => push(Constant(value, entry.dtype))
        Random(distribution, seed) => push(Random(distribution, seed))
        Look => arguments[0]
        Call(f) => push(Apply(f, entry.dtype, arguments))
        // See above
        Held(_) => abort("unreachable")
      }
      self.planned.push((entry, term))
      term
    }
    _ => push(Read(self.bind(entry, self.wide)))
  }
  entry.term = term
  term
}

///|
/// For every term, whether it needs the result of the shader that waited.
fn Fused::depends_on_held(self : Fused) -> Array[Bool] {
  let r = []
  for term in self.terms {
    r.push(
      match term {
        Given => true
        Apply(_, _, arguments) => arguments.iter().any(a => r[a])
        _ => false
      },
    )
  }
  r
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
/// Computes the entry if necessary, and returns its memory on the GPU.
fn WebGpuBackend::realize(
  self : WebGpuBackend,
  entry : Entry,
) -> GpuBuffer raise TfError {
  if entry.gpu is Some(buffer) {
    return buffer
  }
  if entry.host is Some(host) {
    let buffer = self.gpu.alloc(entry.length * 4)
    self.gpu.write(buffer, host)
    entry.gpu = Some(buffer)
    return buffer
  }
  guard entry.plan is Some(plan) else { abort("data without storage") }
  if plan.step is Held(held) {
    let fused = {
      wide: held.is_wide(),
      terms: [],
      bindings: [],
      planned: [],
      joins: true,
      held: None,
    }
    self.start(entry, held, fused, [entry], [])
    return entry.gpu.unwrap()
  }
  let mut fused = self.fuse(entry, wide=true, joins=true)
  if fused.held is Some((_, held, _)) && !held.is_wide() {
    fused = self.fuse(entry, wide=false, joins=true)
  }
  // Parts may have been stored since the plan was made. Then it has more inputs.
  let inputs = fused.bindings.length() +
    (if fused.held is Some((_, held, _)) {
      held.job.inputs.length()
    } else {
      0
    })
  if inputs + 1 > self.max_buffers && self.realize_largest(plan.operands) {
    return self.realize(entry)
  }
  let outputs = [entry]
  let terms = [fused.terms.length() - 1]
  let depends = fused.depends_on_held()
  let shared = []
  let mut stored = fused.held is Some((source, _, _)) &&
    source.owners > source.uses
  for pair in fused.planned {
    let (part, term) = pair
    // Something else refers to this intermediate result. Unless it is certain to be
    // needed, it gets its own memory only when it would be computed a second time.
    if !physical_equal(part, entry) && part.owners > part.uses {
      shared.push(part)
      if (part.lasting || part.fused) &&
        inputs + outputs.length() < self.max_buffers {
        outputs.push(part)
        terms.push(term)
      } else if depends[term] {
        stored = true
      }
    }
  }
  guard fused.held is Some((source, held, term)) else {
    shared.each(part => part.fused = true)
    self.compute(fused, outputs, terms)
    return entry.gpu.unwrap()
  }
  // Heavy work is never done twice: what may be needed again is stored as well.
  if stored {
    if inputs + outputs.length() + 1 > self.max_buffers {
      self.realize(source) |> ignore
      return self.realize(entry)
    }
    outputs.push(source)
    terms.push(term)
  }
  shared.each(part => part.fused = true)
  self.start(source, held, fused, outputs, terms)
  entry.gpu.unwrap()
}

///|
/// Runs a shader that waited, which is the plan of `source`, together with the plans that
/// use its result. Without any terms, it only stores its own result.
fn WebGpuBackend::start(
  self : WebGpuBackend,
  source : Entry,
  held : Held,
  fused : Fused,
  outputs : Array[Entry],
  terms : Array[Int32],
) -> Unit raise TfError {
  guard source.plan is Some(plan) else { abort("nothing to start") }
  let inputs = plan.operands.map(x => x.entry)
  let t = if fused.wide { "vec4<f32>" } else { "f32" }
  let (job, finish) = if terms.is_empty() {
    (held.job, "  r[i] = x;\n")
  } else {
    let name = outputs.mapi((k, y) => {
      "\{if y.dtype == F32 { "f" } else { "i" }}\{terms[k]}"
    })
    let results = terms.mapi((k, t) => {
      "  r\{if k == 0 { "" } else { k.to_string() }}[i] = v\{t};\n"
    })
    (
      {
        ..held.job,
        name: "\{held.job.name}+\{name.join(".")}",
        fused: Some(fused),
        more_outputs: outputs[1:].to_owned(),
      },
      "  given = x;\n  compute(i);\n" + results.join(""),
    )
  }
  for y in outputs {
    y.gpu = Some(self.gpu.alloc(y.length * 4))
  }
  self.submit_to(
    job,
    outputs[0],
    () => "\{(held.code)()}fn finish(i: i32, x: \{t}) {\n\{finish}}\n",
    held.groups,
    inputs~,
  )
  for y in outputs {
    self.forget_plan(y)
  }
}

///|
fn WebGpuBackend::compute(
  self : WebGpuBackend,
  fused : Fused,
  outputs : Array[Entry],
  terms : Array[Int32],
) -> Unit raise TfError {
  let name = outputs.mapi((k, y) => {
    "\{if y.dtype == F32 { "f" } else { "i" }}\{terms[k]}"
  })
  let j = {
    ..job(name.join("."), [], [], vec4=true),
    fused: Some(fused),
    more_outputs: outputs[1:].to_owned(),
  }
  for y in outputs {
    y.gpu = Some(self.gpu.alloc(y.length * 4))
  }
  self.each_of(j, outputs[0], outputs[0].length, () => {
    let results = terms.mapi((k, t) => {
      "r\{if k == 0 { "" } else { k.to_string() }}[i] = v\{t};"
    })
    "fn element(i: i32) { compute(i); \{results.join(" ")} }"
  })
  for y in outputs {
    self.forget_plan(y)
  }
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
  let fused = self.fuse(entry, wide=false)
  // One more for the result
  guard fused.bindings.length() < self.max_buffers else { return None }
  for pair in fused.planned {
    pair.0.fused = true
  }
  Some(fused)
}
