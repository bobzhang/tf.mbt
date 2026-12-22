///|
pub using @kernel {
  type TfError,
  type DType,
  type Buffer,
  type Pad,
  type Rounding,
  type DataFormat,
  type Interpolation,
  type FillMode,
  type Partition,
}

///|
using @kernel {
  type Kernel,
  type Value,
  type Data,
  type ConvInfo,
  trait Backend,
  size_of,
  show_shape,
  normalize_axis,
  normalize_axes,
  broadcast_shape,
}

///|
/// The memory behind one or more tensors, freed when the last of them is disposed.
priv struct Store {
  mut data : Data
  mut backend : String
  mut refs : Int32
  bytes : Int32
}

///|
/// An immutable multi-dimensional array.
///
/// Tensors are garbage collected like any other value. `dispose` and `tidy` release
/// their memory earlier, which matters for backends that manage their own memory,
/// and keep `memory()` meaningful.
pub struct Tensor {
  id : Int32
  dtype : DType
  shape : Array[Int32]
  priv store : Store
  priv mut disposed : Bool
  /// Kept tensors survive the `tidy` they were created in.
  priv mut kept : Bool
  /// The scope that will dispose the tensor.
  priv mut scope : Int32
}

///|
priv struct Scope {
  id : Int32
  tracked : Array[Tensor]
}

///|
priv enum TapeOp {
  Op(Kernel)
  /// Maps the gradient of the output to the gradients of all inputs.
  Custom((Tensor) -> Array[Tensor] raise)
}

///|
/// One recorded operation. `inputs` and `outputs` own their data only as far as the
/// gradient needs it; otherwise they just describe the tensors involved.
priv struct TapeNode {
  op : TapeOp
  inputs : Array[Tensor]
  outputs : Array[Tensor]
  saved : Array[Tensor]
}

///|
/// What a single kernel did, as reported by `profile`.
pub struct KernelRecord {
  name : String
  input_shapes : Array[Array[Int32]]
  output_shapes : Array[Array[Int32]]
  bytes_added : Int32
  total_bytes : Int32
}

///|
priv struct Engine {
  backends : Map[String, (&Backend, Int32)]
  mut backend : String
  mut next_id : Int32
  mut next_scope : Int32
  scopes : Array[Scope]
  mut tape : Array[TapeNode]
  /// Number of nested gradient computations that are recording.
  mut gradient_depth : Int32
  /// Positive while running code whose operations must not be recorded.
  mut paused : Int32
  mut num_tensors : Int32
  mut num_buffers : Int32
  mut num_bytes : Int32
  mut profile : Array[KernelRecord]?
  variables : Map[String, Variable]
  mut next_variable : Int32
}

///|
let engine : Engine = {
  let backends : Map[String, (&Backend, Int32)] = {
    "cpu": (@kernel.CpuBackend::{ }, 1),
  }
  let backend = match @kernel.simd_backend() {
    Some(simd) => {
      backends["simd"] = (simd, 2)
      "simd"
    }
    None => "cpu"
  }
  {
    backends,
    backend,
    next_id: 0,
    next_scope: 0,
    scopes: [],
    tape: [],
    gradient_depth: 0,
    paused: 0,
    num_tensors: 0,
    num_buffers: 0,
    num_bytes: 0,
    profile: None,
    variables: Map([]),
    next_variable: 0,
  }
}

///|
/// Makes a backend available under `name`. It becomes the active one if its
/// priority is higher than that of all others.
pub fn register_backend(
  name : String,
  backend : &Backend,
  priority~ : Int32 = 1,
) -> Unit {
  engine.backends[name] = (backend, priority)
  for other, b in engine.backends {
    if other != name && b.1 >= priority {
      return
    }
  }
  engine.backend = name
}

///|
/// Selects the backend that runs all following operations. Existing tensors move to
/// it when they are used.
pub fn set_backend(name : String) -> Unit raise TfError {
  guard engine.backends.contains(name) else {
    raise InvalidArgument("Backend name '\{name}' not found in registry")
  }
  engine.backend = name
}

///|
pub fn get_backend() -> String {
  engine.backend
}

///|
fn find_backend(name : String) -> &Backend raise TfError {
  match engine.backends.get(name) {
    Some((backend, _)) => backend
    None =>
      raise InvalidArgument("Backend name '\{name}' not found in registry")
  }
}

///|
/// Wraps data that was just produced by the active backend.
fn wrap(v : Value) -> Tensor {
  let bytes = size_of(v.shape) * v.dtype.byte_size()
  engine.num_buffers += 1
  engine.num_bytes += bytes
  track(v.dtype, v.shape, {
    data: v.data,
    backend: engine.backend,
    refs: 0,
    bytes,
  })
}

///|
/// Creates a tensor for `store` that belongs to the current scope.
fn track(dtype : DType, shape : Array[Int32], store : Store) -> Tensor {
  let t = handle(engine.next_id, dtype, shape, store)
  engine.next_id += 1
  match engine.scopes.last() {
    Some(scope) => {
      t.scope = scope.id
      scope.tracked.push(t)
    }
    None => ()
  }
  t
}

///|
fn handle(
  id : Int32,
  dtype : DType,
  shape : Array[Int32],
  store : Store,
) -> Tensor {
  store.refs += 1
  engine.num_tensors += 1
  { id, dtype, shape, store, disposed: false, kept: false, scope: -1, }
}

///|
/// A second handle on the same tensor, with the same identity for the purpose of
/// gradients, that no scope will dispose.
fn Tensor::save(self : Tensor) -> Tensor {
  let t = handle(self.id, self.dtype, self.shape, self.store)
  t.kept = true
  t
}

///|
fn from_buffer(shape : Array[Int32], buffer : Buffer) -> Tensor {
  let data = match engine.backends.get(engine.backend) {
    Some((backend, _)) => backend.upload(buffer)
    None => Host(buffer)
  }
  wrap({ dtype: buffer.dtype(), shape, data, })
}

///|
fn Tensor::check_alive(self : Tensor) -> Unit raise TfError {
  if self.disposed {
    raise Disposed("Tensor is disposed.")
  }
}

///|
/// The tensor's data on the active backend, moving it there if necessary.
fn Tensor::value(self : Tensor) -> Value raise TfError {
  self.check_alive()
  let store = self.store
  if store.backend != engine.backend {
    let from = find_backend(store.backend)
    let buffer = from.download(store.data)
    let data = find_backend(engine.backend).upload(buffer)
    from.dispose(store.data)
    store.data = data
    store.backend = engine.backend
  }
  { dtype: self.dtype, shape: self.shape, data: store.data, }
}

///|
fn is_recording() -> Bool {
  engine.gradient_depth > 0 && engine.paused == 0
}

///|
/// Runs a kernel on the active backend and records it if gradients are requested.
fn run(kernel : Kernel, inputs : Array[Tensor]) -> Array[Tensor] raise TfError {
  let bytes = engine.num_bytes
  let outputs = match kernel {
    // These only need a new view on the same memory.
    Identity => {
      inputs[0].check_alive()
      [track(inputs[0].dtype, inputs[0].shape, inputs[0].store)]
    }
    Reshape(shape) => {
      inputs[0].check_alive()
      [track(inputs[0].dtype, shape, inputs[0].store)]
    }
    _ => {
      let values = inputs.map(x => x.value())
      find_backend(engine.backend).run(kernel, values).map(wrap)
    }
  }
  if engine.profile is Some(records) {
    records.push({
      name: kernel_name(kernel),
      input_shapes: inputs.map(x => x.shape),
      output_shapes: outputs.map(x => x.shape),
      bytes_added: engine.num_bytes - bytes,
      total_bytes: engine.num_bytes,
    })
  }
  if is_recording() {
    let saved = []
    let keep_if = (needed : Bool) => {
      (t : Tensor) => {
        if needed {
          let s = t.save()
          saved.push(s)
          s
        } else {
          t
        }
      }
    }
    let (needs_inputs, needs_outputs) = gradient_needs(kernel)
    engine.tape.push({
      op: Op(kernel),
      inputs: inputs.map(keep_if(needs_inputs)),
      outputs: outputs.map(keep_if(needs_outputs)),
      saved,
    })
  }
  outputs
}

///|
fn run1(kernel : Kernel, inputs : Array[Tensor]) -> Tensor raise TfError {
  run(kernel, inputs)[0]
}

///|
/// The constructor name, without its attributes.
fn kernel_name(kernel : Kernel) -> String {
  match kernel {
    Unary(op) => leading_word(Repr(op).to_string())
    Binary(op) => leading_word(Repr(op).to_string())
    Reduce(op, ..) => leading_word(Repr(op).to_string())
    _ => leading_word(Repr(kernel).to_string())
  }
}

///|
fn leading_word(s : String) -> String {
  match s.find("(") {
    Some(i) => s[:i].to_owned()
    None => s
  }
}

///|
/// Runs `f` and reports every kernel it executed.
pub fn[T] profile(f : () -> T raise?) -> (T, Array[KernelRecord]) raise? {
  let outer = engine.profile
  let records = []
  engine.profile = Some(records)
  defer {
    engine.profile = outer
  }
  (f(), records)
}

///|
/// Releases the tensor. Its memory is freed once no other tensor shares it.
pub fn Tensor::dispose(self : Tensor) -> Unit {
  if self.disposed {
    return
  }
  self.disposed = true
  engine.num_tensors -= 1
  let store = self.store
  store.refs -= 1
  if store.refs == 0 {
    engine.num_buffers -= 1
    engine.num_bytes -= store.bytes
    if engine.backends.get(store.backend) is Some((backend, _)) {
      backend.dispose(store.data)
    }
    // Let the garbage collector have the memory even if the handle lives on.
    store.data = Handle(-1)
  }
}

///|
pub fn Tensor::is_disposed(self : Tensor) -> Bool {
  self.disposed
}

///|
/// Protects the tensor from being disposed by the enclosing `tidy`.
pub fn Tensor::keep(self : Tensor) -> Tensor {
  self.kept = true
  self
}

///|
/// Values that may contain tensors. `tidy` uses it to find the tensors to preserve.
pub(open) trait TensorContainer {
  fn tensors(Self) -> Array[Tensor]
}

///|
pub impl TensorContainer for Tensor with fn tensors(self) {
  [self]
}

///|
pub impl TensorContainer for Unit with fn tensors(_) {
  []
}

///|
pub impl TensorContainer for Int32 with fn tensors(_) {
  []
}

///|
pub impl TensorContainer for Double with fn tensors(_) {
  []
}

///|
pub impl TensorContainer for Bool with fn tensors(_) {
  []
}

///|
pub impl TensorContainer for String with fn tensors(_) {
  []
}

///|
pub impl TensorContainer for Bytes with fn tensors(_) {
  []
}

///|
pub impl[A : TensorContainer] TensorContainer for Array[A] with fn tensors(self) {
  let r = []
  for x in self {
    r.append(x.tensors())
  }
  r
}

///|
pub impl[A : TensorContainer] TensorContainer for A? with fn tensors(self) {
  match self {
    Some(x) => x.tensors()
    None => []
  }
}

///|
pub impl[K, A : TensorContainer] TensorContainer for Map[K, A] with fn tensors(
  self,
) {
  let r = []
  for _, x in self {
    r.append(x.tensors())
  }
  r
}

///|
pub impl[A : TensorContainer, B : TensorContainer] TensorContainer for (A, B) with fn tensors(
  self,
) {
  self.0.tensors() + self.1.tensors()
}

///|
pub impl[A : TensorContainer, B : TensorContainer, C : TensorContainer] TensorContainer for (
  A,
  B,
  C,
) with fn tensors(self) {
  self.0.tensors() + self.1.tensors() + self.2.tensors()
}

///|
/// Disposes every tensor in `x`.
pub fn[T : TensorContainer] dispose(x : T) -> Unit {
  for t in x.tensors() {
    t.dispose()
  }
}

///|
fn start_scope() -> Unit {
  engine.scopes.push({ id: engine.next_scope, tracked: [], })
  engine.next_scope += 1
}

///|
fn end_scope(result : Array[Tensor]) -> Unit {
  guard engine.scopes.pop() is Some(scope) else { return }
  for t in scope.tracked {
    if !t.kept && !result.iter().any(r => physical_equal(r, t)) {
      t.dispose()
    }
  }
  // The caller's scope is responsible for the result from now on.
  if engine.scopes.last() is Some(parent) {
    for t in result {
      if !t.kept && !t.disposed && t.scope == scope.id {
        t.scope = parent.id
        parent.tracked.push(t)
      }
    }
  }
}

///|
/// Runs `f` and disposes all tensors it created, except for those it returns, those
/// marked with `keep`, and variables.
pub fn[T : TensorContainer] tidy(f : () -> T raise?) -> T raise? {
  start_scope()
  // `end_scope` must run exactly once, on success with the result to preserve.
  errdefer end_scope([])
  let result = f()
  end_scope(result.tensors())
  result
}

///|
/// Memory held by tensors that were not disposed.
pub struct MemoryInfo {
  num_tensors : Int32
  num_data_buffers : Int32
  num_bytes : Int32
}

///|
pub fn memory() -> MemoryInfo {
  {
    num_tensors: engine.num_tensors,
    num_data_buffers: engine.num_buffers,
    num_bytes: engine.num_bytes,
  }
}
