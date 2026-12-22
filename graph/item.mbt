// What flows between the nodes of a graph: tensors, and lists of them.

///|
priv enum Item {
  Tensor(@tf.Tensor)
  List(TensorList)
  Array(TensorArray)
  Table(HashTable)
}

///|
impl @tf.TensorContainer for Item with fn tensors(self) {
  match self {
    // The others own their tensors.
    Tensor(x) => [x]
    _ => []
  }
}

///|
fn Item::dispose(self : Item) -> Unit {
  if self is Tensor(x) {
    x.dispose()
  }
}

///|
/// Another reference to the same value, to be disposed on its own.
fn Item::share(self : Item) -> Item raise @tf.TfError {
  match self {
    Tensor(x) => Tensor(x.clone())
    _ => self
  }
}

///|
/// Tensors that belong to a list or array. They live as long as the execution.
priv struct Arena {
  tensors : Array[@tf.Tensor]
}

///|
fn Arena::own(self : Arena, x : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  let x = x.clone().keep()
  self.tensors.push(x)
  x
}

///|
fn show(shape : Array[Int32]?) -> String {
  match shape {
    Some(shape) => "[" + shape.map(d => d.to_string()).join(",") + "]"
    None => "unknown"
  }
}

///|
/// Combines what two partial shapes say.
fn merge_shapes(
  a : Array[Int32]?,
  b : Array[Int32]?,
) -> Array[Int32]? raise @tf.TfError {
  match (a, b) {
    (None, s) | (s, None) => s
    (Some(x), Some(y)) => {
      guard x.length() == y.length() else {
        raise ShapeMismatch("Shapes \{show(a)} and \{show(b)} must match")
      }
      Some(
        Array::makei(x.length(), fn(i) raise @tf.TfError {
          guard x[i] < 0 || y[i] < 0 || x[i] == y[i] else {
            raise ShapeMismatch("Shapes \{show(a)} and \{show(b)} must match")
          }
          if x[i] < 0 {
            y[i]
          } else {
            x[i]
          }
        }),
      )
    }
  }
}

///|
/// The shape of the elements, which must be fully known in the end.
fn element_shape(
  known : Array[Int32]?,
  elements : Iter[@tf.Tensor],
) -> Array[Int32] raise @tf.TfError {
  let mut shape = known
  for x in elements {
    if shape is Some(s) && s.all(d => d >= 0) {
      break
    }
    shape = merge_shapes(shape, Some(x.shape))
  }
  match shape {
    Some(s) if s.all(d => d >= 0) => s
    _ =>
      raise ShapeMismatch(
        "Tried to calculate elements of a list with the non-fully-defined shape \{show(shape)}",
      )
  }
}

///|
fn check_type(
  actual : @tf.DType,
  expected : @tf.DType,
) -> Unit raise @tf.TfError {
  guard actual == expected else {
    raise InvalidArgument(
      "Invalid data types; op elements \{actual.name()}, but list elements \{expected.name()}",
    )
  }
}

///|
fn stack_all(
  tensors : Array[@tf.Tensor],
  shape : Array[Int32],
  dtype : @tf.DType,
) -> @tf.Tensor raise @tf.TfError {
  if tensors.is_empty() {
    return @tf.zeros([0] + shape, dtype~)
  }
  @tf.stack(
    tensors.map(x => if x.shape == shape { x } else { x.reshape(shape) }),
  )
}

///|
fn split_rows(
  x : @tf.Tensor,
  lengths : Array[Int32],
) -> Array[@tf.Tensor] raise @tf.TfError {
  let total = lengths.fold(init=0, (a, b) => a + b)
  guard x.rank() > 0 && total == x.shape[0] else {
    raise ShapeMismatch(
      "Expected sum of lengths to be equal to tensor.shape[0], but sum of lengths is \{total}, and tensor's shape is: \{show(Some(x.shape))}",
    )
  }
  if lengths.is_empty() {
    []
  } else {
    x.split_sizes(lengths)
  }
}

///|
/// An immutable list. Elements that were reserved, but not set yet, are `None`; they
/// are the same as zeros.
priv struct TensorList {
  items : @vector.Vector[@tf.Tensor?]
  dtype : @tf.DType
  shape : Array[Int32]?
  /// The largest number of elements, or -1.
  limit : Int32
}

///|
fn TensorList::from_tensors(
  tensors : Array[@tf.Tensor],
  dtype : @tf.DType,
  shape : Array[Int32]?,
  arena : Arena,
) -> TensorList raise @tf.TfError {
  let items = tensors.map(x => {
    check_type(x.dtype, dtype)
    merge_shapes(shape, Some(x.shape)) |> ignore
    Some(arena.own(x))
  })
  { items: @vector.Vector(items), dtype, shape, limit: -1, }
}

///|
fn TensorList::length(self : TensorList) -> Int32 {
  self.items.length()
}

///|
/// All elements, and their shape.
fn TensorList::elements(
  self : TensorList,
  items : Array[@tf.Tensor?],
  shape : Array[Int32]?,
) -> (Array[@tf.Tensor], Array[Int32]) raise @tf.TfError {
  let shape = element_shape(
    merge_shapes(self.shape, shape),
    self.items.iter().filter_map(x => x),
  )
  let tensors = items.map(x => {
    match x {
      Some(x) => x
      None => @tf.zeros(shape, dtype=self.dtype)
    }
  })
  (tensors, shape)
}

///|
fn TensorList::at(
  self : TensorList,
  i : Int32,
) -> @tf.Tensor? raise @tf.TfError {
  guard i >= 0 && i < self.length() else {
    raise InvalidArgument(
      "Trying to access element \{i} in a list with \{self.length()} elements.",
    )
  }
  self.items[i]
}

///|
fn TensorList::get(
  self : TensorList,
  i : Int32,
  shape : Array[Int32]?,
) -> @tf.Tensor raise @tf.TfError {
  match self.at(i) {
    Some(x) => {
      merge_shapes(shape, Some(x.shape)) |> ignore
      x.clone()
    }
    None => self.elements([None], shape).0[0]
  }
}

///|
fn TensorList::set(
  self : TensorList,
  i : Int32,
  x : @tf.Tensor,
  arena : Arena,
) -> TensorList raise @tf.TfError {
  check_type(x.dtype, self.dtype)
  merge_shapes(self.shape, Some(x.shape)) |> ignore
  self.at(i) |> ignore
  { ..self, items: self.items.set(i, Some(arena.own(x))), }
}

///|
fn TensorList::push(
  self : TensorList,
  x : @tf.Tensor,
  arena : Arena,
) -> TensorList raise @tf.TfError {
  check_type(x.dtype, self.dtype)
  merge_shapes(self.shape, Some(x.shape)) |> ignore
  guard self.limit < 0 || self.length() < self.limit else {
    raise InvalidArgument("Trying to push element into a full list.")
  }
  { ..self, items: self.items.push(Some(arena.own(x))), }
}

///|
fn TensorList::pop(
  self : TensorList,
  shape : Array[Int32]?,
) -> (TensorList, @tf.Tensor) raise @tf.TfError {
  let n = self.length()
  guard n > 0 else {
    raise InvalidArgument("Trying to pop from an empty list.")
  }
  let last = self.get(n - 1, shape)
  ({ ..self, items: self.items.take(n - 1), }, last)
}

///|
fn TensorList::resize(
  self : TensorList,
  size : Int32,
) -> TensorList raise @tf.TfError {
  guard size >= 0 else {
    raise InvalidArgument(
      "TensorListResize expects size to be non-negative. Got: \{size}",
    )
  }
  let n = self.length()
  let items = if size <= n {
    self.items.take(size)
  } else {
    self.items.concat(@vector.Vector::make(size - n, None))
  }
  { ..self, items, }
}

///|
fn TensorList::stack(
  self : TensorList,
  shape : Array[Int32]?,
) -> @tf.Tensor raise @tf.TfError {
  let (tensors, shape) = self.elements(self.items.to_array(), shape)
  stack_all(tensors, shape, self.dtype)
}

///|
fn TensorList::gather(
  self : TensorList,
  indices : Array[Int32],
  shape : Array[Int32]?,
) -> @tf.Tensor raise @tf.TfError {
  let items = indices.map(i => self.at(i))
  let (tensors, shape) = self.elements(items, shape)
  stack_all(tensors, shape, self.dtype)
}

///|
/// Joins the elements along their first axis. Also returns their lengths.
fn TensorList::concat(
  self : TensorList,
  shape : Array[Int32]?,
) -> (@tf.Tensor, Array[Int32]) raise @tf.TfError {
  // The first dimension may be different for every element.
  let any_length = (shape : Array[Int32]?) => {
    shape.map(s => s.mapi((i, d) => if i == 0 { -1 } else { d }))
  }
  let shape = merge_shapes(any_length(self.shape), any_length(shape))
  let tensors = []
  let mut known = shape
  for x in self.items {
    guard x is Some(x) else {
      raise InvalidArgument("Cannot concatenate elements that were never set")
    }
    known = merge_shapes(known, any_length(Some(x.shape)))
    tensors.push(x)
  }
  if tensors.is_empty() {
    let shape = known.unwrap_or([0]).mapi((i, d) => if i == 0 { 0 } else { d })
    return (@tf.zeros(shape, dtype=self.dtype), [])
  }
  (@tf.concat(tensors), tensors.map(x => x.shape[0]))
}

///|
/// An array where every element is written once. Unlike lists, writing changes the
/// array itself.
priv struct TensorArray {
  name : String
  dtype : @tf.DType
  mut shape : Array[Int32]?
  items : Array[@tf.Tensor?]
  /// Elements that were read when `clear_after_read` is set.
  cleared : Map[Int32, Unit]
  dynamic_size : Bool
  clear_after_read : Bool
  /// Whether all elements have the same shape.
  uniform : Bool
  mut closed : Bool
}

///|
fn TensorArray::check_open(self : TensorArray) -> Unit raise @tf.TfError {
  guard !self.closed else {
    raise InvalidArgument("TensorArray \{self.name} has already been closed.")
  }
}

///|
fn TensorArray::read(
  self : TensorArray,
  i : Int32,
) -> @tf.Tensor raise @tf.TfError {
  self.check_open()
  guard i >= 0 && i < self.items.length() else {
    raise InvalidArgument(
      "Tried to read from index \{i}, but array size is: \{self.items.length()}",
    )
  }
  guard !self.cleared.contains(i) else {
    raise InvalidArgument(
      "TensorArray \{self.name}: Could not read index \{i} twice because it was cleared after a previous read (perhaps try setting clear_after_read = false?).",
    )
  }
  if self.clear_after_read {
    self.cleared[i] = ()
  }
  match self.items[i] {
    Some(x) => x
    None =>
      match self.shape {
        Some(s) if s.all(d => d >= 0) => @tf.zeros(s, dtype=self.dtype)
        _ =>
          raise InvalidArgument(
            "TensorArray \{self.name}: Could not read index \{i}, because it was never written.",
          )
      }
  }
}

///|
fn TensorArray::write(
  self : TensorArray,
  i : Int32,
  x : @tf.Tensor,
  arena : Arena,
) -> Unit raise @tf.TfError {
  self.check_open()
  guard i >= 0 && (self.dynamic_size || i < self.items.length()) else {
    raise InvalidArgument(
      "Tried to write to index \{i}, but array is not resizeable and size is: \{self.items.length()}",
    )
  }
  check_type(x.dtype, self.dtype)
  let shape = merge_shapes(self.shape, Some(x.shape))
  if self.uniform {
    self.shape = shape
  }
  while i >= self.items.length() {
    self.items.push(None)
  }
  guard self.items[i] is None && !self.cleared.contains(i) else {
    raise InvalidArgument(
      "TensorArray \{self.name}: Could not write to TensorArray index \{i}, because it has already been written.",
    )
  }
  self.items[i] = Some(arena.own(x))
}

///|
fn TensorArray::write_all(
  self : TensorArray,
  indices : Array[Int32],
  xs : Array[@tf.Tensor],
  arena : Arena,
) -> Unit raise @tf.TfError {
  guard indices.length() == xs.length() else {
    raise ShapeMismatch(
      "Expected len(indices) == tensor.shape[0], but saw: \{indices.length()} vs. \{xs.length()}",
    )
  }
  for k, i in indices {
    self.write(i, xs[k], arena)
  }
}

///|
fn TensorArray::gather(
  self : TensorArray,
  indices : Array[Int32],
) -> @tf.Tensor raise @tf.TfError {
  let xs = indices.map(i => self.read(i))
  stack_all(xs, element_shape(self.shape, xs.iter()), self.dtype)
}

///|
/// A table with a tensor for every key, which is a number or string.
priv struct HashTable {
  key_type : @tf.DType
  value_type : @tf.DType
  rows : Map[String, Int32]
  mut values : @tf.Tensor?
}

///|
fn keys_of(x : @tf.Tensor) -> Array[String] raise @tf.TfError {
  match x.dtype {
    Str => x.strings()
    _ => x.data().map(x => x.to_string())
  }
}

///|
fn HashTable::check(
  self : HashTable,
  keys : @tf.Tensor,
  values : @tf.Tensor,
) -> Unit raise @tf.TfError {
  guard keys.dtype == self.key_type else {
    raise InvalidArgument(
      "Expect key dtype \{self.key_type.name()}, but got \{keys.dtype.name()}",
    )
  }
  guard values.dtype == self.value_type else {
    raise InvalidArgument(
      "Expect value dtype \{self.value_type.name()}, but got \{values.dtype.name()}",
    )
  }
}

///|
/// Replaces the content.
fn HashTable::import_(
  self : HashTable,
  keys : @tf.Tensor,
  values : @tf.Tensor,
) -> Unit raise @tf.TfError {
  self.check(keys, values)
  let names = keys_of(keys)
  let count = values.shape.get(0).unwrap_or(0)
  guard count == names.length() else {
    raise ShapeMismatch(
      "The number of elements doesn't match, keys has \{names.length()} elements, the values has \{count} elements.",
    )
  }
  self.clear()
  for i, name in names {
    self.rows[name] = i
  }
  self.values = Some(values.clone().keep())
}

///|
fn HashTable::find(
  self : HashTable,
  keys : @tf.Tensor,
  default : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  self.check(keys, default)
  let names = keys_of(keys)
  // The row after all others is the default value.
  let (rows, count) = match self.values {
    Some(values) if values.shape[0] > 0 =>
      (
        @tf.concat([
          values,
          default.broadcast_to(values.shape[1:].to_owned()).expand_dims(),
        ]),
        values.shape[0],
      )
    _ => (default.expand_dims(), 0)
  }
  let ids = names.map(name => self.rows.get(name).unwrap_or(count))
  rows.gather(@tf.tensor(ids)).reshape(keys.shape + rows.shape[1:].to_owned())
}

///|
fn HashTable::clear(self : HashTable) -> Unit {
  self.rows.clear()
  if self.values is Some(x) {
    x.dispose()
  }
  self.values = None
}
