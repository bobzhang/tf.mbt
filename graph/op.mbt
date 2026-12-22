// How operations get their inputs and attributes.

///|
/// Raised by operations that need the elements of an input which may not have arrived
/// from the device yet.
priv suberror NeedsData {
  NeedsData(Int32)
}

///|
/// One execution of a node, with everything it depends on.
pub struct OpCall {
  /// The name of the node.
  name : String
  /// The name of the operation.
  op : String
  priv attrs : Map[String, Attr]
  priv items : Array[Item]
  priv arena : Arena
  priv tables : Map[String, HashTable]
  /// For every input, whether its elements are on the host. Empty if it does not
  /// matter, because reading them can wait for the device.
  priv arrived : Array[Bool]
}

///|
/// Operations that this package does not have, or should do in a different way. They
/// return their outputs.
pub type CustomOp = (OpCall) -> Array[@tf.Tensor] raise

///|
/// The number of inputs.
pub fn OpCall::length(self : OpCall) -> Int32 {
  self.items.length()
}

///|
fn OpCall::item(self : OpCall, i : Int32) -> Item raise @tf.TfError {
  guard self.items.get(i) is Some(item) else {
    raise InvalidArgument("the operation has no input \{i}")
  }
  item
}

///|
/// Input `i`.
pub fn OpCall::input(self : OpCall, i : Int32) -> @tf.Tensor raise @tf.TfError {
  guard self.item(i) is Tensor(x) else {
    raise InvalidArgument("input \{i} is not a tensor")
  }
  x
}

///|
/// All inputs from `start` to, but excluding, `end`.
pub fn OpCall::inputs(
  self : OpCall,
  start~ : Int32 = 0,
  end~ : Int32 = self.items.length(),
) -> Array[@tf.Tensor] raise @tf.TfError {
  let r = []
  for i in start..<end {
    r.push(self.input(i))
  }
  r
}

///|
/// Input `i`, for reading its elements with `data()` and similar functions. When the
/// model is executed asynchronously this makes sure that they do not block.
pub fn OpCall::host_input(self : OpCall, i : Int32) -> @tf.Tensor raise {
  let x = self.input(i)
  if self.arrived.get(i) is Some(false) {
    raise NeedsData(i)
  }
  x
}

///|
/// The elements of input `i` as integers.
fn OpCall::ints_at(self : OpCall, i : Int32) -> Array[Int32] raise {
  self.host_input(i).data().map(x => x.to_int())
}

///|
fn OpCall::number_at(self : OpCall, i : Int32) -> Double raise {
  let data = self.host_input(i).data()
  guard data is [x, ..] else {
    raise @tf.TfError::InvalidArgument("input \{i} is empty")
  }
  x
}

///|
fn OpCall::int_at(self : OpCall, i : Int32) -> Int32 raise {
  self.number_at(i).to_int()
}

///|
/// Pairs of numbers, one per row.
fn OpCall::pairs_at(self : OpCall, i : Int32) -> Array[(Int32, Int32)] raise {
  let data = self.ints_at(i)
  Array::makei(data.length() / 2, k => (data[2 * k], data[2 * k + 1]))
}

///|
/// A partial shape. The scalar -1 stands for an unknown rank.
fn OpCall::shape_at(self : OpCall, i : Int32) -> Array[Int32]? raise {
  let x = self.host_input(i)
  if x.rank() == 0 {
    None
  } else {
    Some(self.ints_at(i))
  }
}

///|
/// A number attribute.
pub fn OpCall::number(
  self : OpCall,
  key : String,
  default~ : Double = 0,
) -> Double {
  match self.attrs.get(key) {
    Some(Number(x)) => x
    _ => default
  }
}

///|
/// An integer attribute.
pub fn OpCall::int(self : OpCall, key : String, default~ : Int32 = 0) -> Int32 {
  self.number(key, default=default.to_double()).to_int()
}

///|
/// A boolean attribute.
pub fn OpCall::flag(
  self : OpCall,
  key : String,
  default~ : Bool = false,
) -> Bool {
  match self.attrs.get(key) {
    Some(Flag(x)) => x
    _ => default
  }
}

///|
/// A string attribute.
pub fn OpCall::text(
  self : OpCall,
  key : String,
  default~ : String = "",
) -> String {
  match self.attrs.get(key) {
    Some(Text(x)) => x
    _ => default
  }
}

///|
/// A data type attribute.
pub fn OpCall::dtype(self : OpCall, key : String) -> @tf.DType? {
  match self.attrs.get(key) {
    Some(Type(x)) => x
    _ => None
  }
}

///|
/// A shape attribute. Dimensions are -1 if they are unknown, and it is `None` if the
/// rank is unknown.
pub fn OpCall::shape(self : OpCall, key : String) -> Array[Int32]? {
  match self.attrs.get(key) {
    Some(Shape(x)) => x
    _ => None
  }
}

///|
fn OpCall::list(self : OpCall, key : String) -> Array[Attr] {
  match self.attrs.get(key) {
    Some(List(items)) => items
    _ => []
  }
}

///|
/// An attribute that is a list of integers, which is empty if it is missing.
pub fn OpCall::ints(self : OpCall, key : String) -> Array[Int32] {
  self
  .list(key)
  .filter_map(x => {
    match x {
      Number(x) => Some(x.to_int())
      _ => None
    }
  })
}

///|
/// An attribute that is a list of strings, which is empty if it is missing.
pub fn OpCall::texts(self : OpCall, key : String) -> Array[String] {
  self.list(key).filter_map(x => if x is Text(x) { Some(x) } else { None })
}
