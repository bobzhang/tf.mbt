// What datasets contain.

///|
/// The elements of a dataset. Every stage of a pipeline owns the tensors in the elements
/// that it receives, and disposes those that it does not pass on.
///
/// Types that hold tensors have to implement `share`, others get by without.
pub(open) trait Element: @tf.TensorContainer {
  /// The same element with other handles for its tensors. Data that is in memory is
  /// shared before it enters a pipeline, so that it can be used again.
  fn share(Self) -> Self raise @tf.TfError = _
}

///|
impl Element with fn share(self) {
  self
}

///|
/// Elements that can be combined to a batch of the same type. Tensors get a new first
/// dimension.
pub(open) trait Batch: Element {
  fn stack(Array[Self]) -> Self raise @tf.TfError
}

///|
pub impl Element for Unit

///|
pub impl Element for Int32

///|
pub impl Element for Double

///|
pub impl Element for Bool

///|
pub impl Element for String

///|
pub impl Element for Bytes

///|
pub impl Element for @tf.Tensor with fn share(self) {
  self.clone()
}

///|
pub impl Batch for @tf.Tensor with fn stack(rows) {
  @tf.stack(rows)
}

///|
pub impl[A : Element, B : Element] Element for (A, B) with fn share(self) {
  (self.0.share(), self.1.share())
}

///|
pub impl[A : Batch, B : Batch] Batch for (A, B) with fn stack(rows) {
  (A::stack(rows.map(r => r.0)), B::stack(rows.map(r => r.1)))
}

///|
pub impl[A : Element, B : Element, C : Element] Element for (A, B, C) with fn share(
  self,
) {
  (self.0.share(), self.1.share(), self.2.share())
}

///|
pub impl[A : Batch, B : Batch, C : Batch] Batch for (A, B, C) with fn stack(
  rows,
) {
  (
    A::stack(rows.map(r => r.0)),
    B::stack(rows.map(r => r.1)),
    C::stack(rows.map(r => r.2)),
  )
}

///|
pub impl[A : Element] Element for Array[A] with fn share(self) {
  let r = []
  for x in self {
    r.push(x.share())
  }
  r
}

///|
pub impl[A : Batch] Batch for Array[A] with fn stack(rows) {
  let n = rows[0].length()
  let r = []
  for i in 0..<n {
    let column = []
    for row in rows {
      guard row.length() == n else {
        raise InvalidArgument(
          "cannot batch arrays with \{n} and \{row.length()} elements",
        )
      }
      column.push(row[i])
    }
    r.push(A::stack(column))
  }
  r
}

///|
pub impl[A : Element] Element for Map[String, A] with fn share(self) {
  let r : Map[String, A] = Map([])
  for key, x in self {
    r[key] = x.share()
  }
  r
}

///|
pub impl[A : Batch] Batch for Map[String, A] with fn stack(rows) {
  let r : Map[String, A] = Map([])
  for key, _ in rows[0] {
    let column = []
    for row in rows {
      guard row.get(key) is Some(x) && row.length() == rows[0].length() else {
        raise InvalidArgument("cannot batch maps with different keys: \{key}")
      }
      column.push(x)
    }
    r[key] = A::stack(column) catch {
      InvalidArgument(s) => raise InvalidArgument("\{key}: \{s}")
      e => raise e
    }
  }
  r
}

///|
/// A value of a table.
pub(all) enum Value {
  /// The table has no value here.
  Missing
  Number(Double)
  Text(String)
  /// A column of a batch, or something that was computed.
  Tensor(@tf.Tensor)
}

///|
pub impl @tf.TensorContainer for Value with fn tensors(self) {
  match self {
    Tensor(x) => [x]
    _ => []
  }
}

///|
pub impl Element for Value with fn share(self) {
  match self {
    Tensor(x) => Tensor(x.clone())
    x => x
  }
}

///|
/// Numbers become a tensor of floats, where missing values are NaN. Text becomes a tensor
/// of strings, where missing values are empty.
pub impl Batch for Value with fn stack(rows) {
  if rows.iter().any(x => x is Tensor(_)) {
    let tensors = []
    for x in rows {
      tensors.push(x.to_tensor())
    }
    return Tensor(@tf.stack(tensors))
  }
  let has_text = rows.iter().any(x => x is Text(_))
  if has_text && rows.iter().any(x => x is Number(_)) {
    raise InvalidArgument(
      "cannot batch numbers and text; if this is a column of a table, set its dtype to Str",
    )
  }
  if has_text {
    Tensor(@tf.string_tensor(rows.map(x => if x is Text(s) { s } else { "" })))
  } else {
    Tensor(
      @tf.tensor(
        rows.map(x => if x is Number(x) { x } else { @double.not_a_number }),
      ),
    )
  }
}

///|
/// A number or text becomes a scalar.
pub fn Value::to_tensor(self : Value) -> @tf.Tensor raise @tf.TfError {
  match self {
    Missing => @tf.scalar(@double.not_a_number)
    Number(x) => @tf.scalar(x)
    Text(s) => @tf.string_tensor([s], shape=[])
    Tensor(x) => x
  }
}
