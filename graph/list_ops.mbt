// Operations on lists, arrays and tables of tensors.

///|
fn OpCall::tensor_list(self : OpCall) -> TensorList raise @tf.TfError {
  guard self.item(0) is List(list) else {
    raise InvalidArgument("the input is not a tensor list")
  }
  list
}

///|
fn OpCall::tensor_array(self : OpCall) -> TensorArray raise @tf.TfError {
  guard self.item(0) is Array(array) else {
    raise InvalidArgument("the input is not a tensor array")
  }
  array
}

///|
fn OpCall::table(self : OpCall) -> HashTable raise @tf.TfError {
  guard self.item(0) is Table(table) else {
    raise InvalidArgument("the input is not a table")
  }
  table
}

///|
/// Checks that the elements have the type that the operation expects.
fn OpCall::check_elements(
  self : OpCall,
  actual : @tf.DType,
  key : String,
) -> Unit raise @tf.TfError {
  if self.dtype(key) is Some(expected) {
    check_type(expected, actual)
  }
}

///|
fn on_list(f : (OpCall, TensorList) -> Array[Item] raise) -> Run? {
  Some(c => {
    let list = c.tensor_list()
    c.check_elements(list.dtype, "element_dtype")
    f(c, list)
  })
}

///|
fn on_array(f : (OpCall, TensorArray) -> Array[Item] raise) -> Run? {
  Some(c => {
    let array = c.tensor_array()
    c.check_elements(array.dtype, "dtype")
    f(c, array)
  })
}

///|
fn new_list(c : OpCall, size~ : Int32, limit~ : Int32) -> Array[Item] raise {
  guard c.dtype("element_dtype") is Some(dtype) else {
    raise @tf.TfError::Unsupported("lists of lists are not supported")
  }
  let shape = c.shape_at(0)
  [List({ items: @vector.Vector::make(size, None), dtype, shape, limit, })]
}

///|
fn find_list_op(name : String) -> Run? {
  match name {
    "EmptyTensorList" => Some(c => new_list(c, size=0, limit=c.int_at(1)))
    "TensorListReserve" => Some(c => new_list(c, size=c.int_at(1), limit=-1))
    "TensorListFromTensor" =>
      Some(c => {
        let x = c.input(0)
        guard x.rank() > 0 else {
          raise @tf.TfError::ShapeMismatch(
            "Tensor must be at least a vector, but saw shape: []",
          )
        }
        let dtype = c.dtype("element_dtype").unwrap_or(x.dtype)
        let shape = c.shape_at(1)
        let rows = if x.shape[0] == 0 { [] } else { x.unstack() }
        [List(TensorList::from_tensors(rows, dtype, shape, c.arena))]
      })
    "TensorListScatter" | "TensorListScatterV2" =>
      Some(c => {
        let x = c.input(0)
        let indices = c.ints_at(1)
        let shape = c.shape_at(2)
        let count = if c.length() > 3 { c.int_at(3) } else { -1 }
        guard x.rank() > 0 && indices.length() == x.shape[0] else {
          raise @tf.TfError::ShapeMismatch(
            "Expected len(indices) == tensor.shape[0], but saw: \{indices.length()} vs. \{show(Some(x.shape))}",
          )
        }
        let size = if count >= 0 {
          count
        } else {
          indices.fold(init=0, (n, i) => if i >= n { i + 1 } else { n })
        }
        let mut list : TensorList = {
          items: @vector.Vector::make(size, None),
          dtype: x.dtype,
          shape,
          limit: -1,
        }
        if size > 0 {
          for k, row in x.unstack() {
            list = list.set(indices[k], row, c.arena)
          }
        }
        [List(list)]
      })
    "TensorListSplit" =>
      Some(c => {
        let x = c.input(0)
        let shape = c.shape_at(1)
        let rows = split_rows(x, c.ints_at(2))
        // The shape is that of the pieces, with their length.
        [List(TensorList::from_tensors(rows, x.dtype, shape, c.arena))]
      })
    "TensorListGather" =>
      on_list((c, list) => [Tensor(list.gather(c.ints_at(1), c.shape_at(2)))])
    "TensorListGetItem" =>
      on_list((c, list) => [Tensor(list.get(c.int_at(1), c.shape_at(2)))])
    "TensorListSetItem" =>
      on_list((c, list) => [List(list.set(c.int_at(1), c.input(2), c.arena))])
    "TensorListStack" =>
      on_list((c, list) => {
        let count = c.int("num_elements", default=-1)
        guard count < 0 || count == list.length() else {
          raise @tf.TfError::InvalidArgument(
            "Operation expected a list with \{count} elements but got a list with \{list.length()} elements.",
          )
        }
        [Tensor(list.stack(c.shape_at(1)))]
      })
    "TensorListConcat" | "TensorListConcatV2" =>
      on_list((c, list) => {
        let shape = if c.length() > 1 {
          c.shape_at(1)
        } else {
          c.shape("element_shape")
        }
        let (x, lengths) = list.concat(shape)
        [Tensor(x), Tensor(ints_tensor(lengths))]
      })
    "TensorListPushBack" =>
      on_list((c, list) => [List(list.push(c.input(1), c.arena))])
    "TensorListPopBack" =>
      on_list((c, list) => {
        let (list, last) = list.pop(c.shape_at(1))
        [List(list), Tensor(last)]
      })
    "TensorListLength" =>
      on_list((_, list) => [Tensor(@tf.tensor(list.length()))])
    "TensorListResize" => on_list((c, list) => [List(list.resize(c.int_at(1)))])
    "TensorArrayV3" =>
      Some(c => {
        guard c.dtype("dtype") is Some(dtype) else {
          raise @tf.TfError::Unsupported("the type of the elements is unknown")
        }
        let array : TensorArray = {
          name: c.text("tensor_array_name", default=c.name),
          dtype,
          shape: c.shape("element_shape"),
          items: Array::make(c.int_at(0), None),
          cleared: Map([]),
          dynamic_size: c.flag("dynamic_size"),
          clear_after_read: c.flag("clear_after_read", default=true),
          uniform: c.flag("identical_element_shapes"),
          closed: false,
        }
        [Array(array), Tensor(@tf.scalar(1))]
      })
    // The result of writing only orders the operations: it is the "flow". Like in
    // tfjs, it can be used as the array.
    "TensorArrayWriteV3" =>
      on_array((c, array) => {
        array.write(c.int_at(1), c.input(2), c.arena)
        [Array(array)]
      })
    "TensorArrayReadV3" =>
      on_array((c, array) => [Tensor(array.read(c.int_at(1)).clone())])
    "TensorArrayGatherV3" =>
      on_array((c, array) => [Tensor(array.gather(c.ints_at(1)))])
    "TensorArrayScatterV3" =>
      on_array((c, array) => {
        let x = c.input(2)
        let indices = c.ints_at(1)
        if indices.length() > 0 {
          array.write_all(indices, x.unstack(), c.arena)
        }
        [Array(array)]
      })
    "TensorArrayConcatV3" =>
      on_array((_, array) => {
        let xs = Array::makei(array.items.length(), i => array.read(i))
        let lengths = ints_tensor(xs.map(x => x.shape[0]))
        [Tensor(@tf.concat(xs)), Tensor(lengths)]
      })
    "TensorArraySplitV3" =>
      on_array((c, array) => {
        let lengths = c.ints_at(2)
        guard array.dynamic_size || lengths.length() == array.items.length() else {
          raise @tf.TfError::ShapeMismatch(
            "TensorArray's size is not equal to the size of lengths (\{array.items.length()} vs. \{lengths.length()}), and the TensorArray is not marked as dynamically resizeable",
          )
        }
        let rows = split_rows(c.input(1), lengths)
        let indices = Array::makei(rows.length(), i => i)
        array.write_all(indices, rows, c.arena)
        [Array(array)]
      })
    "TensorArraySizeV3" =>
      on_array((_, array) => [Tensor(@tf.tensor(array.items.length()))])
    "TensorArrayCloseV3" =>
      on_array((_, array) => {
        array.items.clear()
        array.closed = true
        []
      })
    "HashTable" | "HashTableV2" =>
      Some(c => {
        // Tables stay with the model. The initializer and the graph find the same
        // one under their name.
        let name = match c.text("shared_name") {
          "" => c.name
          name => name
        }
        let table = match (c.tables.get(c.name), c.tables.get(name)) {
          (Some(table), _) | (_, Some(table)) => table
          _ => {
            guard c.dtype("key_dtype") is Some(key_type) &&
              c.dtype("value_dtype") is Some(value_type) else {
              raise @tf.TfError::Unsupported(
                "the types of the table are unknown",
              )
            }
            { key_type, value_type, rows: Map([]), values: None, }
          }
        }
        c.tables[c.name] = table
        c.tables[name] = table
        [Table(table)]
      })
    "InitializeTable"
    | "InitializeTableV2"
    | "LookupTableImport"
    | "LookupTableImportV2" =>
      Some(c => {
        let table = c.table()
        table.import_(c.host_input(1), c.host_input(2))
        [Table(table)]
      })
    "LookupTableFind" | "LookupTableFindV2" =>
      Some(c => {
        let table = c.table()
        [Tensor(table.find(c.host_input(1), c.input(2)))]
      })
    "LookupTableSize" | "LookupTableSizeV2" =>
      Some(c => [Tensor(@tf.tensor(c.table().rows.length()))])
    _ => None
  }
}
