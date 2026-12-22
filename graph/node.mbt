// Reading the graphs that tensorflowjs_converter creates: TensorFlow's GraphDef
// messages in their JSON form.

///|
/// The value of an attribute.
priv enum Attr {
  Text(String)
  Number(Double)
  Flag(Bool)
  /// `None` for types without tensors, like resources.
  Type(@tf.DType?)
  /// Dimensions can be -1 for "unknown", and the whole shape `None`.
  Shape(Array[Int32]?)
  /// The name of a function.
  Func(String)
  List(Array[Attr])
}

///|
/// An operation.
priv struct Node {
  name : String
  op : String
  attrs : Map[String, Attr]
  /// The nodes and which of their outputs to take.
  inputs : Array[(Int32, Int32)]
  /// Nodes that must run before this one.
  controls : Array[Int32]
}

///|
/// Numbers of 64 bits are strings in this format.
fn number(json : Json) -> Double? {
  match json {
    Number(x, ..) => Some(x)
    String("NaN") => Some(0.0 / 0.0)
    String("Infinity") => Some(1.0 / 0.0)
    String("-Infinity") => Some(-1.0 / 0.0)
    String(s) => Some(@string.parse_double(s)) catch { _ => None }
    _ => None
  }
}

///|
/// Bytes are base64, or in some files a list of numbers.
fn text(json : Json) -> String raise @tf.TfError {
  let bytes = match json {
    String(s) =>
      @base64.decode(s) catch {
        _ => raise InvalidArgument("Invalid base64 in the graph: \{s}")
      }
    Array(codes) =>
      Bytes::from_array(
        codes.map(c => number(c).unwrap_or(0).to_int().to_byte()),
      )
    _ =>
      raise InvalidArgument(
        "Expected bytes in the graph, but got \{json.stringify()}",
      )
  }
  @utf8.decode_lossy(bytes)
}

///|
/// The type of tensors for a value of TensorFlow's enumeration DataType. Like in
/// tfjs, all integers have 32 bits, and all floating point numbers too.
fn data_type(json : Json) -> @tf.DType? {
  let name = match json {
    String(s) => s
    Number(x, ..) =>
      match x.to_int() {
        1 => "DT_FLOAT"
        2 => "DT_DOUBLE"
        3 => "DT_INT32"
        4 => "DT_UINT8"
        5 => "DT_INT16"
        6 => "DT_INT8"
        7 => "DT_STRING"
        8 => "DT_COMPLEX64"
        9 => "DT_INT64"
        10 => "DT_BOOL"
        14 => "DT_BFLOAT16"
        17 => "DT_UINT16"
        18 => "DT_COMPLEX128"
        19 => "DT_HALF"
        _ => ""
      }
    _ => ""
  }
  match name {
    "DT_FLOAT" | "DT_DOUBLE" | "DT_HALF" | "DT_BFLOAT16" => Some(F32)
    "DT_INT32"
    | "DT_INT64"
    | "DT_INT16"
    | "DT_INT8"
    | "DT_UINT8"
    | "DT_UINT16" => Some(I32)
    "DT_BOOL" => Some(Bool)
    "DT_STRING" => Some(Str)
    "DT_COMPLEX64" | "DT_COMPLEX128" => Some(Complex64)
    _ => None
  }
}

///|
fn shape(json : Json) -> Array[Int32]? {
  match json {
    { "unknownRank": True, .. } => None
    { "dim": Array(dims), .. } =>
      Some(
        dims.map(d => {
          match d {
            { "size": size, .. } => number(size).unwrap_or(-1).to_int()
            _ => 0
          }
        }),
      )
    _ => Some([])
  }
}

///|
/// `None` for kinds of attributes that no operation uses, such as whole tensors.
fn attribute(json : Json) -> Attr? raise @tf.TfError {
  match json {
    { "s": s, .. } => Some(Text(text(s)))
    { "i": x, .. } | { "f": x, .. } => number(x).map(x => Attr::Number(x))
    { "b": b, .. } => Some(Flag(b is True))
    { "type": t, .. } => Some(Type(data_type(t)))
    { "shape": s, .. } => Some(Shape(shape(s)))
    { "func": { "name": String(name), .. }, .. } => Some(Func(name))
    { "list": Object(list), .. } => {
      let items : Array[Attr] = []
      for kind, values in list {
        if values is Array(values) {
          for value in values {
            if attribute(Json::object(Map([(kind, value)]))) is Some(item) {
              items.push(item)
            }
          }
        }
      }
      Some(List(items))
    }
    _ => None
  }
}

///|
/// The outputs of operations that have several with different names. References to
/// them inside of functions use these names.
fn output_names(op : String) -> Array[String] {
  match op {
    "FusedBatchNorm" | "FusedBatchNormV2" | "FusedBatchNormV3" =>
      ["y", "batch_mean", "batch_variance"]
    "ListDiff" => ["out", "idx"]
    "MaxPoolWithArgmax" => ["output", "argmax"]
    "Merge" => ["output", "value_index"]
    "NonMaxSuppressionV4" => ["selected_indices", "valid_outputs"]
    "NonMaxSuppressionV5" =>
      ["selected_indices", "selected_scores", "valid_outputs"]
    "RaggedRange" => ["rt_nested_splits", "rt_dense_values"]
    "SparseFillEmptyRows" =>
      [
        "output_indices", "output_values", "empty_row_indicator", "reverse_index_map",
      ]
    "SparseReshape" => ["output_indices", "output_shape"]
    "StringNGrams" => ["ngrams", "ngrams_splits"]
    "StringSplit" => ["indices", "values", "shape"]
    "Switch" => ["output_false", "output_true"]
    "TensorArrayV3" => ["handle", "flow"]
    "TensorListConcat" | "TensorListConcatV2" => ["tensor", "lengths"]
    "TensorListPopBack" => ["output_handle", "tensor"]
    "TopKV2" => ["values", "indices"]
    "Unique" | "UniqueV2" => ["y", "idx"]
    _ => []
  }
}

///|
/// What is known about an input or output of a graph.
pub struct TensorInfo {
  /// The name of the tensor in the graph.
  name : String
  /// Its name in the signature of the model.
  key : String?
  dtype : @tf.DType?
  /// Dimensions are -1 if they can vary. `None` if even the rank is unknown.
  shape : Array[Int32]?
  /// Set if it is not a tensor, but a resource that the initializer creates.
  priv resource : Double?
}

///|
priv struct Graph {
  nodes : Array[Node]
  names : Map[String, Int32]
  inputs : Array[TensorInfo]
  outputs : Array[TensorInfo]
  /// Plans that were made for earlier executions.
  plans : Map[String, Plan]
  conditional : Map[Int32, Bool]
}

///|
/// Splits a reference to a tensor, `name`, `name:0` or `name:output:0`.
fn split_reference(text : String) -> (String, String, Int32) {
  let parts = text.split(":").map(s => s.to_owned()).collect()
  let index = (s : String) => @string.parse_int(s) catch { _ => 0 }
  match parts {
    [name] => (name, "", 0)
    [name, i] => (name, "", index(i))
    [name, output, i, ..] => (name, output, index(i))
    [] => ("", "", 0)
  }
}

///|
/// Finds a tensor: the index of its node, and which output it is.
fn Graph::find(self : Graph, reference : String) -> (Int32, Int32)? {
  let (name, output, index) = split_reference(reference)
  match self.names.get(name) {
    Some(i) => {
      let node = self.nodes[i]
      let first = match output {
        "" => 0
        // The number of the outputs before it depends on an attribute.
        "output_dense_values" if node.op == "RaggedGather" =>
          match node.attrs.get("OUTPUT_RAGGED_RANK") {
            Some(Number(n)) => n.to_int()
            _ => 1
          }
        _ => output_names(node.op).search(output).unwrap_or(0)
      }
      Some((i, first + index))
    }
    None => None
  }
}

///|
fn field(json : Json, key : String) -> Json? {
  match json {
    Object(fields) => fields.get(key)
    _ => None
  }
}

///|
fn items(json : Json, key : String) -> Array[Json] {
  match field(json, key) {
    Some(Array(items)) => items
    _ => []
  }
}

///|
fn name_of(json : Json, key~ : String = "name") -> String raise @tf.TfError {
  guard field(json, key) is Some(String(name)) else {
    raise InvalidArgument(
      "Invalid graph: expected a \{key} in \{json.stringify()}",
    )
  }
  name
}

///|
/// Creates the nodes of a graph or function, whose arguments become placeholders.
fn read_nodes(
  nodes : Array[Json],
  args : Array[Json],
) -> Graph raise @tf.TfError {
  let graph : Graph = {
    nodes: [],
    names: Map([]),
    inputs: [],
    outputs: [],
    plans: Map([]),
    conditional: Map([]),
  }
  let references = []
  for arg in args {
    let name = name_of(arg)
    let attrs : Map[String, Attr] = Map([])
    if field(arg, "type") is Some(t) {
      attrs["dtype"] = Type(data_type(t))
    }
    graph.names[name] = graph.nodes.length()
    graph.nodes.push({
      name,
      op: "Placeholder",
      attrs,
      inputs: [],
      controls: [],
    })
    references.push([])
  }
  for json in nodes {
    let name = name_of(json)
    let attrs : Map[String, Attr] = Map([])
    if field(json, "attr") is Some(Object(fields)) {
      for key, value in fields {
        if attribute(value) is Some(attr) {
          attrs[key] = attr
        }
      }
    }
    graph.names[name] = graph.nodes.length()
    graph.nodes.push({
      name,
      op: name_of(json, key="op"),
      attrs,
      inputs: [],
      controls: [],
    })
    references.push(items(json, "input"))
  }
  for i, inputs in references {
    let node = graph.nodes[i]
    for input in inputs {
      guard input is String(input) else {
        raise InvalidArgument(
          "Invalid graph: input \{input.stringify()} of \{node.name}",
        )
      }
      let (control, reference) = match input {
        [.. "^", .. rest] => (true, rest.to_owned())
        _ => (false, input)
      }
      guard graph.find(reference) is Some((from, output)) else {
        raise InvalidArgument(
          "Invalid graph: node \{node.name} has the unknown input \{input}",
        )
      }
      if control {
        node.controls.push(from)
      } else {
        node.inputs.push((from, output))
      }
    }
  }
  graph
}

///|
fn Graph::describe(
  self : Graph,
  name : String,
  key? : String,
  info~ : Json = Json::null(),
) -> TensorInfo {
  let attrs = match self.find(name) {
    Some((i, _)) => self.nodes[i].attrs
    None => Map([])
  }
  {
    name,
    key,
    dtype: match (attrs.get("dtype"), field(info, "dtype")) {
      (Some(Type(Some(t))), _) => Some(t)
      (_, Some(t)) => data_type(t)
      _ => None
    },
    shape: match (attrs.get("shape"), field(info, "tensorShape")) {
      (Some(Shape(Some(s))), _) => Some(s)
      (_, Some(s)) => shape(s)
      _ => None
    },
    resource: field(info, "resourceId").bind(number),
  }
}

///|
/// The inputs or outputs of a signature that exist in the graph.
fn Graph::signature_entries(self : Graph, entries : Json?) -> Array[TensorInfo] {
  let r = []
  if entries is Some(Object(entries)) {
    for key, info in entries {
      if field(info, "name") is Some(String(name)) && self.find(name) is Some(_) {
        r.push(self.describe(name, key~, info~))
      }
    }
  }
  r
}

///|
fn read_graph(json : Json, signature : Json?) -> Graph raise @tf.TfError {
  let graph = read_nodes(items(json, "node"), [])
  let signature = signature.unwrap_or(Json::null())
  graph.inputs.append(graph.signature_entries(field(signature, "inputs")))
  graph.outputs.append(graph.signature_entries(field(signature, "outputs")))
  if graph.inputs.is_empty() {
    for node in graph.nodes {
      if node.op.has_prefix("Placeholder") {
        graph.inputs.push(graph.describe(node.name))
      }
    }
  }
  if graph.outputs.is_empty() {
    let used = Array::make(graph.nodes.length(), false)
    for node in graph.nodes {
      for input in node.inputs {
        used[input.0] = true
      }
      for i in node.controls {
        used[i] = true
      }
    }
    for i, node in graph.nodes {
      if !used[i] {
        graph.outputs.push(graph.describe(node.name))
      }
    }
  }
  graph
}

///|
fn read_function(json : Json) -> (String, Graph) raise @tf.TfError {
  let signature = field(json, "signature").unwrap_or(Json::null())
  let args = items(signature, "inputArg")
  let graph = read_nodes(items(json, "nodeDef"), args)
  for arg in args {
    graph.inputs.push(graph.describe(name_of(arg)))
  }
  let results = field(json, "ret").unwrap_or(Json::null())
  for arg in items(signature, "outputArg") {
    let reference = name_of(results, key=name_of(arg))
    guard graph.find(reference) is Some(_) else {
      raise InvalidArgument(
        "Invalid graph: function \{name_of(signature)} returns the unknown \{reference}",
      )
    }
    graph.outputs.push(graph.describe(reference))
  }
  (name_of(signature), graph)
}
