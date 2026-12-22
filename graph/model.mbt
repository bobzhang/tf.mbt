///|
/// A model that was converted from TensorFlow with tensorflowjs_converter. It can only
/// make predictions.
pub struct GraphModel {
  priv graph : Graph
  priv runtime : Runtime
  priv artifacts : @io.ModelArtifacts
  /// The names of the outputs in the original model, if they had a structure.
  output_keys : Array[String]
  /// The versions of TensorFlow that the graph is for.
  version : String
  /// Resources that the initializer created, such as tables.
  priv captured : Map[Double, Item]
}

///|
/// Loads a converted model. For example:
/// `load_graph_model(@io.http("https://example.com/model.json"))`.
///
/// `custom_ops` has implementations for operations that this package does not have, by
/// the names they have in TensorFlow.
pub async fn load_graph_model(
  handler : &@io.IoHandler,
  custom_ops~ : Map[String, CustomOp] = Map([]),
) -> GraphModel {
  GraphModel::from_artifacts(handler.load(), custom_ops~)
}

///|
/// Creates a model from data that is already in memory, see `load_graph_model`.
pub fn GraphModel::from_artifacts(
  artifacts : @io.ModelArtifacts,
  custom_ops~ : Map[String, CustomOp] = Map([]),
) -> GraphModel raise {
  guard artifacts.format != "layers-model" else {
    raise @tf.TfError::Unsupported(
      "a layers-model is not a graph model, use the package `layers` for it",
    )
  }
  guard field(artifacts.topology, "node") is Some(Array(_)) else {
    raise @tf.TfError::InvalidArgument("The model has no graph")
  }
  let metadata = artifacts.extra
    .get("userDefinedMetadata")
    .unwrap_or(Json::null())
  let signature = match field(metadata, "signature") {
    Some(Object(_) as signature) => Some(signature)
    _ => artifacts.extra.get("signature")
  }
  let output_keys = items(metadata, "structuredOutputKeys").filter_map(key => {
    if key is String(key) {
      Some(key)
    } else {
      None
    }
  })
  let graph = read_graph(artifacts.topology, signature)
  let runtime : Runtime = {
    weights: Map([]),
    functions: read_functions(artifacts.topology),
    tables: Map([]),
    custom: custom_ops,
  }
  let versions = field(artifacts.topology, "versions").unwrap_or(Json::null())
  let version = (key : String) => {
    match field(versions, key).bind(number) {
      Some(x) => x.to_int().to_string()
      None => "0"
    }
  }
  let model = {
    graph,
    runtime,
    artifacts,
    output_keys,
    version: "\{version("producer")}.\{version("minConsumer")}",
    captured: Map([]),
  }
  errdefer model.dispose()
  let weights = @io.decode_weights(
    artifacts.weight_data,
    artifacts.weight_specs,
  )
  for name, x in weights {
    runtime.weights[name] = x.keep()
  }
  if artifacts.extra.get("modelInitializer") is Some(json) &&
    field(json, "node") is Some(_) {
    model.initialize(json, artifacts.extra.get("initializerSignature"))
  }
  model
}

///|
fn read_functions(graph : Json) -> Map[String, Graph] raise @tf.TfError {
  let functions : Map[String, Graph] = Map([])
  let library = field(graph, "library").unwrap_or(Json::null())
  for json in items(library, "function") {
    let (name, function) = read_function(json)
    functions[name] = function
  }
  functions
}

///|
/// Runs the graph that fills tables. Both graphs share the weights and tables.
fn GraphModel::initialize(
  self : GraphModel,
  json : Json,
  signature : Json?,
) -> Unit raise {
  let graph = read_graph(json, None)
  let runtime = { ..self.runtime, functions: read_functions(json), }
  // For every resource, the output that is its handle.
  let resources : Array[(Double, String)] = []
  if signature is Some(signature) &&
    field(signature, "outputs") is Some(Object(entries)) {
    for key, info in entries {
      let name = match field(info, "name") {
        Some(String(name)) if graph.find(name) is Some(_) => name
        _ => key
      }
      if field(info, "resourceId").bind(number) is Some(id) {
        resources.push((id, name))
      }
    }
  }
  let names = if resources.is_empty() {
    graph.outputs.map(info => info.name)
  } else {
    resources.map(r => r.1)
  }
  let arena : Arena = { tensors: [], }
  let outputs = find_outputs(graph, names)
  let results = runtime.execute(graph, [], [], outputs, arena)
  for i, item in results {
    if i < resources.length() {
      self.captured[resources[i].0] = match item {
        Tensor(x) => Tensor(x.keep())
        item => item
      }
    } else {
      item.dispose()
    }
  }
  dispose_all(tensors(arena.tensors))
}

///|
/// The inputs, in the order that `predict` expects.
pub fn GraphModel::inputs(self : GraphModel) -> Array[TensorInfo] {
  self.graph.inputs.filter(info => {
    !(info.resource is Some(id) && self.captured.contains(id))
  })
}

///|
/// The outputs, in the order of the results of `predict`.
pub fn GraphModel::outputs(self : GraphModel) -> Array[TensorInfo] {
  self.graph.outputs
}

///|
/// The constants of the graph.
pub fn GraphModel::weights(self : GraphModel) -> Map[String, @tf.Tensor] {
  self.runtime.weights
}

///|
/// The metadata that was added when the model was converted.
pub fn GraphModel::metadata(self : GraphModel) -> Json? {
  self.artifacts.extra.get("userDefinedMetadata")
}

///|
/// Frees the weights and tables.
pub fn GraphModel::dispose(self : GraphModel) -> Unit {
  for _, x in self.runtime.weights {
    x.dispose()
  }
  for _, table in self.runtime.tables {
    table.clear()
  }
  for _, item in self.captured {
    item.dispose()
  }
}

///|
/// Saves the model without changes.
pub async fn GraphModel::save(
  self : GraphModel,
  handler : &@io.IoHandler,
) -> Unit {
  handler.save(self.artifacts)
}

///|
/// Finds tensors by their names in the graph.
fn find_outputs(
  graph : Graph,
  names : Array[String],
) -> Array[(Int32, Int32)] raise @tf.TfError {
  names.map(fn(name) raise @tf.TfError {
    let name = match graph.outputs.iter().find_first(o => o.key == Some(name)) {
      Some(output) => output.name
      None => name
    }
    guard graph.find(name) is Some(output) else {
      raise InvalidArgument("The output '\{name}' is not found in the graph")
    }
    output
  })
}

///|
fn check_input(
  node : Node,
  info : TensorInfo,
  x : @tf.Tensor,
) -> Unit raise @tf.TfError {
  if info.shape is Some(shape) {
    let ok = shape.length() == x.rank() &&
      shape.mapi((i, d) => d < 0 || d == x.shape[i]).all(ok => ok)
    guard ok else {
      raise ShapeMismatch(
        "The shape of dict['\{node.name}'] provided in model.execute(dict) must be \{show(info.shape)}, but was \{show(Some(x.shape))}",
      )
    }
  }
  if info.dtype is Some(dtype) {
    guard dtype == x.dtype else {
      raise InvalidArgument(
        "The dtype of dict['\{node.name}'] provided in model.execute(dict) must be \{dtype.name()}, but was \{x.dtype.name()}",
      )
    }
  }
}

///|
/// The nodes to replace, and their values.
fn GraphModel::feeds(
  self : GraphModel,
  inputs : Map[String, @tf.Tensor],
) -> (Array[(Int32, Int32)], Array[Item]) raise @tf.TfError {
  let feeds = []
  let values = []
  for name, x in inputs {
    let by_key = self.graph.inputs.iter().find_first(i => i.key == Some(name))
    let reference = match by_key {
      Some(info) => info.name
      None => name
    }
    guard self.graph.find(reference) is Some(feed) else {
      raise InvalidArgument(
        "The dict provided in model.execute(dict) has the key \{name}, which is not part of the graph",
      )
    }
    let node = self.graph.nodes[feed.0]
    if node.op.has_prefix("Placeholder") {
      check_input(node, self.graph.describe(node.name), x)
    }
    feeds.push(feed)
    values.push(Item::Tensor(x))
  }
  for info in self.graph.inputs {
    if info.resource is Some(id) &&
      self.captured.get(id) is Some(item) &&
      self.graph.find(info.name) is Some(feed) {
      feeds.push(feed)
      values.push(item)
    }
  }
  (feeds, values)
}

///|
/// Checks the results and frees what is left of an execution.
fn collect(results : Array[Item]) -> Array[@tf.Tensor] raise @tf.TfError {
  results.map(fn(item) raise @tf.TfError {
    guard item is Tensor(x) else {
      dispose_all(results)
      raise InvalidArgument("an output is not a tensor, but a list or resource")
    }
    x
  })
}

///|
/// Computes any tensors in the graph. `inputs` and `outputs` are names in the graph, or
/// in the signature of the model. It is possible to give values for any nodes, not only
/// those that are inputs of the model.
///
/// Without `outputs`, the result has the outputs of the model.
pub fn GraphModel::execute(
  self : GraphModel,
  inputs : Map[String, @tf.Tensor],
  outputs? : Array[String],
) -> Array[@tf.Tensor] raise {
  let names = outputs.unwrap_or(self.graph.outputs.map(info => info.name))
  let outputs = find_outputs(self.graph, names)
  let (feeds, values) = self.feeds(inputs)
  let arena : Arena = { tensors: [], }
  defer dispose_all(tensors(arena.tensors))
  collect(self.runtime.execute(self.graph, feeds, values, outputs, arena))
}

///|
/// Like `execute`, but without blocking when the graph depends on results that the
/// device is still computing, such as the condition of a loop.
pub async fn GraphModel::execute_async(
  self : GraphModel,
  inputs : Map[String, @tf.Tensor],
  outputs? : Array[String],
) -> Array[@tf.Tensor] {
  let names = outputs.unwrap_or(self.graph.outputs.map(info => info.name))
  let outputs = find_outputs(self.graph, names)
  let (feeds, values) = self.feeds(inputs)
  let arena : Arena = { tensors: [], }
  defer dispose_all(tensors(arena.tensors))
  collect(self.runtime.execute_async(self.graph, feeds, values, outputs, arena))
}

///|
fn GraphModel::name_inputs(
  self : GraphModel,
  inputs : Array[@tf.Tensor],
) -> Map[String, @tf.Tensor] raise @tf.TfError {
  let infos = self.inputs()
  guard infos.length() == inputs.length() else {
    raise InvalidArgument(
      "Input tensor count mismatch, the graph model has \{infos.length()} non-resource placeholders, while there are \{inputs.length()} input tensors provided.",
    )
  }
  let r : Map[String, @tf.Tensor] = Map([])
  for i, info in infos {
    r[info.name] = inputs[i]
  }
  r
}

///|
/// Computes the outputs of the model, in the order of `inputs()` and `outputs()`.
pub fn GraphModel::predict(
  self : GraphModel,
  inputs : Array[@tf.Tensor],
) -> Array[@tf.Tensor] raise {
  self.execute(self.name_inputs(inputs))
}

///|
/// Like `predict`, but without blocking, see `execute_async`.
pub async fn GraphModel::predict_async(
  self : GraphModel,
  inputs : Array[@tf.Tensor],
) -> Array[@tf.Tensor] {
  self.execute_async(self.name_inputs(inputs))
}

///|
/// Gives the results of `predict` the names they had in the original model.
pub fn GraphModel::name_outputs(
  self : GraphModel,
  outputs : Array[@tf.Tensor],
) -> Map[String, @tf.Tensor] {
  let r : Map[String, @tf.Tensor] = Map([])
  for i, x in outputs {
    let name = match self.output_keys.get(i) {
      Some(name) => name
      None => {
        let info = self.graph.outputs[i]
        info.key.unwrap_or(info.name)
      }
    }
    r[name] = x
  }
  r
}
