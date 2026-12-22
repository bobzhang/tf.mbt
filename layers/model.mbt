///|
priv struct Training {
  optimizer : @tf.Optimizer
  losses : Array[Loss]
  metrics : Array[Metric]
}

///|
/// A graph of layers that can be trained.
pub struct Model {
  name : String
  inputs : Array[Symbol]
  outputs : Array[Symbol]
  /// All layers, each of them after those it depends on.
  layers : Array[Layer]
  /// The applications of the layers in the order of their computation.
  priv nodes : Array[Node]
  /// Whether it was made by `sequential`.
  priv chain : Bool
  priv mut training : Training?
  /// Anything to be saved together with the model.
  mut metadata : Json?
}

///|
/// The model computing `outputs` from `inputs`.
pub fn model(
  inputs : Array[Symbol],
  outputs : Array[Symbol],
  name~ : String = unique_name("model"),
) -> Model raise @tf.TfError {
  let nodes : Array[Node] = []
  // In the order in which they are reached from the outputs.
  let layers : Array[Layer] = []
  let seen : Set[Int32] = Set([])
  let by_name : Map[String, Layer] = Map([])
  for s in inputs {
    seen.insert(s.id)
  }
  fn visit(s : Symbol) -> Unit raise @tf.TfError {
    if seen.contains(s.id) {
      return
    }
    guard s.source is Output(node) else {
      raise InvalidArgument(
        "Graph disconnected: an input of shape \{show_shape(s.shape)} is missing from the inputs of the model",
      )
    }
    let layer = node.layer
    match by_name.get(layer.name) {
      Some(other) =>
        if !physical_equal(other.weights, layer.weights) {
          raise InvalidArgument(
            "There are different layers with the name \{layer.name} in the model. All layer names should be unique.",
          )
        }
      None => {
        by_name[layer.name] = layer
        layers.push(layer)
      }
    }
    for source in node.inputs {
      visit(source)
    }
    for output in node.outputs {
      seen.insert(output.id)
    }
    nodes.push(node)
  }

  for s in outputs {
    visit(s)
  }
  {
    name,
    inputs,
    outputs,
    layers: by_depth(layers, nodes),
    nodes,
    chain: false,
    training: None,
    metadata: None,
  }
}

///|
/// Sorts layers by the length of the longest path to an output, starting with the
/// longest. tfjs has the same order, and saved states of optimizers depend on it.
fn by_depth(layers : Array[Layer], nodes : Array[Node]) -> Array[Layer] {
  let layer_depths : Map[String, Int32] = Map([])
  // By the id of the first output.
  let node_depths : Map[Int32, Int32] = Map([])
  for node in nodes.rev() {
    let depth = @cmp.maximum(
      node_depths.get_or_default(node.outputs[0].id, 0),
      layer_depths.get_or_default(node.layer.name, 0),
    )
    layer_depths[node.layer.name] = depth
    for s in node.inputs {
      if s.source is Output(source) {
        let id = source.outputs[0].id
        node_depths[id] = @cmp.maximum(
          node_depths.get_or_default(id, 0),
          depth + 1,
        )
      }
    }
  }
  let sorted = layers.mapi((i, layer) => (-layer_depths[layer.name], i, layer))
  sorted.sort_by((a, b) => if a.0 != b.0 { a.0 - b.0 } else { a.1 - b.1 })
  sorted.map(entry => entry.2)
}

///|
/// A model that applies layers one after the other. `input_shape` does not include
/// the batch size, which only has to be given for stateful recurrent layers.
pub fn sequential(
  layers : Array[Layer],
  input_shape~ : Array[Int32],
  batch_size~ : Int32 = -1,
  dtype~ : @tf.DType = F32,
  name~ : String = unique_name("sequential"),
) -> Model raise @tf.TfError {
  let x = input(input_shape, batch_size~, dtype~)
  let mut y = x
  for layer in layers {
    y = layer.apply(y)
  }
  { ..model([x], [y], name~), chain: true, }
}

///|
/// The layer with a name.
pub fn Model::layer(self : Model, name : String) -> Layer raise @tf.TfError {
  guard self.layers.iter().find_first(l => l.name == name) is Some(layer) else {
    raise InvalidArgument("No such layer: \{name}")
  }
  layer
}

///|
/// The output of a layer of the model, to build other models that use a part of this
/// one. The first output of the first application of the layer is
/// `application=0, output=0`.
///
/// ```mbt nocheck
/// let features = model([trained.inputs[0]], [trained.output_of("conv")])
/// ```
pub fn Model::output_of(
  self : Model,
  layer : String,
  application~ : Int32 = 0,
  output~ : Int32 = 0,
) -> Symbol raise @tf.TfError {
  self.layer(layer) |> ignore
  let nodes = self.nodes.filter(node => node.layer.name == layer)
  guard nodes.get(application) is Some(node) &&
    node.outputs.get(output) is Some(symbol) else {
    raise InvalidArgument(
      "Layer \{layer} has no output \{output} of application \{application}",
    )
  }
  symbol
}

///|
/// Sets data to be saved together with the model.
pub fn Model::set_metadata(self : Model, metadata : Json?) -> Unit {
  self.metadata = metadata
}

///|
/// Computes the outputs for a single batch. Unlike `predict`, this can be
/// differentiated.
pub fn Model::call(
  self : Model,
  inputs : Array[@tf.Tensor],
  training~ : Bool = false,
) -> Array[@tf.Tensor] raise @tf.TfError {
  self.call_masked(inputs, { training, masks: inputs.map(_ => None), })
}

///|
fn Model::call_masked(
  self : Model,
  inputs : Array[@tf.Tensor],
  context : Context,
) -> Array[@tf.Tensor] raise @tf.TfError {
  guard inputs.length() == self.inputs.length() else {
    raise InvalidArgument(
      "The model expects \{self.inputs.length()} input(s), but got \{inputs.length()}",
    )
  }
  for i, x in inputs {
    let expected = self.inputs[i].shape
    guard x.rank() == expected.length() &&
      x.shape.mapi((d, n) => expected[d] < 0 || expected[d] == n).all(ok => ok) else {
      raise ShapeMismatch(
        "Error when checking input: expected shape \{show_shape(expected)}, but got \{show_shape(x.shape)}",
      )
    }
  }
  @tf.tidy(() => {
    let values : Map[Int32, (@tf.Tensor, @tf.Tensor?)] = Map([])
    for i, x in inputs {
      values[self.inputs[i].id] = (x, context.masks[i])
    }
    for node in self.nodes {
      let layer = node.layer
      let xs = node.inputs.map(s => values[s.id].0)
      let masks = node.inputs.map(s => values[s.id].1)
      let ys = (layer.run)(layer, xs, { training: context.training, masks, })
      let masks = layer.output_masks(xs, masks, ys.length())
      for i, s in node.outputs {
        values[s.id] = (ys[i], masks[i])
      }
    }
    self.outputs.map(s => values[s.id].0)
  })
}

///|
/// Uses the model with its weights as a layer of another one.
pub fn Model::as_layer(self : Model) -> Layer {
  Layer::multi(
    "model",
    name=self.name,
    children=self.layers,
    scope=Separate,
    class_name=self.class_name(),
    config=() => self.config(),
    (_, shapes) => {
      self.outputs.map(s => [shapes[0][0]] + s.shape[1:].to_owned())
    },
    (_, xs, context) => self.call_masked(xs, context),
  )
}

///|
/// Forgets the states of stateful recurrent layers, before a new batch of sequences
/// that does not continue the last one.
pub fn Model::reset_states(self : Model) -> Unit {
  for layer in self.layers {
    layer.reset_states()
  }
}

///|
/// All weights, in the order of the layers.
pub fn Model::weights(self : Model) -> Array[Weight] {
  let all = []
  for layer in self.layers {
    all.append(layer.weights())
  }
  all
}

///|
pub fn Model::trainable_weights(self : Model) -> Array[Weight] {
  let all = []
  for layer in self.layers {
    all.append(layer.trainable_weights())
  }
  all
}

///|
/// Copies the values into the weights, which are ordered as in `Model::weights`.
pub fn Model::set_weights(
  self : Model,
  values : Array[@tf.Tensor],
) -> Unit raise @tf.TfError {
  let weights = self.weights()
  guard weights.length() == values.length() else {
    raise InvalidArgument(
      "The model has \{weights.length()} weights, but got \{values.length()} values",
    )
  }
  for i, w in weights {
    guard w.variable.shape() == values[i].shape else {
      raise ShapeMismatch(
        "Weight \{w.name} has shape \{show_shape(w.variable.shape())}, but got \{show_shape(values[i].shape)}",
      )
    }
  }
  for i, w in weights {
    w.variable.assign(values[i])
  }
}

///|
/// The values of all weights, for `Model::load_weights`.
pub fn Model::save_weights(self : Model) -> Json raise @tf.TfError {
  let weights : Array[Json] = []
  for w in self.weights() {
    weights.push({
      "name": w.name,
      "shape": w.variable.shape(),
      "values": w.variable.value().data(),
    })
  }
  Json::array(weights)
}

///|
/// Restores weights saved from a model with the same layers.
pub fn Model::load_weights(self : Model, json : Json) -> Unit raise @tf.TfError {
  let invalid = @tf.TfError::InvalidArgument("invalid weights")
  guard json is Array(items) else { raise invalid }
  @tf.tidy(() => {
    let values = []
    for item in items {
      guard item is { "shape": Array(dims), "values": Array(numbers), .. } else {
        raise invalid
      }
      let numbers_of = (items : Array[Json]) => {
        items.map(x => {
          match x {
            Number(n, ..) => n
            _ => raise invalid
          }
        })
      }
      let shape = numbers_of(dims).map(d => d.to_int())
      values.push(@tf.tensor(numbers_of(numbers), shape~))
    }
    self.set_weights(values)
  })
}

///|
/// A table of the layers with their output shapes and numbers of parameters.
pub fn Model::summary(self : Model) -> String {
  let out = StringBuilder()
  let row = (a : String, b : String, c : String) => {
    out.write_string("\{a.pad_end(28, ' ')} \{b.pad_end(22, ' ')} \{c}\n")
  }
  let count = (ws : Array[Weight]) => {
    ws.fold(init=0, (n, w) => n + total(w.variable.shape()[:]))
  }
  row("Layer", "Output shape", "Params")
  for s in self.inputs {
    if s.source is Input(name~, ..) {
      row(name, show_shape(s.shape), "0")
    }
  }
  let seen : Set[String] = Set([])
  for node in self.nodes {
    let layer = node.layer
    let params = if seen.contains(layer.name) {
      "(shared)"
    } else {
      count(layer.weights()).to_string()
    }
    seen.insert(layer.name)
    row(layer.name, show_shape(node.outputs[0].shape), params)
  }
  let all = count(self.weights())
  let trainable = count(self.trainable_weights())
  out.write_string("Total params: \{all}\n")
  out.write_string("Trainable params: \{trainable}\n")
  out.write_string("Non-trainable params: \{all - trainable}\n")
  out.to_string()
}

///|
/// Frees the weights and the state of the optimizer.
pub fn Model::dispose(self : Model) -> Unit {
  self.reset_states()
  for w in self.weights() {
    w.variable.dispose()
  }
  if self.training is Some(t) {
    t.optimizer.dispose()
  }
}
