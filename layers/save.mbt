// Saving models in the format of tfjs, which is based on that of Keras.

///|
fn Model::class_name(self : Model) -> String {
  if self.chain {
    "Sequential"
  } else {
    "Model"
  }
}

///|
fn input_config(
  name : String,
  shape : Array[Int32],
  dtype : @tf.DType,
) -> Map[String, Json] {
  {
    "batch_input_shape": shape_json(shape),
    "dtype": dtype.name(),
    "sparse": false,
    "name": name,
  }
}

///|
/// Nested models have an application of their own, which comes first.
fn first_node(class_name : String) -> Int32 {
  if class_name is ("Model" | "Functional" | "Sequential") {
    1
  } else {
    0
  }
}

///|
fn Model::config(self : Model) -> Map[String, Json] raise @tf.TfError {
  let layers : Array[Json] = []
  if self.chain && self.inputs is [{ source: Input(dtype~, ..), shape, .. }] {
    for i, node in self.nodes {
      let json = node.layer.to_json()
      if i == 0 && json is { "config": Object(config), .. } {
        config["batch_input_shape"] = shape_json(shape)
        config["dtype"] = Json::string(dtype.name())
      }
      layers.push(json)
    }
    return { "name": self.name, "layers": Json::array(layers) }
  }
  // Where symbols come from: the layer, its application and the output.
  let origins : Map[Int32, Array[Json]] = Map([])
  for s in self.inputs {
    guard s.source is Input(name~, dtype~) else {
      raise Unsupported(
        "models whose inputs are the outputs of layers cannot be saved",
      )
    }
    origins[s.id] = [name, 0, 0]
    layers.push({
      "name": name,
      "class_name": "InputLayer",
      "config": Json::object(input_config(name, s.shape, dtype)),
      "inbound_nodes": Json::array([]),
    })
  }
  let applications : Map[String, Array[Json]] = Map([])
  for node in self.nodes {
    let layer = node.layer
    let all = applications.get_or_init(layer.name, () => [])
    let index = first_node(layer.class_name) + all.length()
    for i, s in node.outputs {
      origins[s.id] = [layer.name, index, i]
    }
    let mut kwargs = Map([])
    let mut references = node.inputs.map(s => origins[s.id])
    if layer.arguments is Some(f) {
      let (names, options) = f(references.length())
      kwargs = options
      for i, name in names {
        kwargs[name] = Json::array(references[i + 1])
      }
      references = [references[0]]
    }
    all.push(
      Json::array(
        references.map(r => Json::array(r + [Json::object(kwargs.copy())])),
      ),
    )
  }
  for layer in self.layers {
    guard layer.to_json() is Object(json) else { continue }
    json["name"] = Json::string(layer.name)
    json["inbound_nodes"] = Json::array(applications[layer.name])
    layers.push(Json::object(json))
  }
  let all = (symbols : Array[Symbol]) => {
    Json::array(symbols.map(s => Json::array(origins[s.id])))
  }
  {
    "name": self.name,
    "layers": Json::array(layers),
    "input_layers": all(self.inputs),
    "output_layers": all(self.outputs),
  }
}

///|
/// The structure of the model without its weights, for `model_from_json`. Keras and
/// tfjs can read it, too.
pub fn Model::to_json(self : Model) -> Json raise @tf.TfError {
  {
    "class_name": self.class_name(),
    "config": Json::object(self.config()),
    "keras_version": "tfjs-layers 4.22.0",
    "backend": "tensor_flow.js",
  }
}

///|
/// All weights with the names they have in saved models, such as `dense_1/kernel`. The
/// trainable ones come first, like in tfjs.
pub fn Model::named_weights(
  self : Model,
) -> Map[String, Weight] raise @tf.TfError {
  let trainable = self.trainable_weights()
  let all : Map[String, Weight] = Map([])
  let others = []
  let add = (name : String, weight : Weight) => {
    guard !all.contains(name) else {
      raise @tf.TfError::InvalidArgument("Duplicate weight name: \{name}")
    }
    all[name] = weight
  }
  for layer in self.layers {
    for pair in layer.named_weights(path=layer.name) {
      if trainable.any(w => physical_equal(w.variable, pair.1.variable)) {
        add(pair.0, pair.1)
      } else {
        others.push(pair)
      }
    }
  }
  for pair in others {
    add(pair.0, pair.1)
  }
  all
}

///|
/// Finds the weight for a name written by some version of Keras.
fn find_weight(all : Map[String, Weight], name : String) -> String? {
  if all.contains(name) {
    return Some(name)
  }
  // Newer versions add the cell: layer_name/cell_name/weight_name.
  let parts = name.split("/").map(s => s.to_owned()).collect()
  let n = parts.length()
  if n > 2 {
    let short = (parts[:n - 2].to_owned() + [parts[n - 1]]).join("/")
    if all.contains(short) {
      return Some(short)
    }
  }
  None
}

///|
/// Sets weights by their names. If `strict`, there must be a value for every weight of
/// the model, and no others.
pub fn Model::load_named_weights(
  self : Model,
  values : Map[String, @tf.Tensor],
  strict~ : Bool = true,
) -> Unit raise @tf.TfError {
  let missing = self.named_weights()
  let updates = []
  for name, value in values {
    match find_weight(missing, name) {
      Some(key) => {
        let weight = missing[key]
        guard weight.variable.shape() == value.shape else {
          raise ShapeMismatch(
            "Weight \{name} has shape \{show_shape(weight.variable.shape())}, but got \{show_shape(value.shape)}",
          )
        }
        updates.push((weight, value))
        missing.remove(key)
      }
      None =>
        if strict {
          raise InvalidArgument(
            "Provided weight data has no target variable: \{name}",
          )
        }
    }
  }
  guard !strict || missing.is_empty() else {
    raise InvalidArgument(
      "\{missing.length()} weights are not set: \{missing.keys().collect().join(", ")}",
    )
  }
  for update in updates {
    update.0.variable.assign(update.1)
  }
}

///|
fn Training::json(self : Training) -> Json raise @tf.TfError {
  let (class_name, config) = self.optimizer.config()
  let losses = self.losses.map(l => Json::string(l.id()))
  {
    "loss": if losses is [loss] {
      loss
    } else {
      Json::array(losses)
    },
    "metrics": Json::array(self.metrics.map(m => Json::string(m.id()))),
    "optimizer_config": class_json(class_name, config),
  }
}

///|
fn load_training(json : Json) -> Training raise @tf.TfError {
  let c = Config::new("the training config", json)
  for key in ["weighted_metrics", "loss_weights", "sample_weight_mode"] {
    c.reject(key, json => json is Array([]))
  }
  fn names(key : String) -> Array[String] raise @tf.TfError {
    match c.get(key) {
      None => []
      Some(String(s)) => [s]
      Some(Array(items)) =>
        items.map(item => {
          guard item is String(s) else { raise c.wrong(key, "a list of names") }
          s
        })
      _ => raise @tf.TfError::Unsupported("\{key} by the name of outputs")
    }
  }

  let optimizer = match c.get("optimizer_config") {
    Some(json) => {
      let (name, config) = class_and_config("optimizer", json)
      load_optimizer(name, config)
    }
    None => raise c.wrong("optimizer_config", "an object")
  }
  {
    optimizer,
    losses: names("loss").map(Loss::from_id),
    metrics: names("metrics").map(Metric::from_id),
  }
}

///|
fn load_optimizer(name : String, c : Config) -> @tf.Optimizer raise @tf.TfError {
  // Files of Keras can use the old name for the learning rate.
  let rate = (default : Double) => {
    c.double("learning_rate", default=c.double("lr", default~))
  }
  let beta = (name : String, default : Double) => {
    c.double("beta_\{name}", default=c.double("beta\{name}", default~))
  }
  let epsilon = c.double("epsilon", default=1.0e-7)
  match name {
    "SGD" | "Momentum" => {
      let momentum = c.double("momentum", default=0)
      let nesterov = c.bool("use_nesterov", c.bool("nesterov", false))
      if name == "SGD" && momentum == 0 {
        @tf.sgd(rate(0.01))
      } else {
        @tf.momentum(rate(0.01), momentum, nesterov~)
      }
    }
    "Adagrad" =>
      @tf.adagrad(
        rate(0.01),
        initial_accumulator_value=c.double(
          "initial_accumulator_value",
          default=0.1,
        ),
      )
    "Adadelta" =>
      @tf.adadelta(
        learning_rate=rate(0.001),
        rho=c.double("rho", default=0.95),
        epsilon~,
      )
    "Adam" => {
      c.reject("amsgrad", json => json is False)
      @tf.adam(
        learning_rate=rate(0.001),
        beta1=beta("1", 0.9),
        beta2=beta("2", 0.999),
        epsilon~,
      )
    }
    "Adamax" =>
      @tf.adamax(
        learning_rate=rate(0.002),
        beta1=beta("1", 0.9),
        beta2=beta("2", 0.999),
        epsilon~,
        decay=c.double("decay", default=0),
      )
    "RMSProp" | "RMSprop" =>
      @tf.rmsprop(
        rate(0.001),
        // Keras calls it rho, and uses decay for the learning rate.
        decay=c.double("rho", default=c.double("decay", default=0.9)),
        momentum=c.double("momentum", default=0),
        epsilon~,
        centered=c.bool("centered", false),
      )
    _ => raise Unsupported("Unknown optimizer: \{name}")
  }
}

///|
/// Everything there is to save, besides the values of the weights.
fn Model::parts(
  self : Model,
  include_optimizer : Bool,
) -> (
  Map[String, Json],
  Array[(String, @tf.Tensor)],
  Array[(String, @tf.Tensor)],
) raise @tf.TfError {
  let extra : Map[String, Json] = { "generatedBy": "tf.mbt" }
  if self.metadata is Some(metadata) {
    extra["userDefinedMetadata"] = metadata
  }
  let weights = self.named_weights()
  let values = weights.iter().map(p => (p.0, p.1.variable.value())).collect()
  let state = if include_optimizer && self.training is Some(t) {
    extra["trainingConfig"] = t.json()
    let trainable = self.trainable_weights()
    let variables = weights
      .iter()
      .filter(p => trainable.any(w => physical_equal(w.variable, p.1.variable)))
      .map(p => (p.0, p.1.variable))
      .collect()
    t.optimizer.state(variables)
  } else {
    []
  }
  (extra, values, state)
}

///|
fn Model::bundle(
  self : Model,
  extra : Map[String, Json],
  weights : (Bytes, Array[@io.WeightSpec]),
  state : (Bytes, Array[@io.WeightSpec]),
) -> @io.ModelArtifacts raise @tf.TfError {
  {
    format: "layers-model",
    topology: self.to_json(),
    weight_specs: weights.1 + state.1,
    weight_data: if state.0.length() == 0 {
      weights.0
    } else {
      weights.0 + state.0
    },
    extra,
  }
}

///|
/// The model in the form in which it is saved. With `include_optimizer`, training can
/// be continued after loading it.
pub fn Model::to_artifacts(
  self : Model,
  include_optimizer~ : Bool = false,
) -> @io.ModelArtifacts raise @tf.TfError {
  let (extra, weights, state) = self.parts(include_optimizer)
  self.bundle(
    extra,
    @io.encode_weights(weights),
    @io.encode_weights(state, group="optimizer"),
  )
}

///|
/// Saves the model, for example with `@io.files`. The result can be loaded by
/// `load_model`, and by tfjs.
pub async fn Model::save(
  self : Model,
  handler : &@io.IoHandler,
  include_optimizer~ : Bool = false,
) -> Unit {
  let (extra, weights, state) = self.parts(include_optimizer)
  let artifacts = self.bundle(
    extra,
    @io.encode_weights_async(weights),
    @io.encode_weights_async(state, group="optimizer"),
  )
  handler.save(artifacts)
}

///|
/// Restores a model with its weights, see `model_from_json` for `custom` and
/// `Model::load_named_weights` for `strict`. If the training was saved, the model is
/// compiled.
pub fn model_from_artifacts(
  artifacts : @io.ModelArtifacts,
  custom~ : Map[String, CustomLayer] = Map([]),
  strict~ : Bool = true,
) -> Model raise @tf.TfError {
  guard artifacts.format == "layers-model" else {
    raise Unsupported(
      "a \{artifacts.format} is not a layers model, use the package `graph` for graph models",
    )
  }
  let model = model_from_json(artifacts.topology, custom~)
  model.metadata = artifacts.extra.get("userDefinedMetadata")
  if artifacts.extra.get("trainingConfig") is Some(json) {
    let training = load_training(json)
    model.compile(
      optimizer=training.optimizer,
      loss=training.losses,
      metrics=training.metrics,
    )
  }
  if artifacts.weight_specs.is_empty() {
    return model
  }
  let values = @io.decode_weights(artifacts.weight_data, artifacts.weight_specs)
  defer (for _, x in values {
    x.dispose()
  })
  let weights : Map[String, @tf.Tensor] = Map([])
  let state = []
  for spec in artifacts.weight_specs {
    let value = values[spec.name]
    if spec.group == Some("optimizer") {
      state.push(value)
    } else {
      weights[spec.name] = value
    }
  }
  model.load_named_weights(weights, strict~)
  if model.training is Some(t) && !state.is_empty() {
    t.optimizer.set_state(model.trainable_weights().map(w => w.variable), state)
  }
  model
}

///|
/// Loads a model saved by `Model::save`, by tfjs, or converted from Keras. For example:
/// `load_model(@io.http("https://example.com/model.json"))`.
pub async fn load_model(
  handler : &@io.IoHandler,
  custom~ : Map[String, CustomLayer] = Map([]),
  strict~ : Bool = true,
) -> Model {
  model_from_artifacts(handler.load(), custom~, strict~)
}
