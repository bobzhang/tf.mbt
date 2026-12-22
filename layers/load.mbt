// Creating layers and models from their configuration.

///|
/// Creates a custom layer from its configuration, the result of the function `config`
/// it was made with, see `Layer::new`.
type CustomLayer = (Config) -> Layer raise @tf.TfError

///|
/// Creates a model from its structure, as saved by `Model::to_json`, tfjs or Keras. The
/// weights get new initial values.
///
/// `custom` has functions to create the layers of classes that are not part of this
/// package.
pub fn model_from_json(
  json : Json,
  custom~ : Map[String, CustomLayer] = Map([]),
) -> Model raise @tf.TfError {
  let json = match json {
    { "modelTopology": topology, .. } => topology
    _ => json
  }
  let json = match json {
    { "model_config": config, .. } => config
    _ => json
  }
  let (class_name, config) = match json {
    // Very old files have just the layers of a sequential model.
    Object({ "class_name": "Sequential", "config": Array(_) as layers, .. }) =>
      ("Sequential", Config::new("Sequential", { "layers": layers }))
    _ => class_and_config("model", json)
  }
  load_model_class(class_name, config, custom)
}

///|
fn load_model_class(
  class_name : String,
  config : Config,
  custom : Map[String, CustomLayer],
) -> Model raise @tf.TfError {
  match class_name {
    "Sequential" => load_sequential(config, custom)
    "Model" | "Functional" => load_functional(config, custom)
    _ => raise Unsupported("Unknown model class: \{class_name}")
  }
}

///|
fn Config::items(self : Config, key : String) -> Array[Json] raise @tf.TfError {
  guard self.get(key) is Some(Array(items)) else {
    raise self.wrong(key, "a list")
  }
  items
}

///|
/// The input shape in the configuration of the first layer, with the batch size.
fn Config::input_shape(
  self : Config,
) -> (Array[Int32], @tf.DType)? raise @tf.TfError {
  let key = if self.get("batch_shape") is Some(_) {
    "batch_shape"
  } else {
    "batch_input_shape"
  }
  guard self.get(key) is Some(_) else { return None }
  let dtype = match self.get("dtype") {
    Some(String(name)) => @tf.DType::from_name(name)
    _ => F32
  }
  Some((self.ints(key), dtype))
}

///|
fn load_sequential(
  config : Config,
  custom : Map[String, CustomLayer],
) -> Model raise @tf.TfError {
  let mut shape = None
  let layers = []
  for json in config.items("layers") {
    let (class_name, c) = class_and_config("layer", json)
    if shape is None {
      shape = c.input_shape()
    }
    if class_name == "InputLayer" {
      continue
    }
    if shape is None && class_name is ("Sequential" | "Model" | "Functional") {
      let model = load_model_class(class_name, c, custom)
      shape = Some((model.inputs[0].shape, F32))
      layers.push(model.as_layer())
    } else {
      layers.push(load_layer(class_name, c, custom))
    }
  }
  let (shape, dtype) = match shape {
    Some(found) => found
    None =>
      if config.get("build_input_shape") is Some(_) {
        (config.ints("build_input_shape"), @tf.DType::F32)
      } else {
        raise Unsupported(
          "The sequential model does not tell the shape of its input",
        )
      }
  }
  sequential(
    layers,
    input_shape=shape[1:].to_owned(),
    batch_size=shape[0],
    dtype~,
    name=config.string("name", default=unique_name("sequential")),
  )
}

///|
/// An application of a layer that waits for its inputs.
priv struct Pending {
  name : String
  layer : Layer
  /// Names of layers with the index of the application and of the output.
  inputs : Array[(String, Int32, Int32)]
}

///|
/// Reads `["layer", application, output]`.
fn load_reference(json : Json) -> (String, Int32, Int32) raise @tf.TfError {
  match json {
    [String(name), Number(node, ..), Number(index, ..), ..] =>
      (name, node.to_int(), index.to_int())
    _ => raise Unsupported("connection of layers: \{json.stringify()}")
  }
}

///|
/// A list of references. When there is only one, some versions leave out the list.
fn load_references(
  items : Array[Json],
) -> Array[(String, Int32, Int32)] raise @tf.TfError {
  if items is [String(_), ..] {
    [load_reference(Json::array(items))]
  } else {
    items.map(load_reference)
  }
}

///|
/// The names that Keras gives to the inputs after the first one. Models in files have
/// them, together with other arguments, in the last part of the first reference.
fn call_arguments(class_name : String) -> Array[String]? {
  match class_name {
    "MultiHeadAttention" => Some(["value", "key", "attention_mask"])
    "TransformerDecoder" =>
      Some(["decoder_padding_mask", "decoder_attention_mask"])
    "CategoryEncoding" => Some(["count_weights"])
    "PositionEmbedding" => Some([])
    _ => None
  }
}

///|
fn load_functional(
  config : Config,
  custom : Map[String, CustomLayer],
) -> Model raise @tf.TfError {
  let mut pending : Array[Pending] = []
  // The outputs of the applications of each layer.
  let results : Map[String, Array[Array[Symbol]]] = Map([])
  let nested : Set[String] = Set([])
  for json in config.items("layers") {
    let (class_name, c) = class_and_config("layer", json)
    let entry = Config::new(class_name, json)
    let name = entry.string("name", default=c.string("name", default=""))
    if class_name == "InputLayer" {
      guard c.input_shape() is Some((shape, dtype)) else {
        raise c.wrong("batch_input_shape", "a shape")
      }
      let x = input(shape[1:].to_owned(), name~, batch_size=shape[0], dtype~)
      results[name] = [[x]]
      continue
    }
    if first_node(class_name) > 0 {
      nested.insert(name)
    }
    let nodes = entry.items("inbound_nodes")
    let arguments = call_arguments(class_name)
    if arguments is Some(_) &&
      nodes is [Array([Array([_, _, _, Object(kwargs), ..]), ..]), ..] {
      // The layers of the port have these arguments as options.
      for key, value in kwargs {
        c.values[key] = if value is Array(_) {
          Json::boolean(true)
        } else {
          value
        }
      }
    }
    let layer = load_layer(class_name, c, custom).named(name)
    results[name] = []
    for node in nodes {
      guard node is Array(items) else {
        raise Unsupported(
          "the format of the connections of Keras 3; convert the model with tf_keras (Keras 2)",
        )
      }
      let inputs = load_references(items)
      if arguments is Some(names) &&
        items is [Array([_, _, _, Object(kwargs), ..]), ..] {
        for key in names {
          if kwargs.get(key) is Some(Array(_) as reference) {
            inputs.push(load_reference(reference))
          }
        }
      }
      pending.push({ name, layer, inputs, })
    }
  }
  let find = (reference : (String, Int32, Int32)) => {
    let (name, node, index) = reference
    guard results.get(name) is Some(nodes) else {
      raise @tf.TfError::InvalidArgument("There is no layer named \{name}")
    }
    // Some versions do not count the application a nested model starts with.
    let node = if nested.contains(name) && node > 0 { node - 1 } else { node }
    match nodes.get(node) {
      None => None
      Some(outputs) => {
        guard index < outputs.length() else {
          raise @tf.TfError::InvalidArgument(
            "Layer \{name} has only \{outputs.length()} output(s)",
          )
        }
        Some(outputs[index])
      }
    }
  }
  while !pending.is_empty() {
    let waiting = []
    // Later applications of a layer must not overtake earlier ones.
    let blocked : Set[String] = Set([])
    for p in pending {
      let inputs = []
      for reference in p.inputs {
        if find(reference) is Some(symbol) {
          inputs.push(symbol)
        }
      }
      if inputs.length() == p.inputs.length() && !blocked.contains(p.name) {
        results[p.name].push(p.layer.apply_multi(inputs))
      } else {
        blocked.insert(p.name)
        waiting.push(p)
      }
    }
    guard waiting.length() < pending.length() else {
      raise InvalidArgument(
        "The inputs of layer \{waiting[0].name} cannot be computed",
      )
    }
    pending = waiting
  }
  let symbols = (key : String) => {
    load_references(config.items(key)).map(reference => {
      guard find(reference) is Some(symbol) else {
        raise @tf.TfError::InvalidArgument(
          "\{key} refers to an unknown output of \{reference.0}",
        )
      }
      symbol
    })
  }
  model(
    symbols("input_layers"),
    symbols("output_layers"),
    name=config.string("name", default=unique_name("model")),
  )
}

///|
/// Creates a layer from the class name and options of Keras.
fn load_layer(
  class_name : String,
  c : Config,
  custom : Map[String, CustomLayer],
) -> Layer raise @tf.TfError {
  let layer = match custom.get(class_name) {
    Some(create) => { ..create(c), class_name, }
    None =>
      match class_name {
        "Sequential" | "Model" | "Functional" =>
          load_model_class(class_name, c, custom).as_layer()
        "Bidirectional" => {
          let (inner, options) = class_and_config("layer", c.json("layer"))
          let backwards = options.bool("go_backwards", false)
          let make = (backwards : Bool) => {
            let values = options.values.copy()
            values["go_backwards"] = Json::boolean(backwards)
            load_layer(inner, { ..options, values, }, custom)
          }
          let forward = make(backwards)
          let backward = make(!backwards)
          bidirectional(
            back => if back { backward } else { forward },
            merge=match c.get("merge_mode") {
              Some(String("concat")) => ConcatOutputs
              Some(String("sum")) => SumOutputs
              Some(String("mul")) => MulOutputs
              Some(String("ave")) => AverageOutputs
              None => SeparateOutputs
              _ => raise c.wrong("merge_mode", "concat, sum, mul, ave or null")
            },
          )
        }
        "TimeDistributed" => {
          let (inner, options) = class_and_config("layer", c.json("layer"))
          time_distributed(load_layer(inner, options, custom))
        }
        _ =>
          match load_plain_layer(class_name, c) {
            Some(layer) => layer
            None =>
              raise Unsupported(
                "Unknown layer: \{class_name}. If it is a custom layer, pass a function to create it as `custom`.",
              )
          }
      }
  }
  let layer = match c.get("name") {
    Some(String(name)) => layer.named(name)
    _ => layer
  }
  layer.set_trainable(c.bool("trainable", true))
  layer
}

///|
fn Config::json(self : Config, key : String) -> Json raise @tf.TfError {
  guard self.get(key) is Some(json) else { raise self.wrong(key, "an object") }
  json
}

///|
/// Pairs such as the padding of rows and columns, which Keras also allows to be given
/// as a number for each, or one for all.
fn Config::pairs(
  self : Config,
  key : String,
) -> ((Int32, Int32), (Int32, Int32)) raise @tf.TfError {
  match self.json(key) {
    Array([Array(_) as a, Array(_) as b]) => {
      let (a, b) = (self.json_ints(key, a), self.json_ints(key, b))
      guard a.length() == 2 && b.length() == 2 else {
        raise self.wrong(key, "two pairs of numbers")
      }
      ((a[0], a[1]), (b[0], b[1]))
    }
    json =>
      match self.json_ints(key, json) {
        [n] => ((n, n), (n, n))
        [a, b] => ((a, a), (b, b))
        _ => raise self.wrong(key, "two pairs of numbers")
      }
  }
}

///|
fn Config::seq(self : Config) -> Sequence raise @tf.TfError {
  {
    return_sequences: self.bool("return_sequences", false),
    return_state: self.bool("return_state", false),
    go_backwards: self.bool("go_backwards", false),
    stateful: self.bool("stateful", false),
  }
}

///|
/// Weights are laid out differently with this option of newer versions.
fn Config::reject_reset_after(self : Config) -> Unit raise @tf.TfError {
  self.reject("reset_after", json => json is False)
}

///|
fn load_cell(json : Json) -> Cell raise @tf.TfError {
  let (class_name, c) = class_and_config("cell", json)
  let cell = match class_name {
    "StackedRNNCells" => stacked_cells(c.items("cells").map(load_cell))
    "SimpleRNNCell" => load_simple_rnn_cell(c)
    "GRUCell" => load_gru_cell(c)
    "LSTMCell" => load_lstm_cell(c)
    _ => raise Unsupported("Unknown cell: \{class_name}")
  }
  match c.get("name") {
    Some(String(name)) => cell.named(name)
    _ => cell
  }
}

///|
fn load_simple_rnn_cell(c : Config) -> Cell raise @tf.TfError {
  simple_rnn_cell(
    c.int("units"),
    activation=c.activation("activation", default=Tanh),
    dropout=c.double("dropout", default=0),
    recurrent_dropout=c.double("recurrent_dropout", default=0),
    use_bias=c.bool("use_bias", true),
    kernel_initializer=c.initializer("kernel_initializer", glorot_normal()),
    recurrent_initializer=c.initializer("recurrent_initializer", orthogonal()),
    bias_initializer=c.initializer("bias_initializer", zeros()),
    kernel_regularizer?=c.regularizer("kernel_regularizer"),
    recurrent_regularizer?=c.regularizer("recurrent_regularizer"),
    bias_regularizer?=c.regularizer("bias_regularizer"),
    kernel_constraint?=c.constraint("kernel_constraint"),
    recurrent_constraint?=c.constraint("recurrent_constraint"),
    bias_constraint?=c.constraint("bias_constraint"),
  )
}

///|
fn load_gru_cell(c : Config) -> Cell raise @tf.TfError {
  c.reject_reset_after()
  gru_cell(
    c.int("units"),
    activation=c.activation("activation", default=Tanh),
    recurrent_activation=c.activation(
      "recurrent_activation",
      default=HardSigmoid,
    ),
    dropout=c.double("dropout", default=0),
    recurrent_dropout=c.double("recurrent_dropout", default=0),
    use_bias=c.bool("use_bias", true),
    kernel_initializer=c.initializer("kernel_initializer", glorot_normal()),
    recurrent_initializer=c.initializer("recurrent_initializer", orthogonal()),
    bias_initializer=c.initializer("bias_initializer", zeros()),
    kernel_regularizer?=c.regularizer("kernel_regularizer"),
    recurrent_regularizer?=c.regularizer("recurrent_regularizer"),
    bias_regularizer?=c.regularizer("bias_regularizer"),
    kernel_constraint?=c.constraint("kernel_constraint"),
    recurrent_constraint?=c.constraint("recurrent_constraint"),
    bias_constraint?=c.constraint("bias_constraint"),
  )
}

///|
fn load_lstm_cell(c : Config) -> Cell raise @tf.TfError {
  lstm_cell(
    c.int("units"),
    activation=c.activation("activation", default=Tanh),
    recurrent_activation=c.activation(
      "recurrent_activation",
      default=HardSigmoid,
    ),
    unit_forget_bias=c.bool("unit_forget_bias", false),
    dropout=c.double("dropout", default=0),
    recurrent_dropout=c.double("recurrent_dropout", default=0),
    use_bias=c.bool("use_bias", true),
    kernel_initializer=c.initializer("kernel_initializer", glorot_normal()),
    recurrent_initializer=c.initializer("recurrent_initializer", orthogonal()),
    bias_initializer=c.initializer("bias_initializer", zeros()),
    kernel_regularizer?=c.regularizer("kernel_regularizer"),
    recurrent_regularizer?=c.regularizer("recurrent_regularizer"),
    bias_regularizer?=c.regularizer("bias_regularizer"),
    kernel_constraint?=c.constraint("kernel_constraint"),
    recurrent_constraint?=c.constraint("recurrent_constraint"),
    bias_constraint?=c.constraint("bias_constraint"),
  )
}

///|
/// Layers whose options do not contain other layers.
fn load_plain_layer(
  class_name : String,
  c : Config,
) -> Layer? raise @tf.TfError {
  Some(
    match class_name {
      "Dense" =>
        dense(
          c.int("units"),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      "Activation" => activation(c.activation("activation"))
      "Flatten" => flatten(data_format=c.data_format())
      "Reshape" => reshape(c.ints("target_shape"))
      "Permute" => permute(c.ints("dims"))
      "RepeatVector" => repeat_vector(c.int("n"))
      "Dropout" =>
        dropout(
          c.double("rate"),
          noise_shape?=if c.get("noise_shape") is None {
            None
          } else {
            Some(c.ints("noise_shape")[1:].to_owned())
          },
          seed?=c.seed(),
        )
      "SpatialDropout1D" => spatial_dropout1d(c.double("rate"), seed?=c.seed())
      "GaussianNoise" => gaussian_noise(c.double("stddev"))
      "GaussianDropout" => gaussian_dropout(c.double("rate"))
      "AlphaDropout" => alpha_dropout(c.double("rate"))
      "Embedding" =>
        embedding(
          c.int("input_dim"),
          c.int("output_dim"),
          initializer=c.initializer("embeddings_initializer", random_uniform()),
          regularizer?=c.regularizer("embeddings_regularizer"),
          constraint?=c.constraint("embeddings_constraint"),
          mask_zero=c.bool("mask_zero", false),
          input_length?=if c.get("input_length") is None {
            None
          } else {
            Some(c.ints("input_length"))
          },
        )
      "EinsumDense" =>
        einsum_dense(
          c.string("equation"),
          c.ints("output_shape"),
          activation=c.activation("activation"),
          bias_axes?=if c.get("bias_axes") is None {
            None
          } else {
            Some(c.string("bias_axes"))
          },
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_uniform(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      "MultiHeadAttention" =>
        multi_head_attention(
          c.int("num_heads"),
          c.int("key_dim"),
          value_dim=c.int("value_dim", default=c.int("key_dim")),
          dropout=c.double("dropout", default=0),
          use_bias=c.bool("use_bias", true),
          output_shape?=c.optional_ints("output_shape"),
          attention_axes?=c.optional_ints("attention_axes"),
          attention_mask=c.bool("attention_mask", false),
          use_causal_mask=c.bool("use_causal_mask", false),
          return_attention_scores=c.bool("return_attention_scores", false),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_uniform(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      "PositionEmbedding" =>
        position_embedding(
          c.int("sequence_length"),
          initializer=c.initializer("initializer", glorot_uniform()),
          start_index=c.int("start_index", default=0),
        )
      "TransformerDecoder" =>
        TransformerDecoder::new(
          c.int("intermediate_dim"),
          c.int("num_heads"),
          dropout=c.double("dropout", default=0),
          activation=c.activation("activation", default=Relu),
          layer_norm_epsilon=c.double("layer_norm_epsilon", default=1.0e-5),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_uniform(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          normalize_first=c.bool("normalize_first", false),
          use_causal_mask=c.bool("use_causal_mask", true),
          padding_mask=c.bool("decoder_padding_mask", false),
          attention_mask=c.bool("decoder_attention_mask", false),
        ).layer
      "Resizing" =>
        resizing(
          c.int("height"),
          c.int("width"),
          interpolation=c.interpolation("bilinear"),
          align_corners=!c.bool("crop_to_aspect_ratio", false),
        )
      "CenterCrop" => center_crop(c.int("height"), c.int("width"))
      "RandomHeight" =>
        random_height(
          c.factor(),
          interpolation=c.interpolation("bilinear"),
          seed?=c.seed(),
        )
      "RandomWidth" =>
        random_width(
          c.factor(),
          interpolation=c.interpolation("bilinear"),
          seed?=c.seed(),
        )
      "CategoryEncoding" =>
        category_encoding(
          c.int("num_tokens"),
          output_mode=match c.string("output_mode", default="multi_hot") {
            "one_hot" | "oneHot" => OneHot
            "multi_hot" | "multiHot" => MultiHot
            "count" => Count
            other => raise Unsupported("CategoryEncoding: output_mode \{other}")
          },
        )
      "Rescaling" =>
        rescaling(c.double("scale"), offset=c.double("offset", default=0))
      "ReLU" => {
        c.reject("negative_slope", json => json is Number(0, ..))
        c.reject("threshold", json => json is Number(0, ..))
        relu(
          max_value?=if c.get("max_value") is None {
            None
          } else {
            Some(c.double("max_value"))
          },
        )
      }
      "LeakyReLU" =>
        leaky_relu(
          alpha=c.double(
            "alpha",
            default=c.double("negative_slope", default=0.3),
          ),
        )
      "ELU" => elu(alpha=c.double("alpha", default=1))
      "ThresholdedReLU" => thresholded_relu(theta=c.double("theta", default=1))
      "Softmax" => softmax(axis=c.int("axis", default=-1))
      "PReLU" =>
        prelu(
          alpha_initializer=c.initializer("alpha_initializer", zeros()),
          alpha_regularizer?=c.regularizer("alpha_regularizer"),
          alpha_constraint?=c.constraint("alpha_constraint"),
          shared_axes=c.ints("shared_axes", default=[]),
        )
      "Masking" => masking(mask_value=c.double("mask_value", default=0))
      "Conv1D" | "Convolution1D" => {
        c.reject("groups", json => json is Number(1, ..))
        conv1d(
          c.int("filters"),
          c.ints("kernel_size")[0],
          stride=c.ints("strides", default=[1])[0],
          pad=c.pad(),
          dilation=c.ints("dilation_rate", default=[1])[0],
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "Conv2D" | "Convolution2D" => {
        c.reject("groups", json => json is Number(1, ..))
        conv2d(
          c.int("filters"),
          c.ints("kernel_size"),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          dilations=c.ints("dilation_rate", default=[1]),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "Conv3D" | "Convolution3D" => {
        c.reject("groups", json => json is Number(1, ..))
        conv3d(
          c.int("filters"),
          c.ints("kernel_size"),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          dilations=c.ints("dilation_rate", default=[1]),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "Conv2DTranspose" => {
        c.reject("dilation_rate", json => {
          c.json_ints("dilation_rate", json).all(d => d == 1) catch {
            _ => false
          }
        })
        c.reject("output_padding", _ => false)
        conv2d_transpose(
          c.int("filters"),
          c.ints("kernel_size"),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "Conv3DTranspose" => {
        c.reject("dilation_rate", json => {
          c.json_ints("dilation_rate", json).all(d => d == 1) catch {
            _ => false
          }
        })
        c.reject("output_padding", _ => false)
        conv3d_transpose(
          c.int("filters"),
          c.ints("kernel_size"),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "DepthwiseConv2D" => {
        c.reject("groups", json => json is Number(1, ..))
        depthwise_conv2d(
          c.ints("kernel_size"),
          depth_multiplier=c.int("depth_multiplier", default=1),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          dilations=c.ints("dilation_rate", default=[1]),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          depthwise_initializer=c.initializer(
            "depthwise_initializer",
            glorot_normal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          depthwise_regularizer?=c.regularizer("depthwise_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          depthwise_constraint?=c.constraint("depthwise_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      "SeparableConv2D" =>
        separable_conv2d(
          c.int("filters"),
          c.ints("kernel_size"),
          depth_multiplier=c.int("depth_multiplier", default=1),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          dilations=c.ints("dilation_rate", default=[1]),
          data_format=c.data_format(),
          activation=c.activation("activation"),
          use_bias=c.bool("use_bias", true),
          depthwise_initializer=c.initializer(
            "depthwise_initializer",
            glorot_uniform(),
          ),
          pointwise_initializer=c.initializer(
            "pointwise_initializer",
            glorot_uniform(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          depthwise_regularizer?=c.regularizer("depthwise_regularizer"),
          pointwise_regularizer?=c.regularizer("pointwise_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          depthwise_constraint?=c.constraint("depthwise_constraint"),
          pointwise_constraint?=c.constraint("pointwise_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      "MaxPooling1D" => {
        let size = c.ints("pool_size", default=[2])
        max_pooling1d(
          pool_size=size[0],
          stride=c.ints("strides", default=size)[0],
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "AveragePooling1D" => {
        let size = c.ints("pool_size", default=[2])
        average_pooling1d(
          pool_size=size[0],
          stride=c.ints("strides", default=size)[0],
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "MaxPooling2D" => {
        let pool_size = c.ints("pool_size", default=[2])
        max_pooling2d(
          pool_size~,
          strides=c.ints("strides", default=pool_size),
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "AveragePooling2D" => {
        let pool_size = c.ints("pool_size", default=[2])
        average_pooling2d(
          pool_size~,
          strides=c.ints("strides", default=pool_size),
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "MaxPooling3D" => {
        let pool_size = c.ints("pool_size", default=[2])
        max_pooling3d(
          pool_size~,
          strides=c.ints("strides", default=pool_size),
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "AveragePooling3D" => {
        let pool_size = c.ints("pool_size", default=[2])
        average_pooling3d(
          pool_size~,
          strides=c.ints("strides", default=pool_size),
          pad=c.pad(),
          data_format=c.data_format(),
        )
      }
      "GlobalMaxPooling1D" => global_max_pooling1d(data_format=c.data_format())
      "GlobalAveragePooling1D" =>
        global_average_pooling1d(data_format=c.data_format())
      "GlobalMaxPooling2D" => global_max_pooling2d(data_format=c.data_format())
      "GlobalAveragePooling2D" =>
        global_average_pooling2d(data_format=c.data_format())
      "UpSampling2D" => {
        let size = repeated(c.ints("size", default=[2]), 2)
        up_sampling2d(
          size=(size[0], size[1]),
          data_format=c.data_format(),
          interpolation=c.interpolation("nearest"),
        )
      }
      "ZeroPadding2D" => {
        let (rows, columns) = c.pairs("padding")
        zero_padding2d(rows~, columns~, data_format=c.data_format())
      }
      "Cropping2D" => {
        let (rows, columns) = c.pairs("cropping")
        cropping2d(rows~, columns~, data_format=c.data_format())
      }
      "BatchNormalization" => {
        let axis = c.ints("axis", default=[-1])
        guard axis is [axis] else {
          raise Unsupported("BatchNormalization with several axes")
        }
        batch_normalization(
          axis~,
          momentum=c.double("momentum", default=0.99),
          epsilon=c.double("epsilon", default=0.001),
          center=c.bool("center", true),
          scale=c.bool("scale", true),
          beta_initializer=c.initializer("beta_initializer", zeros()),
          gamma_initializer=c.initializer("gamma_initializer", ones()),
          moving_mean_initializer=c.initializer(
            "moving_mean_initializer",
            zeros(),
          ),
          moving_variance_initializer=c.initializer(
            "moving_variance_initializer",
            ones(),
          ),
          beta_regularizer?=c.regularizer("beta_regularizer"),
          gamma_regularizer?=c.regularizer("gamma_regularizer"),
          beta_constraint?=c.constraint("beta_constraint"),
          gamma_constraint?=c.constraint("gamma_constraint"),
        )
      }
      "LayerNormalization" =>
        layer_normalization(
          axis=c.ints("axis", default=[-1]),
          epsilon=c.double("epsilon", default=0.001),
          center=c.bool("center", true),
          scale=c.bool("scale", true),
          beta_initializer=c.initializer("beta_initializer", zeros()),
          gamma_initializer=c.initializer("gamma_initializer", ones()),
          beta_regularizer?=c.regularizer("beta_regularizer"),
          gamma_regularizer?=c.regularizer("gamma_regularizer"),
        )
      "Add" => add()
      "Multiply" => multiply()
      "Average" => average()
      "Maximum" => maximum()
      "Minimum" => minimum()
      "Concatenate" => concatenate(axis=c.int("axis", default=-1))
      "Dot" => {
        let axes = repeated(c.ints("axes"), 2)
        dot((axes[0], axes[1]), normalize=c.bool("normalize", false))
      }
      "RNN" => {
        let s = c.seq()
        rnn(
          load_cell(c.json("cell")),
          return_sequences=s.return_sequences,
          return_state=s.return_state,
          go_backwards=s.go_backwards,
          stateful=s.stateful,
        )
      }
      "SimpleRNN" =>
        recurrent("simple_rnn", "SimpleRNN", load_simple_rnn_cell(c), c.seq())
      "GRU" => recurrent("gru", "GRU", load_gru_cell(c), c.seq())
      "LSTM" => recurrent("lstm", "LSTM", load_lstm_cell(c), c.seq())
      "ConvLSTM2D" => {
        let s = c.seq()
        conv_lstm2d(
          c.int("filters"),
          c.ints("kernel_size"),
          strides=c.ints("strides", default=[1]),
          pad=c.pad(),
          dilations=c.ints("dilation_rate", default=[1]),
          data_format=c.data_format(),
          activation=c.activation("activation", default=Tanh),
          recurrent_activation=c.activation(
            "recurrent_activation",
            default=HardSigmoid,
          ),
          return_sequences=s.return_sequences,
          return_state=s.return_state,
          go_backwards=s.go_backwards,
          stateful=s.stateful,
          unit_forget_bias=c.bool("unit_forget_bias", false),
          dropout=c.double("dropout", default=0),
          recurrent_dropout=c.double("recurrent_dropout", default=0),
          use_bias=c.bool("use_bias", true),
          kernel_initializer=c.initializer(
            "kernel_initializer",
            glorot_normal(),
          ),
          recurrent_initializer=c.initializer(
            "recurrent_initializer",
            orthogonal(),
          ),
          bias_initializer=c.initializer("bias_initializer", zeros()),
          kernel_regularizer?=c.regularizer("kernel_regularizer"),
          recurrent_regularizer?=c.regularizer("recurrent_regularizer"),
          bias_regularizer?=c.regularizer("bias_regularizer"),
          kernel_constraint?=c.constraint("kernel_constraint"),
          recurrent_constraint?=c.constraint("recurrent_constraint"),
          bias_constraint?=c.constraint("bias_constraint"),
        )
      }
      _ => return None
    },
  )
}
