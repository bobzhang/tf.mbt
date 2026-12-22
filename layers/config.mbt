// Reading the options of layers from JSON, in the form that Keras writes.

///|
/// The options of a layer or other object. Keys are in snake case. Older versions of
/// tfjs wrote some in camel case, which is accepted, too.
struct Config {
  kind : String
  values : Map[String, Json]
}

///|
fn Config::new(kind : String, json : Json) -> Config raise @tf.TfError {
  match json {
    Object(values) => { kind, values, }
    Null => { kind, values: Map([]), }
    _ => raise InvalidArgument("The config of \{kind} is not an object")
  }
}

///|
fn camel_case(s : String) -> String {
  let out = StringBuilder()
  let mut upper = false
  for c in s {
    if c == '_' {
      upper = true
    } else {
      out.write_char(if upper { c.to_ascii_uppercase() } else { c })
      upper = false
    }
  }
  out.to_string()
}

///|
fn snake_case(s : String) -> String {
  let out = StringBuilder()
  for c in s {
    if c.is_ascii_uppercase() {
      if !out.is_empty() {
        out.write_char('_')
      }
      out.write_char(c.to_ascii_lowercase())
    } else {
      out.write_char(c)
    }
  }
  out.to_string()
}

///|
/// The value of an option, `None` if it is missing or null.
pub fn Config::get(self : Config, key : String) -> Json? {
  let value = match self.values.get(key) {
    None => self.values.get(camel_case(key))
    found => found
  }
  match value {
    None | Some(Null) => None
    found => found
  }
}

///|
fn Config::wrong(self : Config, key : String, expected : String) -> @tf.TfError {
  InvalidArgument("\{self.kind}: the option \{key} should be \{expected}")
}

///|
/// A number. It must be there unless there is a default.
pub fn Config::double(
  self : Config,
  key : String,
  default? : Double,
) -> Double raise @tf.TfError {
  match (self.get(key), default) {
    (Some(Number(x, ..)), _) => x
    (None, Some(x)) => x
    _ => raise self.wrong(key, "a number")
  }
}

///|
pub fn Config::int(
  self : Config,
  key : String,
  default? : Int32,
) -> Int32 raise @tf.TfError {
  let x = self.double(key, default?=default.map(n => n.to_double()))
  guard x == x.floor() else { raise self.wrong(key, "a whole number") }
  x.to_int()
}

///|
pub fn Config::bool(
  self : Config,
  key : String,
  default : Bool,
) -> Bool raise @tf.TfError {
  match self.get(key) {
    Some(True) => true
    Some(False) => false
    None => default
    _ => raise self.wrong(key, "a boolean")
  }
}

///|
pub fn Config::string(
  self : Config,
  key : String,
  default? : String,
) -> String raise @tf.TfError {
  match (self.get(key), default) {
    (Some(String(s)), _) => s
    (None, Some(s)) => s
    _ => raise self.wrong(key, "a string")
  }
}

///|
/// A list of whole numbers, or a single one. Null becomes -1, as in shapes.
pub fn Config::ints(
  self : Config,
  key : String,
  default? : Array[Int32],
) -> Array[Int32] raise @tf.TfError {
  match (self.get(key), default) {
    (Some(json), _) => self.json_ints(key, json)
    (None, Some(xs)) => xs
    _ => raise self.wrong(key, "a list of numbers")
  }
}

///|
fn Config::optional_ints(
  self : Config,
  key : String,
) -> Array[Int32]? raise @tf.TfError {
  if self.get(key) is None {
    None
  } else {
    Some(self.ints(key))
  }
}

///|
fn Config::json_ints(
  self : Config,
  key : String,
  json : Json,
) -> Array[Int32] raise @tf.TfError {
  match json {
    Number(x, ..) => [x.to_int()]
    Array(items) =>
      items.map(item => {
        match item {
          Number(x, ..) => x.to_int()
          Null => -1
          _ => raise self.wrong(key, "a list of numbers")
        }
      })
    _ => raise self.wrong(key, "a list of numbers")
  }
}

///|
/// Raises an error if an option has a value that would change the result, but is not
/// supported.
fn Config::reject(
  self : Config,
  key : String,
  accepted : (Json) -> Bool,
) -> Unit raise @tf.TfError {
  if self.get(key) is Some(value) && !accepted(value) {
    raise Unsupported("\{self.kind}: \{key} is not supported")
  }
}

///|
/// Splits `{"class_name": ..., "config": ...}`, or the name alone.
fn class_and_config(
  kind : String,
  json : Json,
) -> (String, Config) raise @tf.TfError {
  match json {
    String(name) => (name, Config::new(name, Json::null()))
    Object({ "class_name": String(name), "config"? : config, .. })
    | Object({ "className": String(name), "config"? : config, .. }) =>
      (name, Config::new(name, config.unwrap_or(Json::null())))
    _ => raise InvalidArgument("\{kind} is not valid: \{json.stringify()}")
  }
}

///|
fn class_json(class_name : String, config : Map[String, Json]) -> Json {
  { "class_name": class_name, "config": Json::object(config) }
}

///|
/// Null for `None`.
fn[T] optional(x : T?, f : (T) -> Json raise?) -> Json raise? {
  match x {
    Some(x) => f(x)
    None => Json::null()
  }
}

///|
/// A shape with null for dimensions that are not fixed.
fn shape_json(shape : Array[Int32]) -> Json {
  Json::array(
    shape.map(d => {
      if d < 0 {
        Json::null()
      } else {
        Json::number(d.to_double())
      }
    }),
  )
}

///|
fn seed_json(seed : Int32?) -> Json {
  optional(seed, s => Json::number(s.to_double()))
}

///|
fn Config::seed(self : Config) -> Int32? raise @tf.TfError {
  if self.get("seed") is None {
    None
  } else {
    Some(self.int("seed"))
  }
}

///|
fn pad_json(pad : @tf.Pad) -> Json raise @tf.TfError {
  match pad {
    Same => "same"
    Valid => "valid"
    _ => raise Unsupported("only the paddings Same and Valid can be saved")
  }
}

///|
fn Config::pad(self : Config) -> @tf.Pad raise @tf.TfError {
  match self.string("padding", default="valid") {
    "same" => Same
    "valid" => Valid
    other => raise Unsupported("\{self.kind}: padding \{other}")
  }
}

///|
/// The position of the channels in the shape of images and other data.
pub(all) enum DataFormat {
  /// `[batch, height, width, channels]`
  ChannelsLast
  /// `[batch, channels, height, width]`
  ChannelsFirst
}

///|
fn DataFormat::json(self : DataFormat) -> Json {
  match self {
    ChannelsLast => "channels_last"
    ChannelsFirst => "channels_first"
  }
}

///|
fn Config::data_format(self : Config) -> DataFormat raise @tf.TfError {
  match self.string("data_format", default="channels_last") {
    "channels_last" | "channelsLast" => ChannelsLast
    "channels_first" | "channelsFirst" => ChannelsFirst
    other => raise Unsupported("\{self.kind}: data_format \{other}")
  }
}
