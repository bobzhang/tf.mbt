///|
/// A saved model: its structure as JSON, and its weights.
pub(all) struct ModelArtifacts {
  /// `"layers-model"` or `"graph-model"`.
  format : String
  topology : Json
  weight_specs : Array[WeightSpec]
  weight_data : Bytes
  /// Further entries of the model file, such as `trainingConfig` and
  /// `userDefinedMetadata`.
  extra : Map[String, Json]
}

///|
/// The keys that tfjs puts next to the topology.
let extra_keys : Array[String] = [
  "generatedBy", "convertedBy", "signature", "userDefinedMetadata", "modelInitializer",
  "initializerSignature", "trainingConfig",
]

///|
/// The content of the file `model.json`. `weights_path` is where the weights will be
/// found, relative to that file.
pub fn ModelArtifacts::model_json(
  self : ModelArtifacts,
  weights_path~ : String = "model.weights.bin",
) -> Json {
  let map : Map[String, Json] = {
    "modelTopology": self.topology,
    "format": self.format,
  }
  for key, value in self.extra {
    map[key] = value
  }
  map["weightsManifest"] = [
    {
      "paths": ["./\{weights_path}"],
      "weights": Json::array(self.weight_specs.map(s => s.to_json())),
    },
  ]
  Json::object(map)
}

///|
/// The files with the weights of the model described by a `model.json`. The weights are
/// their contents, joined in this order.
pub fn weight_paths(model_json : Json) -> Array[String] raise @tf.TfError {
  let paths = []
  for group in manifest(model_json) {
    guard group is { "paths": Array(items), .. } else {
      raise invalid("a weight manifest has no paths")
    }
    for path in items {
      guard path is String(path) else {
        raise invalid("a path in the weight manifest is not a string")
      }
      paths.push(path)
    }
  }
  paths
}

///|
fn manifest(model_json : Json) -> Array[Json] raise @tf.TfError {
  match model_json {
    { "weightsManifest": Array(groups), .. } => groups
    { "weightsManifest"? : None | Some(Null), .. } => []
    _ => raise invalid("the model JSON is invalid")
  }
}

///|
/// Combines the content of a `model.json` with the weights.
pub fn ModelArtifacts::from_model_json(
  model_json : Json,
  weight_data : Bytes,
) -> ModelArtifacts raise @tf.TfError {
  let weight_specs = []
  for group in manifest(model_json) {
    guard group is { "weights": Array(items), .. } else {
      raise invalid("a weight manifest has no weights")
    }
    for item in items {
      weight_specs.push(WeightSpec::from_json(item))
    }
  }
  guard model_json is Object({ "modelTopology": topology, .. } as map) else {
    raise invalid("the JSON contains no model topology")
  }
  let extra : Map[String, Json] = Map([])
  for key in extra_keys {
    match map.get(key) {
      None | Some(Null) => ()
      Some(value) => extra[key] = value
    }
  }
  let format = match map.get("format") {
    Some(String(format)) => format
    // Older converters did not write it.
    _ if topology is { "node": _, .. } => "graph-model"
    _ => "layers-model"
  }
  { format, topology, weight_specs, weight_data, extra, }
}

///|
/// A place where models can be saved.
pub(open) trait IoHandler {
  async fn load(Self) -> ModelArtifacts
  async fn save(Self, ModelArtifacts) -> Unit = _
}

///|
impl IoHandler with fn save(_, _) {
  raise @tf.TfError::Unsupported("models cannot be saved there")
}

///|
/// Keeps a model in memory.
pub struct Memory {
  mut artifacts : ModelArtifacts?
}

///|
pub fn memory(artifacts? : ModelArtifacts) -> Memory {
  { artifacts, }
}

///|
pub impl IoHandler for Memory with fn load(self) {
  guard self.artifacts is Some(artifacts) else {
    raise @tf.TfError::InvalidArgument("no model has been saved")
  }
  artifacts
}

///|
pub impl IoHandler for Memory with fn save(self, artifacts) {
  self.artifacts = Some(artifacts)
}

///|
/// A model spread over files: `model.json` and one or more with the weights.
struct Files {
  path : String
  weights_prefix : String?
  read : async (String) -> Bytes
  write : (async (String, Bytes) -> Unit)?
}

///|
/// Loads and saves models with functions that read and write a file. `path` is that of
/// the `model.json`; the weights are looked up next to it, or after `weights_prefix`.
pub fn files_with(
  path : String,
  read~ : async (String) -> Bytes,
  write? : async (String, Bytes) -> Unit,
  weights_prefix? : String,
) -> Files {
  { path, weights_prefix, read, write, }
}

///|
/// Splits a path or URL into the directory and the query, if there is one:
/// `"https://host/dir/model.json?token"` gives `("https://host/dir/", "?token")`.
fn split_path(path : String) -> (String, String) {
  let query = path.find("?").unwrap_or(path.length())
  let slash = path[:query].rev_find("/")
  let directory = match slash {
    Some(i) => path[:i + 1].to_owned()
    None => ""
  }
  (directory, path[query:].to_owned())
}

///|
fn parse_model(path : String, bytes : Bytes) -> Json raise @tf.TfError {
  @json.parse(@utf8.decode_lossy(bytes)) catch {
    _ => raise invalid("Failed to parse the model JSON at \{path}")
  }
}

///|
fn strip_dot(path : String) -> String {
  match path.strip_prefix("./") {
    Some(rest) => rest.to_owned()
    None => path
  }
}

///|
pub impl IoHandler for Files with fn load(self) {
  let json = parse_model(self.path, (self.read)(self.path))
  let (directory, query) = split_path(self.path)
  let prefix = self.weights_prefix.unwrap_or(directory)
  // Large models have hundreds of files.
  let parts = @async.all(
    weight_paths(json).map(path => {
      () => (self.read)(prefix + strip_dot(path) + query)
    }),
    max_concurrency=16,
  )
  let data = if parts is [data] { data } else { join(parts) }
  ModelArtifacts::from_model_json(json, data)
}

///|
#cfg(target="js")
fn join(parts : Array[Bytes]) -> Bytes {
  js_join(FixedArray::from_array(parts))
}

///|
/// Models have many megabytes, for which loops take long.
#cfg(target="js")
extern "js" fn js_join(parts : FixedArray[Bytes]) -> Bytes =
  #|(parts) => {
  #|  const bytes = new Uint8Array(parts.reduce((n, part) => n + part.length, 0));
  #|  let at = 0;
  #|  for (const part of parts) { bytes.set(part, at); at += part.length; }
  #|  return bytes;
  #|}

///|
#cfg(not(target="js"))
fn join(parts : Array[Bytes]) -> Bytes {
  let bytes = FixedArray::make(
    parts.fold(init=0, (n, part) => n + part.length()),
    b'\x00',
  )
  let mut at = 0
  for part in parts {
    bytes.blit_from_bytes(at, part, 0, part.length())
    at += part.length()
  }
  Bytes::from_array(bytes[:])
}

///|
pub impl IoHandler for Files with fn save(self, artifacts) {
  guard self.write is Some(write) else {
    raise @tf.TfError::Unsupported("models cannot be saved to \{self.path}")
  }
  let (directory, _) = split_path(self.path)
  let name = "model.weights.bin"
  let prefix = self.weights_prefix.unwrap_or(directory)
  write(prefix + name, artifacts.weight_data)
  let json = artifacts.model_json(weights_path=name)
  write(self.path, @utf8.encode(json.stringify()))
}

///|
pub extend Memory with IoHandler::{load, save}

///|
pub extend Files with IoHandler::{load, save}
