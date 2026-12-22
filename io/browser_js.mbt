// Models in the storage of browsers. The layout is that of tfjs, so both can load the
// models of the other.

///|
/// Stores a model in the local storage of the browser, which is limited to about 5 MB
/// for each site. Use `indexed_db` for larger ones.
pub struct LocalStorage {
  path : String
}

///|
pub fn local_storage(path : String) -> LocalStorage {
  { path, }
}

///|
extern "js" fn js_get_item(key : String) -> String =
  #|(key) => localStorage.getItem(key) ?? ''

///|
extern "js" fn js_set_items(items : FixedArray[String]) -> String =
  #|(items) => {
  #|  try {
  #|    for (let i = 0; i < items.length; i += 2) localStorage.setItem(items[i], items[i + 1]);
  #|    return '';
  #|  } catch (e) {
  #|    // Do not leave a model that is incomplete.
  #|    for (let i = 0; i < items.length; i += 2) localStorage.removeItem(items[i]);
  #|    return String(e);
  #|  }
  #|}

///|
fn LocalStorage::key(self : LocalStorage, name : String) -> String {
  "tensorflowjs_models/\{self.path}/\{name}"
}

///|
fn info(artifacts : ModelArtifacts, date : Json) -> Json {
  {
    "dateSaved": date,
    "modelTopologyType": "JSON",
    "modelTopologyBytes": @utf8.encode(artifacts.topology.stringify()).length(),
    "weightSpecsBytes": @utf8.encode(specs_json(artifacts).stringify()).length(),
    "weightDataBytes": artifacts.weight_data.length(),
  }
}

///|
fn specs_json(artifacts : ModelArtifacts) -> Json {
  Json::array(artifacts.weight_specs.map(s => s.to_json()))
}

///|
extern "js" fn js_date() -> String =
  #|() => new Date().toISOString()

///|
pub impl IoHandler for LocalStorage with fn save(self, artifacts) {
  let metadata : Map[String, Json] = { "format": artifacts.format }
  for k, v in artifacts.extra {
    metadata[k] = v
  }
  let error = js_set_items([
    self.key("info"),
    info(artifacts, Json::string(js_date())).stringify(),
    self.key("model_topology"),
    artifacts.topology.stringify(),
    self.key("weight_specs"),
    specs_json(artifacts).stringify(),
    self.key("weight_data"),
    @base64.encode(artifacts.weight_data),
    self.key("model_metadata"),
    Json::object(metadata).stringify(),
  ])
  guard error == "" else {
    raise @tf.TfError::InvalidArgument(
      "Failed to save model '\{self.path}' to local storage: \{error}",
    )
  }
}

///|
pub impl IoHandler for LocalStorage with fn load(self) {
  let read = (name : String) => {
    let text = js_get_item(self.key(name))
    guard text != "" else {
      raise @tf.TfError::InvalidArgument(
        "In local storage, there is no model with name '\{self.path}'",
      )
    }
    text
  }
  let data = @base64.decode(read("weight_data"))
  stored_model(
    @json.parse(read("model_topology")),
    @json.parse(read("weight_specs")),
    @json.parse(read("model_metadata")),
    data,
  )
}

///|
fn stored_model(
  topology : Json,
  specs : Json,
  metadata : Json,
  data : Bytes,
) -> ModelArtifacts raise @tf.TfError {
  let map : Map[String, Json] = match metadata {
    Object(map) => map.copy()
    _ => Map([])
  }
  map["modelTopology"] = topology
  map["weightsManifest"] = [{ "paths": Json::array([]), "weights": specs }]
  ModelArtifacts::from_model_json(Json::object(map), data)
}

///|
/// Stores a model in the IndexedDB of the browser.
pub struct IndexedDb {
  path : String
}

///|
pub fn indexed_db(path : String) -> IndexedDb {
  { path, }
}

///|
/// Runs an operation in the database of tfjs.
/// `operation` is `put`, `get`, `list` or `delete`.
extern "js" fn js_database(
  operation : String,
  path : String,
  model : String,
  info : String,
  data : Bytes,
) -> @js_async.Promise[JsFile] =
  #|(operation, path, model, info, data) => new Promise((resolve, reject) => {
  #|  const request = indexedDB.open('tensorflowjs', 1);
  #|  request.onupgradeneeded = () => {
  #|    request.result.createObjectStore('models_store', { keyPath: 'modelPath' });
  #|    request.result.createObjectStore('model_info_store', { keyPath: 'modelPath' });
  #|  };
  #|  request.onerror = () => reject(request.error);
  #|  request.onsuccess = () => {
  #|    const db = request.result;
  #|    const write = operation === 'put' || operation === 'delete';
  #|    const tx = db.transaction(['models_store', 'model_info_store'], write ? 'readwrite' : 'readonly');
  #|    const models = tx.objectStore('models_store');
  #|    const infos = tx.objectStore('model_info_store');
  #|    let result = null;
  #|    if (operation === 'put') {
  #|      const modelArtifactsInfo = JSON.parse(info);
  #|      modelArtifactsInfo.dateSaved = new Date();
  #|      const modelArtifacts = JSON.parse(model);
  #|      modelArtifacts.weightData = data.slice().buffer;
  #|      infos.put({ modelPath: path, modelArtifactsInfo });
  #|      models.put({ modelPath: path, modelArtifacts, modelArtifactsInfo });
  #|    } else if (operation === 'get') {
  #|      result = models.get(path);
  #|    } else if (operation === 'list') {
  #|      result = infos.getAllKeys();
  #|    } else {
  #|      infos.delete(path);
  #|      models.delete(path);
  #|    }
  #|    tx.oncomplete = () => { db.close(); resolve(result?.result ?? null); };
  #|    tx.onabort = tx.onerror = () => { db.close(); reject(tx.error); };
  #|  };
  #|})

///|
extern "js" fn js_found(entry : JsFile) -> Bool =
  #|(entry) => entry !== null

///|
extern "js" fn js_entry_json(entry : JsFile) -> String =
  #|(entry) => {
  #|  const { weightData, ...rest } = entry.modelArtifacts;
  #|  return JSON.stringify(rest);
  #|}

///|
extern "js" fn js_entry_data(entry : JsFile) -> Bytes =
  #|(entry) => {
  #|  const data = entry.modelArtifacts.weightData;
  #|  const parts = Array.isArray(data) ? data : [data ?? new ArrayBuffer(0)];
  #|  const all = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  #|  let at = 0;
  #|  for (const p of parts) { all.set(new Uint8Array(p), at); at += p.byteLength; }
  #|  return all;
  #|}

///|
extern "js" fn js_keys(entry : JsFile) -> FixedArray[String] =
  #|(entry) => entry

///|
pub impl IoHandler for IndexedDb with fn save(self, artifacts) {
  let model : Map[String, Json] = {
    "modelTopology": artifacts.topology,
    "format": artifacts.format,
    "weightSpecs": specs_json(artifacts),
  }
  for k, v in artifacts.extra {
    model[k] = v
  }
  js_database(
    "put",
    self.path,
    Json::object(model).stringify(),
    info(artifacts, Json::null()).stringify(),
    artifacts.weight_data,
  ).wait()
  |> ignore
}

///|
pub impl IoHandler for IndexedDb with fn load(self) {
  let entry = js_database("get", self.path, "", "", b"").wait()
  guard js_found(entry) else {
    raise @tf.TfError::InvalidArgument(
      "Cannot find model with path '\{self.path}' in IndexedDB.",
    )
  }
  let json = @json.parse(js_entry_json(entry))
  guard json is { "modelTopology": topology, "weightSpecs"? : specs, .. } else {
    raise @tf.TfError::InvalidArgument("The model '\{self.path}' is invalid")
  }
  stored_model(
    topology,
    specs.unwrap_or(Json::array([])),
    json,
    js_entry_data(entry),
  )
}

///|
/// Offers a model for download: `name.json` and `name.weights.bin`.
pub struct Downloads {
  name : String
}

///|
pub fn downloads(name~ : String = "model") -> Downloads {
  { name, }
}

///|
extern "js" fn js_download(name : String, kind : String, bytes : Bytes) -> Unit =
  #|(name, type, bytes) => {
  #|  const url = URL.createObjectURL(new Blob([bytes], { type }));
  #|  const a = document.createElement('a');
  #|  a.download = name;
  #|  a.href = url;
  #|  a.click();
  #|  setTimeout(() => URL.revokeObjectURL(url), 10000);
  #|}

///|
pub impl IoHandler for Downloads with fn load(_) {
  raise @tf.TfError::Unsupported(
    "downloads cannot be loaded, use browser_files with files chosen by the user",
  )
}

///|
pub impl IoHandler for Downloads with fn save(self, artifacts) {
  let weights = "\{self.name}.weights.bin"
  let json = artifacts.model_json(weights_path=weights).stringify()
  js_download("\{self.name}.json", "application/json", @utf8.encode(json))
  js_download(weights, "application/octet-stream", artifacts.weight_data)
}

///|
/// The names and the contents of files the user has chosen, for example with
/// `<input type="file" multiple>`. One of them has to be the JSON file of the model.
pub fn browser_files(
  names : Array[String],
  read : async (String) -> Bytes,
) -> Files raise @tf.TfError {
  guard names.filter(n => n.has_suffix(".json")) is [model] else {
    raise InvalidArgument("exactly one of the files should be the model JSON")
  }
  files_with(model, weights_prefix="", read=path => {
    let name = match path.rev_find("/") {
      Some(i) => path[i + 1:].to_owned()
      None => path
    }
    guard names.contains(name) else {
      raise @tf.TfError::InvalidArgument(
        "Weight file \{name} has not been selected",
      )
    }
    read(name)
  })
}

///|
extern "js" fn js_local_models() -> FixedArray[String] =
  #|() => Array.from({ length: localStorage.length }, (_, i) => localStorage.key(i))
  #|  .filter((key) => key.startsWith('tensorflowjs_models/') && key.endsWith('/info'))
  #|  .map((key) => key.slice('tensorflowjs_models/'.length, -'/info'.length))

///|
extern "js" fn js_remove_items(prefix : String) -> Unit =
  #|(prefix) => {
  #|  for (const name of ['info', 'model_topology', 'weight_specs', 'weight_data', 'model_metadata']) {
  #|    localStorage.removeItem(prefix + name);
  #|  }
  #|}

///|
/// The names of all models in the local storage.
pub fn LocalStorage::list() -> Array[String] {
  Array::from_fixed_array(js_local_models())
}

///|
/// Deletes the model.
pub fn LocalStorage::remove(self : LocalStorage) -> Unit {
  js_remove_items(self.key(""))
}

///|
/// The names of all models in the database.
pub async fn IndexedDb::list() -> Array[String] {
  Array::from_fixed_array(js_keys(js_database("list", "", "", "", b"").wait()))
}

///|
/// Deletes the model.
pub async fn IndexedDb::remove(self : IndexedDb) -> Unit {
  js_database("delete", self.path, "", "", b"").wait() |> ignore
}

///|
pub extend LocalStorage with IoHandler::{load, save}

///|
pub extend IndexedDb with IoHandler::{load, save}

///|
pub extend Downloads with IoHandler::{load, save}
