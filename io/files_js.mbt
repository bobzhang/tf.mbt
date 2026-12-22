///|
#external
priv type JsFile

///|
extern "js" fn js_read_file(path : String) -> @js_async.Promise[Bytes] =
  #|async (path) => {
  #|  const fs = globalThis.process?.getBuiltinModule?.('fs');
  #|  if (!fs) throw new Error('files are only available in Node.js');
  #|  return new Uint8Array(await fs.promises.readFile(path));
  #|}

///|
extern "js" fn js_write_file(
  path : String,
  bytes : Bytes,
) -> @js_async.Promise[Unit] =
  #|async (path, bytes) => {
  #|  const fs = globalThis.process?.getBuiltinModule?.('fs');
  #|  if (!fs) throw new Error('files are only available in Node.js');
  #|  await fs.promises.writeFile(path, bytes);
  #|}

///|
extern "js" fn js_fetch(url : String) -> @js_async.Promise[Bytes] =
  #|async (url) => {
  #|  const response = await fetch(url);
  #|  if (!response.ok) {
  #|    throw new Error(`Request to ${url} failed with status code ${response.status}`);
  #|  }
  #|  return new Uint8Array(await response.arrayBuffer());
  #|}

///|
/// Loads and saves models in the file system of Node.js. `path` is that of the
/// `model.json`; the file `model.weights.bin` with the weights is put next to it.
pub fn files(path : String) -> Files {
  files_with(path, read=path => js_read_file(path).wait(), write=(path, bytes) => {
    js_write_file(path, bytes).wait()
  })
}

///|
/// Loads a model from a server, given the URL of its `model.json`.
pub fn http(url : String, weights_prefix? : String) -> Files {
  files_with(url, weights_prefix?, read=url => js_fetch(url).wait())
}
