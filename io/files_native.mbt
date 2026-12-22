///|
/// Loads and saves models in the file system. `path` is that of the `model.json`; the
/// file `model.weights.bin` with the weights is put next to it.
pub fn files(path : String) -> Files {
  files_with(path, read=path => @fs.read_binary(path), write=(path, bytes) => {
    @fs.write_binary(path, bytes, create_mode=CreateOrTruncate)
  })
}

///|
/// Loads a model from a server, given the URL of its `model.json`.
pub fn http(url : String, weights_prefix? : String) -> Files {
  files_with(url, weights_prefix?, read=url => {
    let (header, body) = @http.get(url)
    guard header.code == 200 else {
      raise @tf.TfError::InvalidArgument(
        "Request to \{url} failed with status code \{header.code}",
      )
    }
    body.binary()
  })
}
