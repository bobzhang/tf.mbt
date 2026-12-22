///|
/// Not available for this target, use `files_with`.
pub fn files(path : String) -> Files {
  files_with(path, read=_ => {
    raise @tf.TfError::Unsupported("this target cannot read files")
  })
}

///|
/// Not available for this target, use `files_with`.
pub fn http(url : String, weights_prefix? : String) -> Files {
  files_with(url, weights_prefix?, read=_ => {
    raise @tf.TfError::Unsupported("this target has no access to the network")
  })
}
