///|
/// Files are not available on this target.
pub fn file(path : String) -> Source {
  Source::new(path, () => {
    raise @tf.TfError::Unsupported("files are not available on this target")
  })
}

///|
/// Servers are not available on this target.
pub fn url(url : String) -> Source {
  Source::new(url, () => {
    raise @tf.TfError::Unsupported("HTTP is not available on this target")
  })
}
