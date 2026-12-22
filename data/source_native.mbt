///|
/// A file, which is read in pieces.
pub fn file(path : String) -> Source {
  {
    name: path,
    open: group => {
      let file = @fs.open(path, mode=ReadOnly)
      group.add_defer(() => file.close())
      Stream::new(() => file.read())
    },
  }
}

///|
/// Data from a server.
pub fn url(url : String) -> Source {
  Source::new(url, () => {
    let (header, body) = @http.get(url)
    guard header.code == 200 else {
      raise @tf.TfError::InvalidArgument(
        "Request to \{url} failed with status code \{header.code}",
      )
    }
    let mut data = Some(body.binary())
    () => {
      let r = data
      data = None
      r
    }
  })
}
