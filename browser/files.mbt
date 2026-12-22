///|
/// A `File` or `Blob`.
#external
pub type File

///|
extern "js" fn js_files(id : String) -> FixedArray[File] =
  #|(id) => [...(document.getElementById(id).files ?? [])]

///|
/// The files that the user has chosen with the `<input type="file">` with this id.
pub fn chosen_files(id : String) -> Array[File] raise @tf.TfError {
  check_element(id, ["input"])
  Array::from_fixed_array(js_files(id))
}

///|
/// The name of the file. It is empty for a `Blob`.
pub extern "js" fn File::name(self : File) -> String =
  #|(file) => file.name ?? ''

///|
/// The size in bytes.
pub extern "js" fn File::size(self : File) -> Double =
  #|(file) => file.size

///|
extern "js" fn js_read(
  file : File,
  start : Double,
  end : Double,
) -> @js_async.Promise[Bytes] =
  #|async (file, start, end) => new Uint8Array(await file.slice(start, end).arrayBuffer())

///|
/// The content for a data pipeline: it is read in pieces of 1 MB.
///
/// ```mbt nocheck
/// let table = @data.csv(@browser.chosen_files("table")[0].source())
/// ```
pub fn File::source(self : File) -> @data.Source {
  @data.Source::new(self.name(), () => {
    let mut offset = 0.0
    () => {
      let start = offset
      if start >= self.size() {
        return None
      }
      offset += 1048576
      Some(js_read(self, start, offset).wait())
    }
  })
}

///|
/// Loads a model from files that the user has chosen: the JSON file, and those with the
/// weights. This is what `@io.downloads` saves.
pub fn model_files(files : Array[File]) -> @io.Files raise @tf.TfError {
  @io.browser_files(files.map(f => f.name()), name => {
    for file in files {
      if file.name() == name {
        return js_read(file, 0, file.size()).wait()
      }
    }
    b""
  })
}
