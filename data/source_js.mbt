///|
/// Something that returns pieces of data until there are no more. It returns an empty
/// piece at the end.
#external
priv type JsReader

///|
extern "js" fn open_file(path : String) -> @js_async.Promise[JsReader] =
  #|async (path) => {
  #|  const fs = globalThis.process?.getBuiltinModule?.('fs');
  #|  if (!fs) throw new Error('files are only available in Node.js');
  #|  const file = await fs.promises.open(path);
  #|  return {
  #|    async next() {
  #|      const { bytesRead, buffer } = await file.read(new Uint8Array(1 << 16));
  #|      return buffer.subarray(0, bytesRead);
  #|    },
  #|    close() { file.close(); },
  #|  };
  #|}

///|
extern "js" fn open_url(url : String) -> @js_async.Promise[JsReader] =
  #|async (url) => {
  #|  const response = await fetch(url);
  #|  if (!response.ok) {
  #|    throw new Error(`Request to ${url} failed with status code ${response.status}`);
  #|  }
  #|  const reader = response.body.getReader();
  #|  return {
  #|    async next() {
  #|      for (;;) {
  #|        const { done, value } = await reader.read();
  #|        if (done) return new Uint8Array(0);
  #|        if (value.length > 0) return value;
  #|      }
  #|    },
  #|    close() { reader.cancel().catch(() => {}); },
  #|  };
  #|}

///|
extern "js" fn JsReader::next(self : JsReader) -> @js_async.Promise[Bytes] =
  #|(reader) => reader.next()

///|
extern "js" fn JsReader::close(self : JsReader) -> Unit =
  #|(reader) => reader.close()

///|
fn from_reader(name : String, open : async () -> JsReader) -> Source {
  {
    name,
    open: group => {
      let reader = open()
      group.add_defer(() => reader.close())
      Stream::new(() => {
        match reader.next().wait() {
          [] => None
          chunk => Some(chunk)
        }
      })
    },
  }
}

///|
/// A file in Node.js, which is read in pieces.
pub fn file(path : String) -> Source {
  from_reader(path, () => open_file(path).wait())
}

///|
/// Data from a server, which is processed while it is loading.
pub fn url(url : String) -> Source {
  from_reader(url, () => open_url(url).wait())
}
