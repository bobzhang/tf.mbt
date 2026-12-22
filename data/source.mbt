///|
/// Where bytes come from: `bytes`, `text`, `file` or `url`.
pub struct Source {
  /// For error messages.
  name : String
  priv open : async (@async.TaskGroup) -> Stream[Bytes]
}

///|
/// A source with its own way to read. `start` is called for every pass over the data. It
/// returns a function that returns pieces of any size, and `None` at the end.
pub fn Source::new(
  name : String,
  start : async () -> async () -> Bytes?,
) -> Source {
  { name, open: _ => Stream::new(start()), }
}

///|
/// Data that is already in memory.
pub fn bytes(data : Bytes) -> Source {
  Source::new("bytes", () => {
    let mut done = false
    () => {
      if done {
        None
      } else {
        done = true
        Some(data)
      }
    }
  })
}

///|
/// Text that is already in memory.
pub fn text(data : String) -> Source {
  bytes(@utf8.encode(data))
}

///|
/// The content in pieces, as they are read.
pub fn Source::chunks(self : Source) -> Dataset[Bytes] {
  { size: Unknown, open: self.open, }
}

///|
/// The lines of a text in UTF-8, without line ends. Only the current piece is in memory.
///
/// ```mbt check
/// async test {
///   let lines = @data.text("first\r\nsecond\n").lines()
///   assert_eq(lines.to_array(), ["first", "second"])
/// }
/// ```
pub fn Source::lines(self : Source) -> Dataset[String] {
  {
    size: Unknown,
    open: group => {
      let chunks = (self.open)(group)
      let mut chunk : BytesView = b""
      let mut start = 0
      let mut first = true
      // The beginning of a line that continues in the next chunk.
      let line = @buffer.Buffer()
      let finish = () => {
        let mut data = line.contents()[:]
        line.reset()
        if data is [.. rest, b'\r'] {
          data = rest
        }
        // A byte order mark
        if first && data is [0xEF, 0xBB, 0xBF, .. rest] {
          data = rest
        }
        first = false
        @utf8.decode_lossy(data)
      }
      Stream::new(() => {
        for ;; {
          let mut end = start
          while end < chunk.length() && chunk[end] != b'\n' {
            end += 1
          }
          line.write_bytesview(chunk[start:end])
          if end < chunk.length() {
            start = end + 1
            return Some(finish())
          }
          match chunks.next() {
            Some(next) => {
              chunk = next[:]
              start = 0
            }
            None => {
              chunk = b""
              start = 0
              return if line.is_empty() { None } else { Some(finish()) }
            }
          }
        }
      })
    },
  }
}
