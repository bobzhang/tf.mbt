// A small language model that was trained by others continues a text. Its weights take 4 and
// 8 bits, and the GPU computes with them as they are.

///|
/// The model stops after this many tokens, to let the reader catch up.
const LONGEST : Int32 = 300

///|
/// The model avoids tokens that are among this many last ones, and phrases that are among
/// more of them. Without that, most of what it writes are repetitions.
const RECENT : Int32 = 128

///|
const PHRASES : Int32 = 512

///|
/// The last tokens of a vector, or all if there are not that many
fn last(tokens : @tf.Tensor, count : Int32) -> @tf.Tensor raise @tf.TfError {
  let count = Int32::min(tokens.size(), count)
  tokens.slice([tokens.size() - count], [count])
}

///|
/// A text that visitor and model write together
struct Story {
  writer : @nlp.Gpt2Writer
  tokenizer : @nlp.BytePairTokenizer
  end : Int32
  /// The tokens that the writer knows, apart from the last one, which it has not read yet
  seen : Array[Int32]
}

///|
fn Story::new(
  weights : @nlp.Gpt2Weights,
  tokenizer : @nlp.BytePairTokenizer,
) -> Story raise {
  guard tokenizer.token_to_id("<|endoftext|>") is Some(end) else {
    fail("there is no token for the end of a text")
  }
  // The published models never learned to use their last position: during training, no token
  // came after it.
  let writer = @nlp.Gpt2Writer::new(weights, capacity=weights.max_length() - 1)
  { writer, tokenizer, end, seen: [], }
}

///|
/// Replaces the text by other tokens. Returns those that the writer has to read: what is the
/// same as before at the start, it knows already.
fn Story::replace(self : Story, tokens : Array[Int32]) -> @tf.Tensor raise {
  // The last one has to be read again for its scores.
  let known = Int32::min(self.writer.length, self.seen.length())
    |> Int32::min(tokens.length() - 1)
  let mut same = 0
  while same < known && tokens[same] == self.seen[same] {
    same += 1
  }
  self.writer.rewind(same)
  self.seen.clear()
  self.seen.append(tokens)
  @tf.tensor(tokens[same:].to_owned(), dtype=I32)
}

///|
/// The last tokens of a text that is too long, so that there is room to go on.
fn Story::shorten(self : Story, tokens : Array[Int32]) -> Array[Int32] {
  let half = self.writer.capacity / 2
  if tokens.length() < self.writer.capacity {
    tokens
  } else {
    tokens[tokens.length() - half:].to_owned()
  }
}

///|
/// The last tokens that are known to the host
fn Story::recent(self : Story) -> @tf.Tensor raise {
  let from = Int32::max(0, self.seen.length() - PHRASES)
  @tf.tensor(self.seen[from:].to_owned(), dtype=I32)
}

///|
/// Continues the text until it ends or `add` returns false. `add` gets every new token.
///
/// The GPU starts with the next token before the host knows the last one. Otherwise it would
/// have nothing to do while that is on its way.
async fn Story::continue_(
  self : Story,
  text : String,
  choose : (@tf.Tensor) -> @tf.Tensor raise @tf.TfError,
  add : async (Int32) -> Bool,
) -> Unit {
  let tokens = self.shorten([self.end, ..self.tokenizer.encode(text)])
  let mut next = self.replace(tokens)
  let mut recent = self.recent()
  @async.with_task_group(group => {
    let reads : Array[@async.Task[Array[Double]]] = []
    while true {
      if self.writer.length + next.size() > self.writer.capacity {
        // Only here, everything has to be known before going on.
        for read in reads {
          let id = read.wait()[0].to_int()
          self.seen.push(id)
          if id == self.end || !add(id) {
            @tf.dispose([next, recent])
            return
          }
        }
        reads.clear()
        @tf.dispose([next, recent])
        next = self.replace(self.shorten(self.seen.copy()))
        recent = self.recent()
      }
      let (chosen, later) = @tf.tidy(() => {
        let scores = self.writer.read(next)
          |> @nlp.discourage(last(recent, RECENT), penalty=0.3)
          |> @nlp.discourage_phrases(recent, penalty=3)
        let chosen = choose(scores)
        (chosen, last(@tf.concat([recent, chosen]), PHRASES))
      })
      @tf.dispose([next, recent])
      next = chosen.clone()
      recent = later
      reads.push(
        group.spawn(() => {
          let id = chosen.read_data()
          chosen.dispose()
          id
        }),
      )
      if reads.length() > 1 {
        let id = reads.remove(0).wait()[0].to_int()
        self.seen.push(id)
        if id == self.end || !add(id) {
          break
        }
      }
    }
    @tf.dispose([next, recent])
  })
}

///|
/// Prints how fast the model is, with and without the memory for earlier tokens.
async fn measure(gpu : @webgpu.WebGpuBackend, story : Story) -> Unit {
  let { writer, .. } = story
  let token = @tf.tensor([17], dtype=I32)
  for length in [128, 512, 1000] {
    let ids = @tf.tensor(Array::makei(length, i => 100 + i * 7), dtype=I32)
    let step = async fn(ids : @tf.Tensor) {
      let id = @tf.tidy(() => @nlp.choose_token(writer.read(ids)))
      id.read_data() |> ignore
      id.dispose()
    }
    @ui.measure(gpu, "reading \{length} tokens at once", 9, () => {
      writer.rewind(0)
      step(ids)
    })
    @ui.measure(gpu, "token \{length + 1}", 30, () => {
      writer.rewind(length)
      step(token)
    })
    ids.dispose()
  }
  token.dispose()
  writer.rewind(0)
  for text in ["The", "The", "The"] {
    let mut count = 0
    let start = @ui.now()
    story.continue_(
      text,
      scores => @nlp.choose_token(scores, temperature=1, min_p=0),
      _ => {
        count += 1
        count < 200
      },
    )
    let ms = (@ui.now() - start) / count.to_double()
    println("\{count} tokens, \{(1000.0 / ms).round()} per second")
  }
  println("\{megabytes(gpu.counters().bytes)} in use")
  println("Finished")
}

///|
fn megabytes(bytes : Double) -> String {
  "\{(bytes / 1.0e6).round().to_int()} MB"
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  // The page says so itself, see webgpu.js.
  guard gpu is Some(gpu) else { return }
  @tf.register_backend("webgpu", gpu, priority=3)
  let from = match @ui.query("from") {
    "" => "model/"
    from => from
  }
  let files = @io.files_with("\{from}model.json", read=path => {
    load(path, (length, total) => {
      let all = if total > 0 { " of \{megabytes(total)}" } else { "" }
      @ui.show("state", "Loading \{megabytes(length)}\{all}")
    }).wait()
  })
  let (weights, tokenizer) = @nlp.gpt2_from_artifacts(files.load()) catch {
    e => {
      println("Cannot load the model: \{e}")
      @ui.show("state", "The model could not be loaded. Is there a connection?")
      return
    }
  }
  let story = Story::new(weights, tokenizer)
  if @ui.query("measure") != "" {
    measure(gpu, story)
    return
  }
  @ui.show(
    "size",
    "\{(weights.size().to_double() / 1.0e6).round().to_int()} million in \{megabytes(weights.byte_size().to_double())}",
  )
  let show_memory = () => @ui.show("memory", megabytes(gpu.counters().bytes))
  @ui.show("state", "Ready")
  set_writing(false)
  while true {
    if !@ui.clicked("go") {
      @browser.next_frame()
      continue
    }
    set_writing(true)
    @ui.show("state", "Writing")
    let text = @ui.text("text")
    let written = []
    let mut shown = @ui.now()
    let mut start = 0.0
    let show = () => {
      set_text("text", text + tokenizer.decode(written))
      shown = @ui.now()
      if written.length() > 1 {
        let seconds = (shown - start) / 1000
        let rate = (written.length() - 1).to_double() / seconds
        @ui.show("rate", "\{rate.round().to_int()} tokens per second")
      }
      show_memory()
    }
    story.continue_(
      text,
      scores => {
        @nlp.choose_token(
          scores,
          temperature=@ui.number("temperature"),
          min_p=0.05,
        )
      },
      id => {
        if written.is_empty() {
          // Before, it had to read the text.
          start = @ui.now()
        }
        written.push(id)
        if @ui.now() - shown > 30 {
          show()
        }
        written.length() < LONGEST && !@ui.clicked("go")
      },
    )
    show()
    @ui.show(
      "state",
      if story.seen.last() == Some(story.end) {
        "The model ended the text here"
      } else {
        "Ready"
      },
    )
    set_writing(false)
  }
}
