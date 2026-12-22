// A small GPT that learns, on this page, to write like the source code of this library:
// one character at a time, with nothing to start from.

///|
/// Files to learn from. tools/pages/build.cjs reads this list as well.
let sources : Array[String] = [
  "ops_basic.mbt", "ops_array.mbt", "ops_nn.mbt", "ops_reduction.mbt", "ops_linalg.mbt",
  "ops_losses.mbt", "ops_image.mbt", "engine.mbt", "tensor.mbt", "gradients.mbt",
  "optimizer.mbt", "kernel_gradients.mbt", "layers/core_layers.mbt", "layers/conv_layers.mbt",
  "layers/recurrent.mbt", "layers/training.mbt", "layers/transformer.mbt", "layers/attention.mbt",
  "layers/model.mbt", "graph/executor.mbt",
]

///|
/// Characters the network sees at a time
const CONTEXT : Int32 = 128

///|
const FEATURES : Int32 = 192

///|
const LAYERS : Int32 = 4

///|
const HEADS : Int32 = 6

///|
const BATCH : Int32 = 32

///|
struct Writer {
  /// All different characters, sorted by how often they occur
  letters : Array[Char]
  codes : Map[Char, Int32]
  /// The text as numbers
  text : @tf.Tensor
  length : Int32
  model : @layers.Model
  embedding : @tf.Variable
  optimizer : @tf.Optimizer
  random : @random.Rand
  losses : Array[Double]
}

///|
fn Writer::new(text : String) -> Writer raise {
  let counts : Map[Char, Int32] = Map([])
  for c in text {
    counts[c] = counts.get(c).unwrap_or(0) + 1
  }
  let letters = counts.keys().collect()
  letters.sort_by((a, b) => counts[b].compare(counts[a]))
  let codes = Map([])
  for i, c in letters {
    codes[c] = i
  }
  let numbers = text.iter().map(c => codes[c]).collect()
  let model = @nlp.gpt2_backbone(
    vocabulary_size=letters.length(),
    num_layers=LAYERS,
    num_heads=HEADS,
    hidden_dim=FEATURES,
    intermediate_dim=4 * FEATURES,
    dropout=0,
    max_sequence_length=CONTEXT,
  )
  // The same vectors stand for letters in the input and in the output.
  let embedding = model.layer("token_embedding").weights()[0].variable
  {
    letters,
    codes,
    text: @tf.tensor(numbers, dtype=I32),
    length: numbers.length(),
    model,
    embedding,
    optimizer: @tf.adam(learning_rate=0.001, beta2=0.99),
    random: @random.Rand(),
    losses: [],
  }
}

///|
/// How likely the network finds every letter as the next one, for texts of shape
/// `[batch, letters]`: numbers of shape `[batch * letters, all letters]`.
fn Writer::scores(self : Writer, texts : @tf.Tensor) -> @tf.Tensor raise {
  let mask = @tf.ones(texts.shape, dtype=Bool)
  let y = self.model.call([texts, mask], training=true)[0]
  y.reshape([-1, FEATURES]).mat_mul(self.embedding.value(), transpose_b=true)
}

///|
/// One step of training with random parts of the text.
async fn Writer::learn(self : Writer, read~ : Bool) -> Unit {
  let step = self.losses.length()
  // Start slowly, end slowly
  let warm = Double::min(1, (step + 1).to_double() / 50)
  self.optimizer.set_learning_rate(
    0.002 * warm / (1.0 + step.to_double() / 1500),
  )
  let loss = @tf.tidy(() => {
    let starts = Array::makei(BATCH, _ => {
      self.random.int(limit=self.length - CONTEXT - 1)
    })
    let places = @tf.tensor(starts, shape=[BATCH, 1], dtype=I32).add(
      @tf.range(0, CONTEXT.to_double(), dtype=I32),
    )
    let texts = self.text.gather(places)
    let next = self.text.gather(places.add(1)).flatten()
    self.optimizer.minimize(
      () => {
        self
        .scores(texts)
        .log_softmax()
        .gather(next.expand_dims(axis=1), axis=1, batch_dims=1)
        .mean()
        .neg()
      },
      variables=self.model.trainable_weights().map(w => w.variable),
    )
  })
  if read {
    self.losses.push(loss.read_data()[0])
  } else {
    self.losses.push(self.losses.last().unwrap_or(5))
  }
  loss.dispose()
}

///|
/// Adds one letter to the text.
async fn Writer::write(
  self : Writer,
  written : Array[Int32],
  temperature : Double,
) -> Char {
  let from = Int32::max(0, written.length() - CONTEXT)
  let seen = written[from:].to_owned()
  // Always compute with the full size: the letters after the end change nothing.
  let last = seen.length() - 1
  while seen.length() < CONTEXT {
    seen.push(0)
  }
  let chances = @tf.tidy(() => {
    self
    .scores(@tf.tensor(seen, shape=[1, CONTEXT], dtype=I32))
    .narrow(0, start=last, end=last + 1)
    .div(temperature)
    .softmax()
  })
  let data = chances.read_data()
  chances.dispose()
  let mut rest = self.random.double()
  let mut next = 0
  for i, p in data {
    next = i
    rest -= p
    if rest < 0 {
      break
    }
  }
  written.push(next)
  self.letters[next]
}

///|
/// Prints what training and writing cost.
async fn measure(gpu : @webgpu.WebGpuBackend, writer : Writer) -> Unit {
  @ui.measure(gpu, "training step", 10, () => writer.learn(read=true))
  let written = [0]
  @ui.measure(gpu, "one letter", 20, () => writer.write(written, 1) |> ignore)
  println("loss \{writer.losses[writer.losses.length() - 1]}")
  println("Finished")
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  // The page says so itself, see webgpu.js.
  guard gpu is Some(gpu) else { return }
  @tf.register_backend("webgpu", gpu, priority=3)
  let texts = []
  for name in sources {
    texts.append(@data.url("../../" + name).lines().to_array())
  }
  let writer = Writer::new(texts.join("\n"))
  if @ui.query("measure") != "" {
    measure(gpu, writer)
    return
  }
  let count = writer.model
    .trainable_weights()
    .fold(init=0, (sum, w) => sum + w.variable.value().size())
  @ui.show("size", "\{count} numbers, \{writer.letters.length()} letters")
  let mut text = "///|\n"
  let mut written = text.iter().map(c => writer.codes[c]).collect()
  let speed = @ui.Rate::new()
  while true {
    if @ui.checked("train") {
      writer.learn(read=true)
      let n = writer.losses.length()
      if speed.tick() {
        @ui.show(
          "rate",
          "\{(speed.per_second * 10).round() / 10} steps per second",
        )
        @ui.show("steps", "\{n}")
        @ui.show("loss", "\{(writer.losses[n - 1] * 1000).round() / 1000}")
        @ui.show("tensors", "\{@tf.memory().num_tensors}")
        @ui.plot("losses", writer.losses)
      }
    }
    if @ui.checked("write") {
      for _ in 0..<(if @ui.checked("train") { 2 } else { 6 }) {
        text += writer.write(written, @ui.number("temperature")).to_string()
      }
      if @ui.clicked("clear") || text.length() > 3000 {
        text = "///|\n"
        written = text.iter().map(c => writer.codes[c]).collect()
      }
      @ui.show("text", text)
    }
    @browser.next_frame()
  }
}
