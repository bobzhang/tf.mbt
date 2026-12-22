// The classic first task for neural networks: which digit is this? A convolutional network
// learns it from handwritten digits on this page, and then reads what the visitor draws.

///|
const BATCH : Int32 = 128

///|
/// Batches between two updates of the page
const STEPS : Int32 = 10

///|
/// Digits for measuring how good the network is while it learns
const SAMPLE : Int32 = 1000

///|
/// After seeing everything this often, the network hardly gets better.
const EPOCHS : Int32 = 5

///|
fn network() -> @layers.Model raise {
  let model = @layers.sequential(input_shape=[SIDE, SIDE, 1], [
    @layers.conv2d(16, [3, 3], activation=Relu),
    @layers.max_pooling2d(),
    @layers.conv2d(32, [3, 3], activation=Relu),
    @layers.max_pooling2d(),
    @layers.flatten(),
    @layers.dropout(0.25),
    @layers.dense(64, activation=Relu),
    @layers.dense(10, activation=Softmax),
  ])
  model.compile(optimizer=@tf.adam(learning_rate=0.002), loss=[
    SparseCategoricalCrossentropy,
  ])
  model
}

///|
struct Trainer {
  digits : Digits
  model : @layers.Model
  random : @random.Rand
  /// The digits to learn from, in random order
  order : FixedArray[Int32]
  mut next : Int32
  mut epochs : Int32
  /// How many digits it has seen
  mut seen : Int32
  /// Milliseconds
  mut time : Double
  losses : Array[Double]
}

///|
fn Trainer::new(digits : Digits) -> Trainer raise {
  let t = {
    digits,
    model: network(),
    random: @random.Rand(),
    order: FixedArray::makei(digits.count() - TESTS, i => i),
    next: 0,
    epochs: 0,
    seen: 0,
    time: 0,
    losses: [],
  }
  t.shuffle()
  t
}

///|
fn Trainer::shuffle(self : Trainer) -> Unit {
  for i = self.order.length() - 1; i > 0; i = i - 1 {
    let j = self.random.int(limit=i + 1)
    let x = self.order[i]
    self.order[i] = self.order[j]
    self.order[j] = x
  }
}

///|
/// Learns from the next few batches.
async fn Trainer::step(self : Trainer) -> Unit {
  let start = @ui.now()
  let count = Int32::min(STEPS * BATCH, self.order.length() - self.next)
  let (x, y) = self.digits.batch(
    FixedArray::makei(count, i => self.order[self.next + i]),
  )
  let history = self.model.fit_async(x, y, batch_size=BATCH, shuffle=false)
  @tf.dispose([x, y])
  self.losses.push(history.values["loss"][0])
  self.seen += count
  self.next += count
  if self.next >= self.order.length() {
    self.next = 0
    self.epochs += 1
    self.shuffle()
  }
  self.time += @ui.now() - start
}

///|
/// The most likely digit for some of those that the network does not learn from.
async fn Trainer::guesses(
  self : Trainer,
  indices : FixedArray[Int32],
) -> Array[Double] {
  let best = @tf.tidy(() => {
    let (x, _) = self.digits.batch(indices)
    self.model.predict(x).arg_max(axis=1)
  })
  let result = best.read_data()
  best.dispose()
  result
}

///|
/// Shows how good the network is, and some digits that it gets wrong. Uses the first
/// `count` digits for tests.
async fn Trainer::test_on(self : Trainer, count : Int32) -> Double {
  let first = self.order.length()
  let wrong = []
  let captions = []
  let mut errors = 0
  for from = 0; from < count; from = from + 1000 {
    let indices = FixedArray::makei(Int32::min(1000, count - from), i => {
      first + from + i
    })
    for i, guess in self.guesses(indices) {
      let label = self.digits.label(indices[i])
      if guess != label.to_double() {
        errors += 1
        if wrong.length() < 12 {
          wrong.push(indices[i])
          captions.push("\{label}, not \{guess.to_int()}")
        }
      }
    }
  }
  self.digits.show(
    "wrong",
    FixedArray::from_array(wrong),
    FixedArray::from_array(captions),
  )
  1 - errors.to_double() / count.to_double()
}

///|
fn percent(x : Double) -> String {
  let tenths = (x * 1000).round().to_int()
  "\{tenths / 10}.\{tenths % 10} %"
}

///|
/// Shows what the network thinks of the drawing.
async fn Trainer::read_drawing(self : Trainer) -> Unit {
  let pixels = read_drawing("drawing", "preview")
  if pixels.length() == 0 {
    show_bars("bars", [])
    @ui.show("answer", "Draw a digit")
    return
  }
  let y = @tf.tidy(() => {
    self.model.predict(@tf.Tensor::from_buffer(F32(pixels), [1, SIDE, SIDE, 1]))
  })
  let values = y.read_data()
  y.dispose()
  show_bars("bars", FixedArray::from_array(values))
  let mut best = 0
  for i, value in values {
    if value > values[best] {
      best = i
    }
  }
  @ui.show(
    "answer",
    if values[best] > 0.8 {
      "This is a \{best}"
    } else {
      "Maybe a \{best}?"
    },
  )
}

///|
extern "js" fn set_checked(id : String, value : Bool) -> Unit =
  #|(id, value) => { document.getElementById(id).checked = value; }

///|
fn Trainer::dispose(self : Trainer) -> Unit {
  self.model.dispose()
}

///|
fn Trainer::show_progress(self : Trainer) -> Unit {
  @ui.show("seen", "\{self.seen}")
  @ui.show("time", "\{(self.time / 100).round() / 10} s")
  @ui.show(
    "loss",
    "\{(self.losses[self.losses.length() - 1] * 1000).round() / 1000}",
  )
  @ui.show("tensors", "\{@tf.memory().num_tensors}")
  @ui.plot("losses", self.losses)
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  // The page says so itself, see webgpu.js.
  guard gpu is Some(gpu) else { return }
  @tf.register_backend("webgpu", gpu, priority=3)
  start_drawing("drawing")
  let from = match @ui.query("from") {
    "" => "https://storage.googleapis.com/learnjs-data/model-builder/"
    from => from
  }
  let digits = load_digits(from).wait() catch {
    e => {
      println("Cannot load the digits: \{e}")
      @ui.show(
        "state", "The digits could not be loaded. Is there a connection?",
      )
      return
    }
  }
  let mut trainer = Trainer::new(digits)
  if @ui.query("measure") != "" {
    let epochs = @string.parse_int(@ui.query("measure"))
    while trainer.epochs < epochs {
      let epoch = trainer.epochs
      while trainer.epochs == epoch {
        trainer.step()
      }
      println(
        "epoch \{trainer.epochs}: \{(trainer.time / 100).round() / 10} s, \{percent(trainer.test_on(TESTS))} right",
      )
    }
    @ui.measure(gpu, "\{STEPS} training steps", 9, () => trainer.step())
    println("Finished")
    return
  }
  let mut version = -1
  let mut steps = 0
  while true {
    if @ui.clicked("clear") {
      clear_drawing("drawing")
    }
    let mut changed = version != drawing_version("drawing")
    if @ui.clicked("restart") {
      trainer.dispose()
      trainer = Trainer::new(digits)
      steps = 0
      set_checked("train", true)
      changed = true
    }
    if @ui.checked("train") {
      let epoch = trainer.epochs
      trainer.step()
      steps += 1
      trainer.show_progress()
      if trainer.epochs > epoch {
        @ui.show("accuracy", percent(trainer.test_on(TESTS)))
        if trainer.epochs == EPOCHS {
          set_checked("train", false)
        }
      } else if steps % 5 == 0 || steps == 1 {
        @ui.show("accuracy", percent(trainer.test_on(SAMPLE)))
      }
      changed = true
    }
    @ui.show(
      "state",
      if @ui.checked("train") {
        "Learning, round \{trainer.epochs + 1}"
      } else {
        "Finished learning"
      },
    )
    if changed {
      version = drawing_version("drawing")
      trainer.read_drawing()
    }
    @browser.next_frame()
  }
}
