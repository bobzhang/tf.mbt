// A neural cellular automaton (https://distill.pub/2020/growing-ca): all cells follow the
// same small network, which only sees their neighbors, and grow a picture together. It is
// trained on this page, through dozens of steps of the automaton at a time.

///|
/// Numbers per cell. The first four are its color and opacity.
const CHANNELS : Int32 = 16

///|
const HIDDEN : Int32 = 96

///|
/// Side of the pictures used for training
const SIDE : Int32 = 40

///|
/// States that training continues from
const POOL : Int32 = 128

///|
const BATCH : Int32 = 4

///|
struct Automaton {
  /// Every cell sees itself and the slopes in both directions.
  perception : @tf.Tensor
  hidden : @tf.Variable
  hidden_bias : @tf.Variable
  output : @tf.Variable
}

///|
fn Automaton::new() -> Automaton raise {
  let see = [0.0, 0, 0, 0, 1, 0, 0, 0, 0]
  let across = [-0.125, 0, 0.125, -0.25, 0, 0.25, -0.125, 0, 0.125]
  let filter = []
  for i in 0..<9 {
    for _ in 0..<CHANNELS {
      filter.append([see[i], across[i], across[i % 3 * 3 + i / 3]])
    }
  }
  let inputs = 3 * CHANNELS
  let limit = (6.0 / (inputs + HIDDEN).to_double()).sqrt()
  {
    perception: @tf.tensor(filter, shape=[3, 3, CHANNELS, 3]),
    hidden: @tf.variable(
      @tf.random_uniform([1, 1, inputs, HIDDEN], min=-limit, max=limit),
    ),
    hidden_bias: @tf.variable(@tf.zeros([HIDDEN])),
    // At first, nothing changes.
    output: @tf.variable(@tf.zeros([1, 1, HIDDEN, CHANNELS])),
  }
}

///|
/// Cells are alive if they or a neighbor are visible.
fn living(cells : @tf.Tensor) -> @tf.Tensor raise {
  cells
  .narrow(3, start=3, end=4)
  .max_pool([3, 3], strides=[1, 1], pad=Same)
  .greater(0.1)
  .cast(F32)
}

///|
/// One step for cells of shape `[batch, height, width, CHANNELS]`. Cells are not
/// synchronized: each of them only changes in half of the steps.
fn Automaton::step(self : Automaton, cells : @tf.Tensor) -> @tf.Tensor raise {
  @tf.tidy(() => {
    let alive = living(cells)
    let change = cells
      .depthwise_conv2d(self.perception, pad=Same)
      .conv2d(self.hidden.value())
      .add(self.hidden_bias)
      .relu()
      .conv2d(self.output.value())
    let shape = cells.shape
    let awake = @tf.random_uniform([shape[0], shape[1], shape[2], 1])
      .less(0.5)
      .cast(F32)
    let next = cells.add(change.mul(awake))
    next.mul(alive.mul(living(next)))
  })
}

///|
/// A single living cell in the center of every picture.
fn seed(count : Int32, side : Int32) -> @tf.Tensor raise {
  @tf.tidy(() => {
    let middle = @tf.range(0, side.to_double())
      .equal((side / 2).to_double())
      .cast(F32)
    let place = middle
      .reshape([1, side, 1, 1])
      .mul(middle.reshape([1, 1, side, 1]))
    let channels = @tf.range(0, CHANNELS.to_double()).greater_equal(3).cast(F32)
    place.mul(channels).tile([count, 1, 1, 1])
  })
}

///|
/// 0 inside of circles and 1 outside, of shape `[circles, side, side, 1]`. The numbers
/// are relative to the size.
fn holes(
  circles : Array[(Double, Double, Double)],
  side : Int32,
) -> @tf.Tensor raise {
  @tf.tidy(() => {
    let n = circles.length()
    let at = @tf.range(0, side.to_double()).add(0.5).div(side)
    let part = (f : ((Double, Double, Double)) -> Double) => {
      @tf.tensor(circles.map(f), shape=[n, 1, 1, 1])
    }
    let dx = at.reshape([1, 1, side, 1]).sub(part(c => c.0))
    let dy = at.reshape([1, side, 1, 1]).sub(part(c => c.1))
    dx.square().add(dy.square()).greater(part(c => c.2).square()).cast(F32)
  })
}

///|
extern "js" fn draw_emoji(
  canvas : @browser.Canvas,
  emoji : String,
  size : Int32,
) -> Unit =
  #|(canvas, emoji, size) => {
  #|  const c = canvas.getContext('2d');
  #|  c.clearRect(0, 0, canvas.width, canvas.height);
  #|  c.font = `${size}px sans-serif`;
  #|  c.textAlign = 'center';
  #|  c.textBaseline = 'middle';
  #|  c.fillText(emoji, canvas.width / 2, canvas.height / 2 + size * 0.06);
  #|}

///|
/// The picture to grow, of shape `[SIDE, SIDE, 4]`, with colors multiplied by opacity.
fn picture(emoji : String) -> @tf.Tensor raise {
  // Draw large and average, which looks better than a tiny font.
  let canvas = @browser.Canvas::new(SIDE * 8, SIDE * 8)
  draw_emoji(canvas, emoji, SIDE * 8 * 7 / 10)
  @tf.tidy(() => {
    let x = @browser.from_pixels(canvas.pixels(), channels=4).cast(F32).div(255)
    let alpha = x.narrow(2, start=3, end=4)
    let colors = x.narrow(2, start=0, end=3).mul(alpha)
    @tf.concat([colors, alpha], axis=2)
    .expand_dims()
    .avg_pool([8, 8])
    .squeeze(axis=[0])
  })
}

///|
/// The cells on a white background.
fn visible(cells : @tf.Tensor) -> @tf.Tensor raise {
  @tf.tidy(() => {
    let side = cells.shape[1]
    let x = cells
      .slice([0, 0, 0, 0], [1, side, side, 4])
      .reshape([side, side, 4])
    let alpha = x.narrow(2, start=3, end=4).clip_by_value(0, 1)
    x.narrow(2, start=0, end=3).sub(alpha).add(1).clip_by_value(0, 1)
  })
}

///|
struct Trainer {
  automaton : Automaton
  optimizer : @tf.Optimizer
  target : @tf.Tensor
  mut pool : @tf.Tensor
  /// The last loss of every state in the pool.
  losses : Array[Double]
  random : @random.Rand
  history : Array[Double]
}

///|
fn Trainer::new(emoji : String) -> Trainer raise {
  {
    automaton: Automaton::new(),
    optimizer: @tf.adam(learning_rate=0.002),
    target: picture(emoji),
    pool: seed(POOL, SIDE),
    losses: Array::make(POOL, 0),
    random: @random.Rand(),
    history: [],
  }
}

///|
fn Trainer::dispose(self : Trainer) -> Unit {
  let a = self.automaton
  @tf.dispose([a.perception, self.target, self.pool])
  @tf.dispose([a.hidden, a.hidden_bias, a.output])
  for v in [a.hidden, a.hidden_bias, a.output] {
    v.dispose()
  }
  self.optimizer.dispose()
}

///|
/// Trains with some states of the pool, and puts the results back. So the picture not
/// only grows, but also stays.
async fn Trainer::step(self : Trainer, steps : Int32) -> Unit {
  let slots : Array[Int32] = []
  while slots.length() < BATCH {
    let slot = self.random.int(limit=POOL)
    if !slots.contains(slot) {
      slots.push(slot)
    }
  }
  if self.history.length() == 2000 {
    self.optimizer.set_learning_rate(0.0005)
  }
  slots.sort_by((a, b) => self.losses[b].compare(self.losses[a]))
  let grown = self.history.length() > 300
  let start = @tf.tidy(() => {
    let cells = self.pool.gather(@tf.tensor(slots, dtype=I32))
    // The worst state makes place for a new one, and the best has to repair damage.
    let kept = cells.narrow(0, start=1, end=BATCH)
    let circles = Array::makei(BATCH - 1, i => {
      let radius = if grown && i == BATCH - 2 {
        0.1 + 0.15 * self.random.double()
      } else {
        0
      }
      (
        0.25 + 0.5 * self.random.double(),
        0.25 + 0.5 * self.random.double(),
        radius,
      )
    })
    @tf.concat([seed(1, SIDE), kept.mul(holes(circles, SIDE))])
  })
  let a = self.automaton
  let variables = [a.hidden, a.hidden_bias, a.output]
  let losses = @tf.tidy(() => {
    let mut end = start
    let mut losses = start
    let (_, gradients) = @tf.variable_grads(
      () => {
        let mut cells = start
        for _ in 0..<steps {
          cells = a.step(cells)
        }
        end = cells.clone().keep()
        losses = cells
          .narrow(3, start=0, end=4)
          .squared_difference(self.target)
          .mean(axis=[1, 2, 3])
        losses = losses.clone().keep()
        losses.mean()
      },
      variables~,
    )
    // Gradients through many steps vary a lot in size, only their direction is used.
    let normalized = gradients.map(g => (g.0, g.1.div(g.1.norm().add(1.0e-8))))
    self.optimizer.apply_gradients(normalized)
    let indices = @tf.tensor(slots, shape=[BATCH, 1], dtype=I32)
    let pool = self.pool.tensor_scatter_update(indices, end)
    self.pool.dispose()
    self.pool = pool.keep()
    end.dispose()
    losses
  })
  start.dispose()
  let data = losses.read_data()
  losses.dispose()
  let mut sum = 0.0
  for i, slot in slots {
    self.losses[slot] = data[i]
    sum += data[i]
  }
  self.history.push(sum / BATCH.to_double())
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  guard gpu is Some(gpu) else {
    @ui.show("status", "This demo needs a browser with WebGPU.")
    return
  }
  @tf.register_backend("webgpu", gpu, priority=3)
  let canvas = @browser.Canvas::by_id("cells")
  let mut trainer = Trainer::new(@ui.text("emoji"))
  if @ui.query("measure") != "" {
    let steps = @string.parse_int(@ui.query("measure"))
    @ui.measure(gpu, "training through \{steps} steps", 5, () => {
      trainer.step(steps)
    })
    println("Finished")
    return
  }
  // Cells only learn how to behave in a world of this size.
  let side = SIDE
  let mut cells = seed(1, side)
  let mut age = 0
  let frames = @ui.Rate::new()
  let mut training_time = 0.0
  while true {
    if @ui.clicked("restart") {
      trainer.dispose()
      trainer = Trainer::new(@ui.text("emoji"))
      age = 0
      cells.dispose()
      cells = seed(1, side)
    }
    // While learning, start again to show what the current network does. Afterwards, do so
    // before the small errors of all steps, which training never saw add up, are visible.
    let lifetime = if @ui.checked("train") { 150 } else { 1000 }
    if @ui.clicked("replant") || age > lifetime {
      age = 0
      cells.dispose()
      cells = seed(1, side)
    }
    if @ui.checked("train") {
      let start = @ui.now()
      // Long enough to grow, but with a different end every time.
      trainer.step(40 + trainer.random.int(limit=16))
      training_time = @ui.now() - start
      let n = trainer.history.length()
      if n % 5 == 0 {
        @ui.show("steps", "\{n}")
        @ui.show("step-time", "\{training_time.round()} ms")
        let logs = trainer.history.map(x => @math.log10(x))
        @ui.show("loss", "\{(logs[n - 1] * 100).round() / 100}")
        @ui.plot("losses", logs)
      }
    }
    age += 1
    let pointer = @ui.pointer("cells")
    let next = @tf.tidy(() => {
      let next = trainer.automaton.step(cells)
      if pointer.down {
        next.mul(holes([(pointer.x, pointer.y, 0.08)], side))
      } else {
        next
      }
    })
    cells.dispose()
    cells = next
    let image = visible(cells)
    @browser.draw(image, canvas)
    image.dispose()
    if frames.tick() {
      @ui.show("fps", "\{frames.per_second.round()}")
      @ui.show("tensors", "\{@tf.memory().num_tensors}")
    }
    @browser.next_frame()
  }
}
