// Two uses of the same fluid: stirring it with the mouse, and finding out how to stir it
// so that it ends up as a given picture. The latter follows the gradient of the result
// with respect to the first velocity, through all steps of the simulation.

///|
struct Fluid {
  grid : Grid
  mut velocity : @tf.Tensor
  mut pressure : @tf.Tensor
  mut dye : @tf.Tensor
}

///|
fn Fluid::new(side : Int32) -> Fluid raise {
  {
    grid: Grid::new(side),
    velocity: @tf.zeros([side, side, 2]),
    pressure: @tf.zeros([side, side, 1]),
    dye: @tf.zeros([side, side, 3]),
  }
}

///|
fn Fluid::dispose(self : Fluid) -> Unit {
  @tf.dispose([self.grid.places, self.velocity, self.pressure, self.dye])
}

///|
/// Something that pushes the fluid and colors it.
struct Push {
  x : Double
  y : Double
  dx : Double
  dy : Double
  color : Array[Double]
}

///|
fn Fluid::step(
  self : Fluid,
  pushes : Array[Push],
  swirl : Double,
  iterations : Int32,
) -> Unit raise {
  let { grid, .. } = self
  let n = grid.side.to_double()
  let (velocity, pressure, dye) = @tf.tidy(() => {
    let mut velocity = grid.swirl(self.velocity, swirl)
    let mut dye = self.dye
    for push in pushes {
      let force = [push.dx * n, push.dy * n]
      velocity = velocity.add(grid.spot(push.x, push.y, 0.04, force))
      dye = dye.add(grid.spot(push.x, push.y, 0.04, push.color))
    }
    let (velocity, pressure) = grid.project(velocity, self.pressure, iterations)
    (
      grid.advect(velocity, velocity).mul(0.999),
      pressure,
      grid.advect(dye, velocity).mul(0.995),
    )
  })
  @tf.dispose([self.velocity, self.pressure, self.dye])
  self.velocity = velocity
  self.pressure = pressure
  self.dye = dye
}

///|
fn Fluid::picture(self : Fluid) -> @tf.Tensor raise {
  @tf.tidy(() => self.dye.neg().exp().neg().add(1).clip_by_value(0, 1))
}

///|
/// A color of the rainbow.
fn hue(t : Double) -> Array[Double] {
  Array::makei(3, i => {
    let angle = 2.0 * @math.PI * (t + i.to_double() / 3)
    0.25 + 0.25 * @math.cos(angle)
  })
}

///|
/// Moves through the fluid as long as nobody uses the mouse.
fn wanderers(time : Double) -> Array[Push] {
  Array::makei(2, i => {
    let t = time * 0.9 + i.to_double() * 2.4
    let place = (t : Double) => {
      (0.5 + 0.3 * @math.sin(t * 1.3), 0.5 + 0.3 * @math.sin(t * 1.9 + 1))
    }
    let (x, y) = place(t)
    let (x1, y1) = place(t + 0.016)
    {
      x,
      y,
      dx: x1 - x,
      dy: y1 - y,
      color: hue(time * 0.07 + i.to_double() / 2),
    }
  })
}

///|
extern "js" fn draw_shape(
  canvas : @browser.Canvas,
  shape : String,
  size : Int32,
) -> Unit =
  #|(canvas, shape, size) => {
  #|  const c = canvas.getContext('2d');
  #|  c.fillStyle = '#000';
  #|  c.fillRect(0, 0, size, size);
  #|  c.fillStyle = '#fff';
  #|  c.font = `bold ${size * 0.62 / Math.max(1, [...shape].length * 0.62)}px system-ui, sans-serif`;
  #|  c.textAlign = 'center';
  #|  c.textBaseline = 'middle';
  #|  c.fillText(shape, size / 2, size / 2);
  #|}

///|
/// Looks for the velocity that turns a cloud of smoke into a shape.
struct Search {
  grid : Grid
  smoke : @tf.Tensor
  target : @tf.Tensor
  velocity : @tf.Variable
  optimizer : @tf.Optimizer
  losses : Array[Double]
}

///|
fn Search::new(shape : String, side : Int32) -> Search raise {
  let grid = Grid::new(side)
  let canvas = @browser.Canvas::new(side, side)
  draw_shape(canvas, shape, side)
  let target = @tf.tidy(() => {
    @browser.from_pixels(canvas.pixels(), channels=1).cast(F32).div(255)
  })
  // As much smoke as the shape needs, which can not be compressed.
  let smoke = @tf.tidy(() => {
    let amount = target.sum().item()
    let radius = (amount / @math.PI).sqrt()
    let middle = side.to_double() / 2
    grid.places
    .sub(middle)
    .square()
    .sum(axis=[2], keep_dims=true)
    .sqrt()
    .sub(radius)
    .mul(-1)
    .sigmoid()
  })
  let zeros = @tf.zeros([side, side, 2])
  let velocity = @tf.variable(zeros)
  zeros.dispose()
  {
    grid,
    smoke,
    target,
    velocity,
    optimizer: @tf.adam(learning_rate=0.05),
    losses: [],
  }
}

///|
fn Search::dispose(self : Search) -> Unit {
  @tf.dispose([self.grid.places, self.smoke, self.target])
  self.velocity.dispose()
  self.optimizer.dispose()
}

///|
/// The smoke after some steps, starting with the velocity found so far. `see` gets the
/// smoke after each of them.
fn Search::run(
  self : Search,
  steps : Int32,
  iterations : Int32,
  see? : (@tf.Tensor) -> Unit raise,
) -> @tf.Tensor raise {
  let { grid, smoke, .. } = self
  let pressure = @tf.zeros([grid.side, grid.side, 1])
  let mut state = grid.project(self.velocity.value(), pressure, iterations * 2)
  let mut smoke = smoke
  for _ in 0..<steps {
    let (velocity, pressure) = state
    smoke = grid.advect(smoke, velocity)
    if see is Some(see) {
      see(smoke)
    }
    state = grid.project(grid.advect(velocity, velocity), pressure, iterations)
  }
  smoke
}

///|
/// Improves the velocity.
async fn Search::improve(
  self : Search,
  steps : Int32,
  iterations : Int32,
) -> Unit {
  let loss = self.optimizer.minimize(
    () => self.run(steps, iterations).squared_difference(self.target).mean(),
    variables=[self.velocity],
  )
  self.losses.push(loss.read_data()[0])
  loss.dispose()
}

///|
/// Steps of the search
const STEPS : Int32 = 32

///|
const SEARCH_SIDE : Int32 = 96

///|
/// Stirs the fluid until the user wants something else.
async fn play(canvas : @browser.Canvas) -> Unit {
  let mut side = @ui.number("side").to_int()
  let mut fluid = Fluid::new(side)
  let frames = @ui.Rate::new()
  let mut idle = -1.0e9
  let mut color = 0.0
  while @ui.text("mode") == "play" {
    let wanted = @ui.number("side").to_int()
    if @ui.clicked("clear") || wanted != side {
      fluid.dispose()
      side = wanted
      fluid = Fluid::new(side)
    }
    let p = @ui.pointer("fluid")
    let time = @ui.now() / 1000
    if p.down {
      idle = time
      color += 0.003
    }
    let pushes : Array[Push] = if p.down {
      [{ x: p.x, y: p.y, dx: p.dx, dy: p.dy, color: hue(color), }]
    } else if time - idle > 4 {
      wanderers(time)
    } else {
      []
    }
    fluid.step(pushes, @ui.number("swirl"), @ui.number("iterations").to_int())
    let picture = fluid.picture()
    @browser.draw(picture, canvas)
    picture.dispose()
    if frames.tick() {
      @ui.show("rate", "\{frames.per_second.round()} frames per second")
      @ui.show("tensors", "\{@tf.memory().num_tensors}")
    }
    @browser.next_frame()
  }
  fluid.dispose()
}

///|
/// Shows the simulation again and again while its start is improved.
async fn learn(canvas : @browser.Canvas) -> Unit {
  let mut shape = @ui.text("shape")
  let mut search = Search::new(shape, SEARCH_SIDE)
  let mut frames : Array[@tf.Tensor] = []
  let mut frame = 0
  while @ui.text("mode") == "learn" {
    if @ui.clicked("clear") || @ui.text("shape") != shape {
      shape = @ui.text("shape")
      search.dispose()
      search = Search::new(shape, SEARCH_SIDE)
    }
    let start = @ui.now()
    search.improve(STEPS, 12)
    let passed = @ui.now() - start
    let n = search.losses.length()
    @ui.show("rate", "\{passed.round()} ms per improvement")
    @ui.show("improvements", "\{n}")
    @ui.show("tensors", "\{@tf.memory().num_tensors}")
    @ui.show("loss", "\{(search.losses[n - 1] * 10000).round() / 10000}")
    @ui.plot("losses", search.losses)
    if frame >= frames.length() + 12 {
      @tf.dispose(frames)
      frames = []
      let kept = frames
      @tf.tidy(() => {
        search.run(STEPS, 12, see=x => kept.push(x.clip_by_value(0, 1).keep()))
        |> ignore
      })
      frame = 0
    }
    if frames.length() > 0 {
      let last = frames.length() - 1
      @browser.draw(frames[Int32::min(frame, last)], canvas)
    }
    frame += 1
    @browser.next_frame()
  }
  @tf.dispose(frames)
  search.dispose()
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  guard gpu is Some(gpu) else {
    @ui.show("rate", "This demo needs a browser with WebGPU.")
    return
  }
  @tf.register_backend("webgpu", gpu, priority=3)
  if @ui.query("measure") != "" {
    let side = @string.parse_int(@ui.query("measure"))
    let fluid = Fluid::new(side)
    @ui.measure(gpu, "simulation step", 20, () => {
      fluid.step(wanderers(1), 0.2, 30)
      let one = @tf.tidy(() => fluid.dye.sum())
      one.read_data() |> ignore
      one.dispose()
    })
    // Animations do not wait for every step.
    @ui.measure(gpu, "20 simulation steps", 10, () => {
      for _ in 0..<20 {
        fluid.step(wanderers(1), 0.2, 30)
      }
      let one = @tf.tidy(() => fluid.dye.sum())
      one.read_data() |> ignore
      one.dispose()
    })
    let search = Search::new("tf", SEARCH_SIDE)
    let steps = @string.parse_int(@ui.query("steps"))
    if steps > 0 {
      @ui.measure(gpu, "search with \{steps} steps", 9, () => {
        search.improve(steps, 12)
      })
    }
    println("Finished")
    return
  }
  let canvas = @browser.Canvas::by_id("fluid")
  while true {
    if @ui.text("mode") == "play" {
      play(canvas)
    } else {
      learn(canvas)
    }
  }
}
