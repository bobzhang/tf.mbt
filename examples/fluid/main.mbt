// The page of the fluid, which is in the package `solver`.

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
/// Steps of the search
const STEPS : Int32 = 32

///|
const SEARCH_SIDE : Int32 = 96

///|
fn search_for(shape : String, side : Int32) -> @solver.Search raise {
  let canvas = @browser.Canvas::new(side, side)
  draw_shape(canvas, shape, side)
  let target = @tf.tidy(() => {
    @browser.from_pixels(canvas.pixels(), channels=1).cast(F32).div(255)
  })
  @solver.Search::new(target)
}

///|
/// Stirs the fluid until the user wants something else.
async fn play(canvas : @browser.Canvas) -> Unit {
  let mut side = @ui.number("side").to_int()
  let mut fluid = @solver.Fluid::new(side)
  let frames = @ui.Rate::new()
  let mut idle = -1.0e9
  let mut color = 0.0
  while @ui.text("mode") == "play" {
    let wanted = @ui.number("side").to_int()
    if @ui.clicked("clear") || wanted != side {
      fluid.dispose()
      side = wanted
      fluid = @solver.Fluid::new(side)
    }
    let p = @ui.pointer("fluid")
    let time = @ui.now() / 1000
    if p.down {
      idle = time
      color += 0.003
    }
    let pushes : Array[@solver.Push] = if p.down {
      [{ x: p.x, y: p.y, dx: p.dx, dy: p.dy, color: @solver.hue(color), }]
    } else if time - idle > 4 {
      @solver.wanderers(time)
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
  let mut search = search_for(shape, SEARCH_SIDE)
  let mut frames : Array[@tf.Tensor] = []
  let mut frame = 0
  while @ui.text("mode") == "learn" {
    if @ui.clicked("clear") || @ui.text("shape") != shape {
      shape = @ui.text("shape")
      search.dispose()
      search = search_for(shape, SEARCH_SIDE)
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
  // The page says so itself, see webgpu.js.
  guard gpu is Some(gpu) else { return }
  @tf.register_backend("webgpu", gpu, priority=3)
  if @ui.query("measure") != "" {
    let side = @string.parse_int(@ui.query("measure"))
    let fluid = @solver.Fluid::new(side)
    @ui.measure(gpu, "simulation step", 20, () => {
      fluid.step(@solver.wanderers(1), 0.2, 30)
      let one = @tf.tidy(() => fluid.dye.sum())
      one.read_data() |> ignore
      one.dispose()
    })
    // Animations do not wait for every step.
    @ui.measure(gpu, "20 simulation steps", 10, () => {
      for _ in 0..<20 {
        fluid.step(@solver.wanderers(1), 0.2, 30)
      }
      let one = @tf.tidy(() => fluid.dye.sum())
      one.read_data() |> ignore
      one.dispose()
    })
    let search = search_for("tf", SEARCH_SIDE)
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
