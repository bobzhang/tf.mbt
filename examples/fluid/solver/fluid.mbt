// Two uses of the same fluid: stirring it with the mouse, and finding out how to stir it
// so that it ends up as a given picture. The latter follows the gradient of the result
// with respect to the first velocity, through all steps of the simulation.

///|
pub struct Fluid {
  grid : Grid
  mut velocity : @tf.Tensor
  mut pressure : @tf.Tensor
  mut dye : @tf.Tensor
}

///|
pub fn Fluid::new(side : Int32) -> Fluid raise {
  {
    grid: Grid::new(side),
    velocity: @tf.zeros([side, side, 2]),
    pressure: @tf.zeros([side, side, 1]),
    dye: @tf.zeros([side, side, 3]),
  }
}

///|
pub fn Fluid::dispose(self : Fluid) -> Unit {
  self.grid.dispose()
  @tf.dispose([self.velocity, self.pressure, self.dye])
}

///|
/// Something that pushes the fluid and colors it.
pub(all) struct Push {
  x : Double
  y : Double
  dx : Double
  dy : Double
  color : Array[Double]
}

///|
pub fn Fluid::step(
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
pub fn Fluid::picture(self : Fluid) -> @tf.Tensor raise {
  @tf.tidy(() => self.dye.neg().exp().neg().add(1).clip_by_value(0, 1))
}

///|
/// A color of the rainbow.
pub fn hue(t : Double) -> Array[Double] {
  Array::makei(3, i => {
    let angle = 2.0 * @math.PI * (t + i.to_double() / 3)
    0.25 + 0.25 * @math.cos(angle)
  })
}

///|
/// Moves through the fluid as long as nobody uses the mouse.
pub fn wanderers(time : Double) -> Array[Push] {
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
/// Looks for the velocity that turns a cloud of smoke into a shape: `target`, of shape
/// `[side, side, 1]`, which it disposes of in the end.
pub struct Search {
  grid : Grid
  smoke : @tf.Tensor
  target : @tf.Tensor
  velocity : @tf.Variable
  optimizer : @tf.Optimizer
  losses : Array[Double]
}

///|
pub fn Search::new(target : @tf.Tensor) -> Search raise {
  let side = target.shape[0]
  let grid = Grid::new(side)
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
pub fn Search::dispose(self : Search) -> Unit {
  self.grid.dispose()
  @tf.dispose([self.smoke, self.target])
  self.velocity.dispose()
  self.optimizer.dispose()
}

///|
/// The smoke after some steps, starting with the velocity found so far. `see` gets the
/// smoke after each of them.
pub fn Search::run(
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
pub async fn Search::improve(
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
