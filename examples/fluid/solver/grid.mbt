// An incompressible fluid on a square grid (Stam, "Stable Fluids"), written with tensor
// operations only. So it runs on every backend, and has gradients.

///|
pub struct Grid {
  side : Int32
  /// The column and row of every cell, of shape `[side, side, 2]`
  places : @tf.Tensor
  /// 0 for the cells at the border, and 1 for all others, of shape `[side, side, 1]`
  inside : @tf.Tensor
}

///|
pub fn Grid::new(side : Int32) -> Grid raise {
  let places = @tf.tidy(() => {
    let at = @tf.range(0, side.to_double())
    let (x, y) = @tf.meshgrid(at, at)
    @tf.stack([x, y], axis=2)
  })
  let inside = @tf.tidy(() => {
    @tf.ones([side - 2, side - 2, 1]).pad([(1, 1), (1, 1), (0, 0)])
  })
  { side, places: places.keep(), inside: inside.keep(), }
}

///|
pub fn Grid::dispose(self : Grid) -> Unit {
  @tf.dispose([self.places, self.inside])
}

///|
/// The values to the left, right, above and below every cell. Outside, all is zero.
pub fn Grid::neighbors(
  self : Grid,
  x : @tf.Tensor,
) -> (@tf.Tensor, @tf.Tensor, @tf.Tensor, @tf.Tensor) raise {
  let n = self.side
  let size = [n, n, x.shape[2]]
  let padded = x.pad([(1, 1), (1, 1), (0, 0)])
  (
    padded.slice([1, 0, 0], size),
    padded.slice([1, 2, 0], size),
    padded.slice([0, 1, 0], size),
    padded.slice([2, 1, 0], size),
  )
}

///|
/// Moves `x`, of shape `[side, side, channels]`, along with the fluid: every cell gets
/// what was at the place where its content comes from.
pub fn Grid::advect(
  self : Grid,
  x : @tf.Tensor,
  velocity : @tf.Tensor,
) -> @tf.Tensor raise {
  let n = self.side
  let from = self.places.sub(velocity).clip_by_value(0, n.to_double() - 1.001)
  let corner = from.floor()
  let part = from.sub(corner)
  let index = corner
    .mul(@tf.tensor([1.0, n.to_double()]))
    .sum(axis=[2])
    .cast(I32)
    .flatten()
  let cells = x.reshape([n * n, x.shape[2]])
  let at = (offset : Int32) => cells.gather(index.add(offset)).reshape(x.shape)
  let right = part.narrow(2, start=0, end=1)
  let down = part.narrow(2, start=1, end=2)
  let mix = (a : @tf.Tensor, b : @tf.Tensor, t : @tf.Tensor) => {
    a.add(b.sub(a).mul(t))
  }
  mix(mix(at(0), at(1), right), mix(at(n), at(n + 1), right), down)
}

///|
/// Removes the part of the velocity that would compress the fluid, and stops it at the
/// walls. Without walls, cells at the border move their own content inwards again and
/// again, and get faster in every step until there are no numbers for it. Returns the new
/// velocity and the pressure, which is a good start for the next step.
pub fn Grid::project(
  self : Grid,
  velocity : @tf.Tensor,
  pressure : @tf.Tensor,
  iterations : Int32,
) -> (@tf.Tensor, @tf.Tensor) raise {
  let (left, right, up, down) = self.neighbors(velocity)
  let inflow = right
    .sub(left)
    .narrow(2, start=0, end=1)
    .add(down.sub(up).narrow(2, start=1, end=2))
    .mul(0.5)
  let mut pressure = pressure
  for _ in 0..<iterations {
    let (left, right, up, down) = self.neighbors(pressure)
    pressure = left.add(right).add(up).add(down).sub(inflow).mul(0.25)
  }
  let (left, right, up, down) = self.neighbors(pressure)
  let slope = @tf.concat([right.sub(left), down.sub(up)], axis=2).mul(0.5)
  (velocity.sub(slope).mul(self.inside), pressure)
}

///|
/// Strengthens small whirls, which the coarse grid would smooth out.
pub fn Grid::swirl(
  self : Grid,
  velocity : @tf.Tensor,
  strength : Double,
) -> @tf.Tensor raise {
  let (left, right, up, down) = self.neighbors(velocity)
  let curl = right
    .sub(left)
    .narrow(2, start=1, end=2)
    .sub(down.sub(up).narrow(2, start=0, end=1))
    .mul(0.5)
  let (left, right, up, down) = self.neighbors(curl.abs())
  let (dx, dy) = (right.sub(left), down.sub(up))
  let length = dx.square().add(dy.square()).add(1.0e-5).sqrt()
  let force = curl.div(length).mul(strength)
  velocity.add(@tf.concat([dy.mul(force), dx.mul(force).neg()], axis=2))
}

///|
/// A soft spot of the given color (or force). Position and radius are relative to the
/// size of the grid.
pub fn Grid::spot(
  self : Grid,
  x : Double,
  y : Double,
  radius : Double,
  value : Array[Double],
) -> @tf.Tensor raise {
  let n = self.side.to_double()
  let distance = self.places
    .sub(@tf.tensor([x * n, y * n]))
    .div(radius * n)
    .square()
    .sum(axis=[2], keep_dims=true)
  distance.neg().exp().mul(@tf.tensor(value))
}
