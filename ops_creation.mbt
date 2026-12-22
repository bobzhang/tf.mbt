// Creating tensors from shapes, ranges and random numbers.

///|
fn check_shape(shape : Array[Int32]) -> Unit raise TfError {
  for d in shape {
    guard d >= 0 else {
      raise InvalidArgument(
        "Tensor must have a shape comprised of positive integers but got shape \{show_shape(shape)}.",
      )
    }
  }
}

///|
/// A tensor with every element set to `value`.
pub fn fill(
  shape : Array[Int32],
  value : Double,
  dtype~ : DType = F32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    if dtype is (Complex64 | Str) {
      return make(Array::make(size_of(shape), value), shape, dtype)
    }
    let data = find_backend(engine.backend).fill(dtype, size_of(shape), value)
    wrap({ dtype, shape, data, })
  })
}

///|
pub fn zeros(
  shape : Array[Int32],
  dtype~ : DType = F32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    if dtype is (Complex64 | Str) {
      return from_buffer(shape, Buffer::zeros(dtype, size_of(shape)))
    }
    fill(shape, 0, dtype~)
  })
}

///|
pub fn ones(shape : Array[Int32], dtype~ : DType = F32) -> Tensor raise TfError {
  tidy(() => fill(shape, 1, dtype~))
}

///|
pub fn Tensor::zeros_like(self : Tensor) -> Tensor raise TfError {
  tidy(() => zeros(self.shape, dtype=self.dtype))
}

///|
pub fn Tensor::ones_like(self : Tensor) -> Tensor raise TfError {
  tidy(() => ones(self.shape, dtype=self.dtype))
}

///|
/// A matrix with ones on the diagonal, repeated for every index of `batch_shape`.
pub fn eye(
  rows : Int32,
  cols~ : Int32 = rows,
  batch_shape~ : Array[Int32] = [],
  dtype~ : DType = F32,
) -> Tensor raise TfError {
  tidy(() => {
    let values = Array::make(rows * cols, 0.0)
    for i in 0..<Int32::min(rows, cols) {
      values[i * cols + i] = 1
    }
    let m = make(values, [rows, cols], dtype)
    if batch_shape.is_empty() {
      m
    } else {
      m.broadcast_to(batch_shape + [rows, cols])
    }
  })
}

///|
/// `num` evenly spaced numbers from `start` to `stop`, both included.
pub fn linspace(
  start : Double,
  stop : Double,
  num : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    guard num > 0 else {
      raise TfError::InvalidArgument("The number of values should be positive.")
    }
    let step = (stop - start) / (num - 1).to_double()
    let mut at = start
    let values = Array::make(num, start)
    for i in 1..<num {
      at = Float::from_double(at + step).to_double()
      values[i] = at
    }
    make(values, [num], F32)
  })
}

///|
/// The numbers from `start` (included) to `stop` (excluded).
pub fn range(
  start : Double,
  stop : Double,
  step~ : Double = if stop < start { -1 } else { 1 },
  dtype~ : DType = F32,
) -> Tensor raise TfError {
  tidy(() => {
    guard step != 0 else {
      raise TfError::InvalidArgument("Cannot have a step of zero")
    }
    let n = Int32::max(0, ((stop - start) / step).ceil().to_int())
    make(Array::makei(n, i => start + i.to_double() * step), [n], dtype)
  })
}

///|
/// A tensor of rank `2 * rank` with `self` on its diagonal.
pub fn Tensor::diag(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    let n = self.size()
    let flat = self.reshape([n, 1])
    let ids = range(0, n.to_double(), dtype=I32).reshape([n, 1])
    let ids = concat([ids, ids], axis=1)
    scatter_nd(ids, flat.reshape([n]), [n, n]).reshape(self.shape + self.shape)
  })
}

///|
/// Coordinate matrices for the grid spanned by two vectors. With `ij` indexing the
/// first vector runs along the rows, otherwise along the columns.
pub fn meshgrid(
  x : Tensor,
  y : Tensor,
  ij~ : Bool = false,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let (n, m) = (x.size(), y.size())
    if ij {
      let shape = [n, m]
      (
        x.reshape([n, 1]).broadcast_to(shape),
        y.reshape([1, m]).broadcast_to(shape),
      )
    } else {
      let shape = [m, n]
      (
        x.reshape([1, n]).broadcast_to(shape),
        y.reshape([m, 1]).broadcast_to(shape),
      )
    }
  })
}

///|
/// Replaces every index by a vector of length `depth` that is `on` at that index and
/// `off` elsewhere.
pub fn Tensor::one_hot(
  self : Tensor,
  depth : Int32,
  on~ : Double = 1,
  off~ : Double = 0,
  dtype~ : DType = I32,
) -> Tensor raise TfError {
  tidy(() => {
    guard depth >= 1 else {
      raise TfError::InvalidArgument(
        "Error in one_hot: depth must be >=1, but it is \{depth}",
      )
    }
    run1(OneHot(depth~, on~, off~, dtype~), [self.cast(I32)])
  })
}

///|
/// Seeds for operations without one. It differs between runs.
let default_seed : @random.Rand = @random.Rand()

///|
/// tfjs seeds are JS numbers or strings, and what matters is how they print.
fn seed_string(seed : Int32?) -> String {
  match seed {
    // tfjs treats a seed of 0 as missing for normal distributions.
    Some(s) => s.to_string()
    None => default_seed.double().to_string()
  }
}

///|
/// Random floats from the backend, if nobody asks for particular ones.
fn backend_random(
  distribution : @kernel.Distribution,
  shape : Array[Int32],
  dtype : DType,
  seed : Int32?,
) -> Tensor? raise TfError {
  guard seed is None && dtype == F32 && size_of(shape) > 0 else { return None }
  find_backend(engine.backend)
  .random(distribution, size_of(shape), seed=default_seed.int())
  .map(data => wrap({ dtype, shape, data, }))
}

///|
/// Uniformly distributed numbers from `min` (included) to `max` (excluded). The same
/// `seed` produces the same numbers as in tfjs.
pub fn random_uniform(
  shape : Array[Int32],
  min~ : Double = 0,
  max~ : Double = 1,
  dtype~ : DType = F32,
  seed? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    if backend_random(Uniform(min, max), shape, dtype, seed) is Some(x) {
      return x
    }
    let random = @kernel.Alea::new(seed_string(seed))
    make(
      Array::makei(size_of(shape), _ => {
        let v = min + (max - min) * random.next()
        // Like tfjs, cut off the fraction, so that `max` is not included.
        if dtype == I32 {
          v.trunc()
        } else {
          v
        }
      }),
      shape,
      dtype,
    )
  })
}

///|
/// Marsaglia's polar method, as in tfjs.
priv struct Gauss {
  mean : Double
  std_dev : Double
  truncated : Bool
  random : @kernel.Alea
  mut spare : Double?
}

///|
fn Gauss::new(
  mean : Double,
  std_dev : Double,
  seed : String,
  truncated~ : Bool = false,
) -> Gauss {
  { mean, std_dev, truncated, random: @kernel.Alea::new(seed), spare: None, }
}

///|
fn Gauss::accepts(self : Gauss, v : Double) -> Bool {
  !self.truncated || (v - self.mean).abs() <= 2.0 * self.std_dev
}

///|
fn Gauss::next(self : Gauss) -> Double {
  if self.spare is Some(v) {
    self.spare = None
    return v
  }
  while true {
    let mut a = 0.0
    let mut b = 0.0
    let mut s = 0.0
    while s >= 1 || s == 0 {
      a = 2.0 * self.random.next() - 1.0
      b = 2.0 * self.random.next() - 1.0
      s = a * a + b * b
    }
    let scale = (-2.0 * @math.ln(s) / s).sqrt()
    let x = self.mean + self.std_dev * a * scale
    let y = self.mean + self.std_dev * b * scale
    if self.accepts(x) {
      if self.accepts(y) {
        self.spare = Some(y)
      }
      return x
    }
  } nobreak {
    0
  }
}

///|
/// Normally distributed numbers.
pub fn random_normal(
  shape : Array[Int32],
  mean~ : Double = 0,
  std_dev~ : Double = 1,
  dtype~ : DType = F32,
  seed? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    if backend_random(Normal(mean, std_dev), shape, dtype, seed) is Some(x) {
      return x
    }
    let gauss = Gauss::new(mean, std_dev, seed_string(seed))
    sample(shape, dtype, () => gauss.next())
  })
}

///|
/// Normally distributed numbers; those further than two standard deviations from the
/// mean are drawn again.
pub fn truncated_normal(
  shape : Array[Int32],
  mean~ : Double = 0,
  std_dev~ : Double = 1,
  dtype~ : DType = F32,
  seed? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    let gauss = Gauss::new(mean, std_dev, seed_string(seed), truncated=true)
    sample(shape, dtype, () => gauss.next())
  })
}

///|
fn sample(
  shape : Array[Int32],
  dtype : DType,
  next : () -> Double,
) -> Tensor raise TfError {
  make(
    Array::makei(size_of(shape), _ => {
      let v = next()
      if dtype == I32 {
        (v + 0.5).floor()
      } else {
        v
      }
    }),
    shape,
    dtype,
  )
}

///|
/// Gamma distributed numbers, using the method of Marsaglia and Tsang.
pub fn random_gamma(
  shape : Array[Int32],
  alpha : Double,
  beta~ : Double = 1,
  dtype~ : DType = F32,
  seed? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    check_shape(shape)
    let uniform = @kernel.Alea::new(seed_string(seed))
    let normal = Gauss::new(0, 1, uniform.next().to_string())
    let d = if alpha < 1 { alpha + 2.0 / 3.0 } else { alpha - 1.0 / 3.0 }
    let c = 1.0 / (9.0 * d).sqrt()
    sample(shape, dtype, () => {
      let mut r = 0.0
      while true {
        let mut x = 0.0
        let mut v = 0.0
        while v <= 0 {
          x = normal.next()
          v = 1.0 + c * x
        }
        v = v * v * v
        let u = uniform.next()
        if u < 1.0 - 0.331 * x * x * x * x ||
          @math.ln(u) < 0.5 * x * x + d * (1.0 - v + @math.ln(v)) {
          r = beta * d * v
          break
        }
      }
      if alpha < 1 {
        r *= @math.pow(uniform.next(), 1.0 / alpha)
      }
      r
    })
  })
}

///|
/// Draws `num_samples` class indices per row of unnormalized log-probabilities (or of
/// probabilities, if `normalized`).
pub fn Tensor::multinomial(
  self : Tensor,
  num_samples : Int32,
  seed? : Int32,
  normalized~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 1 || self.rank() == 2 else {
      raise TfError::ShapeMismatch(
        "Rank of probabilities must be 1 or 2, but is \{self.rank()}",
      )
    }
    let rows = if self.rank() == 1 { self.expand_dims() } else { self }
    let p = if normalized { rows } else { rows.softmax() }
    let r = run1(Multinomial(num_samples~, seed=seed_string(seed)), [p])
    if self.rank() == 1 {
      r.reshape([num_samples])
    } else {
      r
    }
  })
}

///|
/// A complex tensor from its real and imaginary parts.
pub fn complex(real : Tensor, imag : Tensor) -> Tensor raise TfError {
  tidy(() => {
    guard real.shape == imag.shape else {
      raise TfError::ShapeMismatch(
        "real and imag shapes, \{show_shape(real.shape)} and \{show_shape(imag.shape)}, must match in call to complex().",
      )
    }
    run1(Complex, [real.cast(F32), imag.cast(F32)])
  })
}

///|
pub fn Tensor::real(self : Tensor) -> Tensor raise TfError {
  run1(Real, [self])
}

///|
pub fn Tensor::imag(self : Tensor) -> Tensor raise TfError {
  run1(Imag, [self])
}
