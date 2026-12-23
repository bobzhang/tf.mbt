// The GPU backend delays operations and computes many of them together. These tests run
// random programs with all kinds of dependencies, views and lifetimes, and compare with the
// CPU. All numbers are small integers, so that the results have to be the same.
//
// Under `moon test`, both sides are the CPU; tools/webgpu runs them on the GPU.

///|
/// Steps through a random program.
priv struct Program {
  random : @kernel.Alea
  pool : Array[@tf.Tensor]
  results : Array[(Array[Int32], Array[Double])]
}

///|
fn Program::below(self : Program, n : Int32) -> Int32 {
  (self.random.next() * n.to_double()).to_int()
}

///|
fn Program::pick(self : Program) -> @tf.Tensor {
  self.pool[self.below(self.pool.length())]
}

///|
/// A new tensor of up to 4 dimensions.
fn Program::input(self : Program) -> @tf.Tensor raise {
  let shape = Array::makei(self.below(4) + 1, _ => self.below(5) + 1)
  let size = shape.fold(init=1, (a, n) => a * n)
  let values = Array::makei(size, _ => (self.below(19) - 9).to_double())
  @tf.tensor(values, shape~, dtype=if self.below(4) == 0 { I32 } else { F32 })
}

///|
/// Something with the same shape as `x`, or one that can be repeated to get it.
fn Program::partner(self : Program, x : @tf.Tensor) -> @tf.Tensor raise {
  for _ in 0..<4 {
    let y = self.pick()
    if y.shape == x.shape {
      return y.cast(x.dtype)
    }
  }
  let shape = x.shape.map(n => if self.below(3) == 0 { 1 } else { n })
  let size = shape.fold(init=1, (a, n) => a * n)
  let values = Array::makei(size, _ => (self.below(9) - 4).to_double())
  @tf.tensor(values, shape~, dtype=x.dtype)
}

///|
fn Program::step(self : Program) -> @tf.Tensor raise {
  let x = self.pick()
  let rank = x.shape.length()
  let axis = self.below(rank)
  match self.below(20) {
    0 => x.add(self.partner(x))
    1 => x.sub(self.partner(x))
    2 => x.mul(self.partner(x))
    3 => x.minimum(self.partner(x))
    4 => x.maximum(self.partner(x))
    5 => x.neg()
    6 => x.abs()
    7 => x.greater(self.partner(x)).cast(x.dtype)
    8 => {
      let y = self.partner(x)
      x.greater_equal(y).where_(x, y.broadcast_to(x.shape))
    }
    9 => {
      let perm = Array::makei(rank, d => (d + axis) % rank)
      x.transpose(perm~)
    }
    10 => x.reverse(axis=[axis])
    11 => {
      let begin = x.shape.map(n => self.below(n))
      let size = x.shape.mapi((d, n) => self.below(n - begin[d]) + 1)
      x.slice(begin, size)
    }
    12 => {
      let paddings = x.shape.map(_ => (self.below(3), self.below(3)))
      x.pad(paddings, value=(self.below(5) - 2).to_double())
    }
    13 => x.tile(Array::makei(rank, d => if d == axis { 2 } else { 1 }))
    14 => x.reshape([-1])
    15 => x.sum(axis=[axis], keep_dims=true)
    16 => x.max(axis=[axis], keep_dims=true)
    17 => @tf.concat([x, x.neg()], axis~)
    18 => {
      let n = x.shape[rank - 1]
      let m = x.cast(F32).reshape([-1, n])
      m.mat_mul(m, transpose_a=true)
    }
    _ => @tf.fill(x.shape, (self.below(7) - 3).to_double(), dtype=x.dtype)
  }
}

///|
/// Runs the program with the given seed on the current backend.
fn run_program(
  seed : Int32,
  steps : Int32,
) -> Array[(Array[Int32], Array[Double])] raise {
  let p = {
    random: @kernel.Alea::new("fusion \{seed}"),
    pool: [],
    results: [],
  }
  for _ in 0..<3 {
    p.pool.push(p.input())
  }
  let read = (x : @tf.Tensor) => p.results.push((x.shape, x.data()))
  for _ in 0..<steps {
    let y = @tf.tidy(() => {
      let y = p.step().clip_by_value(-50, 50)
      // Keep the sizes small.
      if y.size() > 400 {
        y.reshape([-1]).slice([0], [400])
      } else {
        y
      }
    })
    p.pool.push(y)
    // Results may be needed at any time, and go in any order.
    if p.below(8) == 0 {
      read(p.pick())
    }
    if p.pool.length() > 8 {
      p.pool.remove(p.below(p.pool.length())).dispose()
    }
  }
  while p.pool.length() > 0 {
    let x = p.pool.remove(p.below(p.pool.length()))
    read(x)
    x.dispose()
  }
  p.results
}

///|
/// Compares the results of the current backend and the CPU.
fn compare_program(seed : Int32, steps : Int32) -> Unit raise {
  let before = @tf.memory()
  let actual = run_program(seed, steps)
  let backend = @tf.get_backend()
  @tf.set_backend("cpu")
  let expected = {
    defer (@tf.set_backend(backend) catch { _ => () })
    run_program(seed, steps)
  }
  assert_eq(actual.length(), expected.length())
  for i, x in actual {
    assert_eq((seed, i, x), (seed, i, expected[i]))
  }
  assert_eq(@tf.memory().num_tensors, before.num_tensors)
  assert_eq(@tf.memory().num_data_buffers, before.num_data_buffers)
}

///|
test "random programs, short" {
  for seed in 0..<100 {
    compare_program(seed, 6)
  }
}

///|
test "random programs, medium" {
  for seed in 100..<130 {
    compare_program(seed, 30)
  }
}

///|
test "random programs, long" {
  for seed in 200..<208 {
    compare_program(seed, 150)
  }
}

///|
/// A tensor of small integers, usually an old one.
fn Program::like(self : Program, shape : Array[Int32]) -> @tf.Tensor raise {
  let old = self.pool.filter(x => x.shape == shape)
  if old.length() > 0 && self.below(4) > 0 {
    return old[self.below(old.length())]
  }
  let size = shape.fold(init=1, (a, n) => a * n)
  let values = Array::makei(size, _ => (self.below(7) - 3).to_double())
  @tf.tensor(values, shape~)
}

///|
/// Matrix products and convolutions, whose shaders go on with the operations after them.
/// All results have the same shape, so that everything can be combined.
fn Program::product_step(self : Program, channels : Int32) -> @tf.Tensor raise {
  let shape = [1, 4, 5, channels]
  let x = self.like(shape)
  match self.below(12) {
    0 | 1 => x.conv2d(self.like([3, 3, channels, channels]), pad=Same)
    2 => x.conv2d(self.like([1, 1, channels, channels]))
    3 | 4 => x.depthwise_conv2d(self.like([3, 2, channels, 1]), pad=Same)
    5 =>
      x
      .reshape([20, channels])
      .mat_mul(self.like([channels, channels]))
      .reshape(shape)
    6 => {
      let y = x.transpose(perm=[0, 3, 1, 2])
      let filter = self.like([2, 2, channels, channels])
      y
      .conv2d(filter, pad=Same, format=ChannelsFirst)
      .maximum(-9)
      .transpose(perm=[0, 2, 3, 1])
    }
    7 | 8 => x.add(self.like(shape))
    9 => x.mul(self.like([channels]))
    10 => x.relu().sub(self.like(shape).minimum(self.like([5, 1])))
    _ =>
      x
      .slice([0, 1, 0, 0], [1, 3, 5, channels])
      .pad([(0, 0), (0, 1), (0, 0), (0, 0)])
  }
}

///|
fn run_products(seed : Int32) -> Array[Array[Double]] raise {
  let p = {
    random: @kernel.Alea::new("products \{seed}"),
    pool: [],
    results: [],
  }
  let results = []
  let channels = [1, 3, 4, 8][p.below(4)]
  for _ in 0..<12 {
    // Intermediate results live until the end of the scope, are kept, or are read.
    let kept = @tf.tidy(() => {
      let outside = p.pool.copy()
      let made = []
      for _ in 0..<=p.below(5) {
        let y = p.product_step(channels).clip_by_value(-9, 9)
        p.pool.push(y)
        made.push(y)
        if p.below(6) == 0 {
          results.push(y.data())
        }
      }
      p.pool.clear()
      p.pool.append(outside)
      made.filter(_ => p.below(2) == 0)
    })
    p.pool.append(kept)
    while p.pool.length() > 6 {
      let x = p.pool.remove(p.below(p.pool.length()))
      if p.below(2) == 0 {
        results.push(x.data())
      }
      x.dispose()
    }
  }
  for x in p.pool {
    results.push(x.data())
    x.dispose()
  }
  results
}

///|
test "random programs with products and convolutions" {
  for seed in 0..<60 {
    let before = @tf.memory()
    let actual = run_products(seed)
    let backend = @tf.get_backend()
    @tf.set_backend("cpu")
    let expected = {
      defer (@tf.set_backend(backend) catch { _ => () })
      run_products(seed)
    }
    assert_eq(actual.length(), expected.length())
    for i, x in actual {
      assert_eq((seed, i, x), (seed, i, expected[i]))
    }
    assert_eq(@tf.memory().num_tensors, before.num_tensors)
    assert_eq(@tf.memory().num_data_buffers, before.num_data_buffers)
  }
}

///|
/// Shaders can use a limited number of tensors, usually 8. Storing an intermediate result
/// makes one more of what depends on it.
test "intermediate results that are stored later" {
  let tensor = (k : Int32) => {
    @tf.tensor(Array::makei(256, i => ((i * k + k) % 7 - 3).to_double()), shape=[
      16, 16,
    ])
  }
  let expected = @tf.tidy(() => {
    let backend = @tf.get_backend()
    @tf.set_backend("cpu")
    defer (@tf.set_backend(backend) catch { _ => () })
    let mut y = tensor(1).square().add(tensor(1))
    for k in 2..<8 {
      y = y.add(tensor(k))
    }
    y.data()
  })
  let sum = (p : @tf.Tensor, x : @tf.Tensor, c : Array[@tf.Tensor]) => {
    c.iter().fold(init=p.add(x), (y, c) => y.add(c))
  }
  // By reading it
  @tf.tidy(() => {
    let x = tensor(1)
    let c = Array::makei(6, k => tensor(k + 2))
    let p = x.square()
    let y = sum(p, x, c)
    p.data() |> ignore
    assert_eq(y.data(), expected)
  })
  // By using it for a sum
  @tf.tidy(() => {
    let x = tensor(1)
    let c = Array::makei(6, k => tensor(k + 2))
    let p = x.square()
    let y = sum(p, x, c)
    p.data() |> ignore
    assert_eq(y.sum().item(), expected.iter().fold(init=0.0, (a, b) => a + b))
  })
  // By combining it with a matrix product
  @tf.tidy(() => {
    let x = tensor(1)
    let c = Array::makei(6, k => tensor(k + 2))
    let p = x.square()
    let y = sum(p, x, c)
    let z = sum(tensor(8).mat_mul(tensor(9)), p, c[:4].to_owned())
    z.data() |> ignore
    assert_eq(y.data(), expected)
  })
}

///|
test "long chains and many inputs" {
  let xs = Array::makei(20, i => @tf.tensor([i, 1, -i].map(v => v.to_double())))
  let mut y = xs[0]
  for i in 0..<200 {
    y = y.add(xs[i % 20]).sub(1)
  }
  assert_eq(
    y.data(),
    [1900 - 200, 200 - 199, -1900 - 200].map(v => v.to_double()),
  )
}

///|
test "products with long inner dimensions" {
  for shape in [(3, 5000, 2), (4, 4096, 8), (1, 1025, 1)] {
    let (n, k, m) = shape
    let a = @tf.tensor(Array::makei(n * k, i => (i % 5 - 2).to_double()), shape=[
      n, k,
    ])
    let b = @tf.tensor(Array::makei(k * m, i => (i % 7 - 3).to_double()), shape=[
      k, m,
    ])
    let expected = Array::makei(n * m, i => {
      let mut s = 0
      for j in 0..<k {
        s += ((i / m * k + j) % 5 - 2) * ((j * m + i % m) % 7 - 3)
      }
      s.to_double()
    })
    assert_eq(a.mat_mul(b).data(), expected)
    let ta = a.transpose()
    let tb = b.transpose()
    assert_eq(ta.mat_mul(b, transpose_a=true).data(), expected)
    assert_eq(a.mat_mul(tb, transpose_b=true).data(), expected)
  }
}

///|
test "padding a single number" {
  let x = @tf.tensor([9.0]).pad([(1, 2)], value=4)
  assert_eq(x.add(1).data(), [5, 10, 5, 5])
}

///|
test "clipping integers" {
  let x = @tf.tensor([-7, 0, 3, 100], dtype=I32)
  assert_eq(x.clip_by_value(-2, 5).data(), [-2, 0, 3, 5])
  assert_eq(x.relu6().data(), [0, 0, 3, 6])
}

///|
/// The mean and variance of numbers.
fn moments(values : Array[Double]) -> (Double, Double) {
  let n = values.length().to_double()
  let mean = values.fold(init=0.0, (a, v) => a + v) / n
  let variance = values.fold(init=0.0, (a, v) => a + (v - mean) * (v - mean)) /
    n
  (mean, variance)
}

///|
/// The bounds are more than six standard deviations away, because these numbers differ in
/// every run.
test "random numbers without a seed" {
  let n = 40000
  let x = @tf.random_uniform([n], min=-1, max=3)
  let values = x.data()
  let (mean, variance) = moments(values)
  assert_true((mean - 1).abs() < 0.04)
  assert_true((variance - 4.0 / 3.0).abs() < 0.04)
  // Like in tfjs, numbers just below 3 can become 3 when they are rounded to 32 bits.
  assert_true(values.iter().all(v => v >= -1 && v <= 3))
  // Neighbors and other draws are independent.
  let products = Array::makei(n - 1, i => (values[i] - 1) * (values[i + 1] - 1))
  assert_true(moments(products).0.abs() < 0.05)
  let other = @tf.random_uniform([n], min=-1, max=3).data()
  let products = Array::makei(n, i => (values[i] - 1) * (other[i] - 1))
  assert_true(moments(products).0.abs() < 0.05)

  let y = @tf.random_normal([n], mean=2, std_dev=3).data()
  let (mean, variance) = moments(y)
  assert_true((mean - 2).abs() < 0.1)
  assert_true((variance - 9).abs() < 0.45)
  let within = y.filter(v => (v - 2).abs() < 3).length().to_double()
  assert_true((within / n.to_double() - 0.6827).abs() < 0.015)
}

///|
test "random numbers stay the same" {
  // However often, and together with whatever they are computed
  let x = @tf.random_normal([2000])
  let sum = x.sum().data()[0]
  let doubled = x.mul(2).data()
  let values = x.data()
  assert_true((moments(values).0 * 2000 - sum).abs() < 0.01)
  for i, v in values {
    assert_true((doubled[i] - 2 * v).abs() < 1.0e-5)
  }
}

///|
test "dropout without a seed" {
  let y = @tf.ones([10000]).dropout(0.25).data()
  let dropped = y.filter(v => v == 0).length()
  assert_true((dropped - 2500).abs() < 270)
  assert_true(y.iter().all(v => v == 0 || (v - 4.0 / 3.0).abs() < 1.0e-6))
}

///|
/// Every element has to vary from draw to draw, like the whole tensor does.
test "random numbers at the same position" {
  let n = 1600
  let draws = 400
  let mut low = @tf.zeros([n])
  let mut ups = @tf.zeros([n])
  let mut last = @tf.zeros([n])
  for _ in 0..<draws {
    let x = @tf.random_uniform([n])
    low = low.add(x.less(0.5).cast(F32))
    ups = ups.add(x.greater(last).cast(F32))
    last = x
  }
  // 200 with a standard deviation of 10, and of about 6 for the comparisons.
  assert_true(low.data().iter().all(v => (v - 200).abs() < 75))
  assert_true(ups.data().iter().all(v => (v - 200).abs() < 50))
}

///|
test "positions of extremes in long tensors" {
  let random = @kernel.Alea::new("extremes")
  let nan = 0.0 / 0.0
  for shape in [[3, 700], [700, 3], [2, 257, 2], [1, 256], [1, 70000]] {
    let size = shape.fold(init=1, (a, n) => a * n)
    // With so few different numbers, the first of many equal ones has to win.
    let values = Array::makei(size, i => {
      let n = (random.next() * 40).floor()
      if n == 7 || (i < 2 && shape[0] < 3) {
        nan
      } else {
        n
      }
    })
    let axis = if shape[0] == 700 { 0 } else { 1 }
    let m = shape[axis]
    let inner = shape[axis + 1:].fold(init=1, (a, n) => a * n)
    let expected = (better : (Double, Double) -> Bool) => {
      Array::makei(size / m, i => {
        let base = i / inner * inner * m + i % inner
        let mut best = 0
        for k in 1..<m {
          if better(values[base + k * inner], values[base + best * inner]) {
            best = k
          }
        }
        best
      })
    }
    let x = @tf.tensor(values, shape~)
    assert_eq(x.arg_max(axis~).ints(), expected((a, b) => a > b))
    assert_eq(x.arg_min(axis~).ints(), expected((a, b) => a < b))
    // Computed on the way, and as integers without NaN
    let y = @tf.tensor(
      values.map(v => if v.is_nan() { 0.0 } else { v }),
      shape~,
    )
    let highest = y.data()
    for i, k in y.mul(2.0).cast(I32).arg_max(axis~).ints() {
      let base = i / inner * inner * m + i % inner
      for j in 0..<m {
        let (best, other) = (
          highest[base + k * inner],
          highest[base + j * inner],
        )
        assert_true(best > other || (best == other && k <= j))
      }
    }
  }
}

///|
test "views that show everything" {
  let x = @tf.tidy(() => u([3, 1, 4], 1).add(1.0))
  let expected = x.data()
  let views = @tf.tidy(() => {
    [
      x.transpose(perm=[1, 0, 2]),
      x.transpose(perm=[0, 2, 1]),
      x.slice([0, 0, 0], [3, 1, 4]),
      x.reverse(axis=[1]),
    ]
  })
  let sums = views.map(v => v.add(v))
  x.dispose()
  views[0].dispose()
  for i, v in views {
    if i > 0 {
      assert_eq(v.data(), expected)
    }
    assert_eq(sums[i].data(), expected.map(e => 2.0 * e))
  }
  assert_eq(views[1].shape, [3, 4, 1])
}

///|
test "scattering into a tensor leaves it alone" {
  let x = @tf.tidy(() => u([4, 3], 1).add(1.0))
  let before = @tf.tidy(() => x.add(0.0)).data()
  let y = x.tensor_scatter_update(
    @tf.tensor([2, 0], shape=[2, 1], dtype=I32),
    @tf.fill([2, 3], 7),
  )
  let expected = before.copy()
  for i in [0, 1, 2, 6, 7, 8] {
    expected[i] = 7
  }
  assert_eq(y.data(), expected)
  assert_eq(x.data(), before)
}
