// Measures common operations on the active backend. Run it with `--release`.

///|
fn bench(name : String, f : () -> @tf.Tensor raise) -> Unit raise {
  // Warm up, then repeat for about 200 ms.
  @tf.tidy(f).dispose()
  let start = @env.now()
  let mut runs = 0
  while runs == 0 || @env.now() - start < 200 {
    @tf.tidy(f).dispose()
    runs += 1
  }
  let ms = (@env.now() - start).reinterpret_as_int64().to_double() /
    runs.to_double()
  println("\{name.pad_end(24, ' ')} \{(ms * 100).round() / 100} ms")
}

///|
fn main raise {
  println("backend: \{@tf.get_backend()}")
  let a = @tf.random_uniform([256, 256], seed=1)
  let b = @tf.random_uniform([256, 256], seed=2)
  let images = @tf.random_uniform([8, 64, 64, 16], seed=1)
  let filter = @tf.random_uniform([3, 3, 16, 32], seed=2)
  let depthwise = @tf.random_uniform([3, 3, 16, 1], seed=2)
  let big = @tf.random_uniform([1000, 1000], seed=1)
  let row = @tf.random_uniform([1000], seed=1)
  let stats = @tf.ones([16])
  bench("mat_mul 256", () => a.mat_mul(b))
  bench("mat_mul 256 transposed", () => a.mat_mul(b, transpose_a=true))
  bench("conv2d", () => images.conv2d(filter, pad=Same))
  bench("conv2d 1x1", () => images.conv2d(filter.slice([0, 0], [1, 1])))
  bench("conv2d gradients", () => {
    let (_, grads) = @tf.value_and_grads(
      xs => xs[0].conv2d(xs[1], pad=Same).sum(),
      [images, filter],
    )
    grads[1]
  })
  bench("depthwise_conv2d", () => images.depthwise_conv2d(depthwise, pad=Same))
  bench("max_pool", () => images.max_pool([2]))
  bench("avg_pool", () => images.avg_pool([2]))
  bench("batch_norm", () => images.batch_norm(stats, stats))
  bench("add 1M", () => big.add(big))
  bench("add 1M scalar", () => big.add(1.0))
  bench("add 1M row", () => big.add(row))
  bench("relu 1M", () => big.relu())
  bench("exp 1M", () => big.exp())
  bench("tanh 1M", () => big.tanh())
  bench("sigmoid 1M", () => big.sigmoid())
  bench("softmax 1M", () => big.softmax())
  bench("sum 1M", () => big.sum())
  bench("sum 1M rows", () => big.sum(axis=[1]))
  bench("sum 1M columns", () => big.sum(axis=[0]))
  bench("transpose 1M", () => big.transpose())
  bench("add 1000 x1000", () => {
    let mut y = row
    for _ in 0..<1000 {
      y = y.add(1.0)
    }
    y
  })
}
