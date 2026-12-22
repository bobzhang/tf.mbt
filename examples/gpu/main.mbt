// Compares the CPU and WebGPU backends in a browser, and trains a small convolutional
// network on both. See index.html.

///|
/// Milliseconds per run of `f`, including the time until results are available.
async fn measure(f : () -> @tf.Tensor raise) -> Double {
  // Compile shaders and fill the pool of buffers first.
  let first = @tf.tidy(() => f().sum())
  first.read_data() |> ignore
  first.dispose()
  let start = @env.now()
  let mut runs = 0
  while runs == 0 || @env.now() - start < 200 {
    // The sum needs every result, so that no work can be left out.
    let last = @tf.tidy(() => {
      let mut sum = f().sum()
      for _ in 1..<5 {
        sum = sum.add(f().sum())
      }
      sum
    })
    last.read_data() |> ignore
    last.dispose()
    runs += 5
  }
  (@env.now() - start).reinterpret_as_int64().to_double() / runs.to_double()
}

///|
async fn benchmark() -> Unit {
  let a = @tf.random_uniform([512, 512], seed=1)
  let b = @tf.random_uniform([512, 512], seed=2)
  let images = @tf.random_uniform([8, 64, 64, 16], seed=1)
  let filter = @tf.random_uniform([3, 3, 16, 32], seed=2)
  let big = @tf.random_uniform([1000, 1000], seed=1)
  let cases : Array[(String, () -> @tf.Tensor raise)] = [
    ("mat_mul 512", () => a.mat_mul(b)),
    ("conv2d", () => images.conv2d(filter, pad=Same)),
    (
      "conv2d gradients",
      () => {
        let (_, grads) = @tf.value_and_grads(
          xs => xs[0].conv2d(xs[1], pad=Same).sum(),
          [images, filter],
        )
        grads[1]
      },
    ),
    ("max_pool", () => images.max_pool([2])),
    ("add 1M", () => big.add(big)),
    ("exp 1M", () => big.exp()),
    ("softmax 1M", () => big.softmax()),
    ("sum 1M", () => big.sum()),
    ("transpose 1M", () => big.transpose()),
  ]
  for c in cases {
    let ms = measure(c.1)
    println("  \{c.0.pad_end(20, ' ')} \{(ms * 100).round() / 100} ms")
  }
}

///|
/// Learns to tell horizontal from vertical stripes.
async fn train() -> Unit {
  let n = 512
  let rows = @tf.range(0, 16).reshape([1, 16, 1, 1])
  let cols = @tf.range(0, 16).reshape([1, 1, 16, 1])
  let label = @tf.range(0, n.to_double()).mod(2)
  let pick = label.reshape([n, 1, 1, 1])
  let stripes = rows.mul(pick).add(cols.mul(@tf.scalar(1).sub(pick)))
  let noise = @tf.random_uniform([n, 16, 16, 1], min=-1, max=1, seed=3)
  let x = stripes.mul(1.5).sin().add(noise)
  let model = @layers.sequential(input_shape=[16, 16, 1], [
    @layers.conv2d(16, [3, 3], activation=Relu, pad=Same),
    @layers.max_pooling2d(),
    @layers.conv2d(32, [3, 3], activation=Relu, pad=Same),
    @layers.max_pooling2d(),
    @layers.flatten(),
    @layers.dense(2, activation=Softmax),
  ])
  model.compile(
    optimizer=@tf.adam(learning_rate=0.003),
    loss=[SparseCategoricalCrossentropy],
    metrics=[Accuracy],
  )
  let start = @env.now()
  let history = model.fit_async(
    x,
    label.reshape([n, 1]),
    epochs=4,
    batch_size=64,
    seed=1,
  )
  let accuracy = history.values["acc"]
  println(
    "  training: \{@env.now() - start} ms, accuracy \{accuracy[accuracy.length() - 1]}",
  )
}

///|
async fn main {
  let backends = ["cpu"]
  match @webgpu.WebGpuBackend::create() {
    Some(gpu) => {
      @tf.register_backend("webgpu", gpu, priority=3)
      backends.push("webgpu")
    }
    None => println("There is no usable GPU")
  }
  for backend in backends {
    @tf.set_backend(backend)
    println(backend)
    benchmark()
    train()
  }
  println("Finished")
}
