// This library's side of the comparison with tfjs, see index.html. tfjs.js does the same
// with tfjs: change both together.

///|
/// Prints the median of several runs of `f`, in milliseconds. `f` does something `per` times
/// and has to wait for the result.
async fn measure(
  name : String,
  runs : Int32,
  per : Int32,
  f : async () -> Unit,
) -> Unit {
  guard name.contains(@ui.query("only")) else { return }
  // Compile shaders and fill the pool of buffers first.
  for _ in 0..<3 {
    f()
  }
  let times = []
  for _ in 0..<runs {
    let start = @ui.now()
    f()
    times.push((@ui.now() - start) / per.to_double())
  }
  times.sort()
  println("time|\{name}|\{times[runs / 2]}")
}

///|
async fn read(x : @tf.Tensor) -> Double {
  let value = x.read_data()[0]
  x.dispose()
  value
}

///|
/// The gradient of the sum of `f` with respect to the last of `xs`.
fn slope(
  xs : Array[@tf.Tensor],
  f : (Array[@tf.Tensor]) -> @tf.Tensor raise,
) -> @tf.Tensor raise {
  let (_, grads) = @tf.value_and_grads(xs => f(xs).sum(), xs)
  grads[grads.length() - 1]
}

///|
async fn operations() -> Unit {
  let a = @tf.random_uniform([512, 512], seed=1)
  let b = @tf.random_uniform([512, 512], seed=2)
  let images = @tf.random_uniform([8, 64, 64, 16], seed=1)
  let filter = @tf.random_uniform([3, 3, 16, 32], seed=2)
  let big = @tf.random_uniform([1000, 1000], seed=1)
  let wide = @tf.random_uniform([4, 256, 256, 32], seed=4)
  let depthwise = @tf.random_uniform([3, 3, 32, 1], seed=5)
  let cases : Array[(String, () -> @tf.Tensor raise)] = [
    ("matMul, 512×512", () => a.mat_mul(b)),
    (
      "conv2d, 8×64×64×16 to 32 channels",
      () => images.conv2d(filter, pad=Same),
    ),
    (
      "conv2d, its gradient",
      () => slope([images, filter], xs => xs[0].conv2d(xs[1], pad=Same)),
    ),
    (
      "depthwiseConv2d, 4×256×256×32",
      () => wide.depthwise_conv2d(depthwise, pad=Same),
    ),
    ("maxPool 2×2, 4×256×256×32", () => wide.max_pool([2])),
    (
      "maxPool 2×2, its gradient",
      () => slope([wide], xs => xs[0].max_pool([2])),
    ),
    (
      "avgPool 3×3, 4×256×256×32",
      () => wide.avg_pool([3], strides=[1], pad=Same),
    ),
    (
      "avgPool 3×3, its gradient",
      () => slope([wide], xs => xs[0].avg_pool([3], strides=[1], pad=Same)),
    ),
    ("add, 1M elements", () => big.add(big)),
    ("softmax, 1M elements", () => big.softmax()),
    ("transpose, 1M elements", () => big.transpose()),
    (
      "8 element-wise operations, 1M elements",
      () => big.mul(2).add(1).tanh().square().sub(big).mul(0.5).exp().add(big),
    ),
  ]
  for c in cases {
    // The sums need every result, so that no work can be left out.
    measure(c.0, 41, 5, () => {
      read(
        @tf.tidy(() => {
          let mut sum = (c.1)().sum()
          for _ in 1..<5 {
            sum = sum.add((c.1)().sum())
          }
          sum
        }),
      )
      |> ignore
    })
  }
}

///|
/// Learns to tell horizontal from vertical stripes.
async fn network() -> Unit {
  let n = 512
  let rows = @tf.range(0, 16).reshape([1, 16, 1, 1])
  let cols = @tf.range(0, 16).reshape([1, 1, 16, 1])
  let label = @tf.range(0, n.to_double()).mod(2)
  let pick = label.reshape([n, 1, 1, 1])
  let stripes = rows.mul(pick).add(cols.mul(@tf.scalar(1).sub(pick)))
  let noise = @tf.random_uniform([n, 16, 16, 1], min=-1, max=1, seed=3)
  let x = stripes.mul(1.5).sin().add(noise)
  let y = label.reshape([n, 1])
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
  measure("training a small convolutional network, 4 epochs", 15, 1, () => {
    model.fit_async(x, y, epochs=4, batch_size=64) |> ignore
  })
}

///|
async fn fluid(side : Int32, steps : Int32, runs : Int32) -> Unit {
  let fluid = @solver.Fluid::new(side)
  measure("one step of the fluid, \{side}×\{side}", runs, steps, () => {
    for _ in 0..<steps {
      fluid.step(@solver.wanderers(1), 0.2, 30)
    }
    read(@tf.tidy(() => fluid.dye.sum())) |> ignore
  })
  fluid.dispose()
}

///|
/// Looks for the flow that turns a disk into a square.
async fn search() -> Unit {
  let side = 96
  let grid = @solver.Grid::new(side)
  let target = @tf.tidy(() => {
    grid.places
    .sub(side.to_double() / 2)
    .abs()
    .max(axis=[2], keep_dims=true)
    .less(side.to_double() / 5)
    .cast(F32)
  })
  grid.dispose()
  let search = @solver.Search::new(target)
  measure("gradients of the fluid through 16 steps, 96×96", 21, 1, () => {
    search.improve(16, 12)
  })
  search.dispose()
}

///|
async fn writer() -> Unit {
  let files = @async.all(
    @model.sources.map(name => () => @data.url("/" + name).lines().to_array()),
  )
  let writer = @model.Writer::new(files.flatten().join("\n"))
  measure("one training step of the GPT with 1.8M weights", 41, 1, () => {
    writer.learn(read=true)
  })
}

///|
/// Classifies pictures with MobileNet v2, which was trained by Google.
async fn mobilenet() -> Unit {
  let url = @ui.query("model")
  guard url != "" && "MobileNet v2".contains(@ui.query("only")) else { return }
  let picture = (name : String) => {
    @browser.from_pixels(@browser.Pixels::by_id(name))
    .resize_bilinear((224, 224))
    .div(255)
    .expand_dims()
  }
  let start = @ui.now()
  let model = @graph.load_graph_model(@io.http(url))
  for i, name in @ui.query("pictures").split(",") {
    let name = name.to_owned()
    let scores = @tf.tidy(() => model.predict([picture(name)])[0])
    let values = scores.read_data()
    scores.dispose()
    if i == 0 {
      println(
        "time|MobileNet v2, loading and first picture|\{@ui.now() - start}",
      )
    }
    println("values|\{name}|\{values.map(v => v.to_string()).join(",")}")
  }
  let one = @tf.tidy(() => picture("cat"))
  let many = one.tile([32, 1, 1, 1])
  let classify = async fn(x : @tf.Tensor) {
    read(@tf.tidy(() => model.predict([x])[0].sum())) |> ignore
  }
  measure("MobileNet v2, one picture", 41, 1, () => classify(one))
  measure("MobileNet v2, 32 pictures", 15, 1, () => classify(many))
  @tf.dispose([one, many])
  model.dispose()
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  guard gpu is Some(gpu) else {
    println("There is no usable GPU")
    return
  }
  @tf.register_backend("webgpu", gpu, priority=3)
  if @ui.query("backend") != "" {
    @tf.set_backend(@ui.query("backend"))
  }
  operations()
  network()
  fluid(256, 20, 15)
  fluid(1024, 5, 11)
  search()
  writer()
  mobilenet()
  println("Finished")
}
