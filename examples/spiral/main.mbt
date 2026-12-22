// Trains a small network to tell apart three interleaved spirals.

///|
let points = 100

///|
fn spirals() -> (@tf.Tensor, @tf.Tensor) raise {
  let noise = @tf.random_normal([3 * points], std_dev=0.15, seed=1).data()
  let xs = []
  let labels = []
  for class in 0..<3 {
    for k in 0..<points {
      let radius = k.to_double() / points.to_double()
      let angle = 4.0 * (class.to_double() + radius) + noise[class * points + k]
      xs.push([radius * @math.sin(angle), radius * @math.cos(angle)])
      labels.push(class)
    }
  }
  (@tf.tensor(xs), @tf.tensor(labels))
}

///|
fn main raise {
  let (xs, labels) = spirals()
  let model = @layers.sequential(
    [
      @layers.dense(
        32,
        activation=Relu,
        kernel_initializer=@layers.he_normal(seed=1),
      ),
      @layers.dense(
        32,
        activation=Relu,
        kernel_initializer=@layers.he_normal(seed=2),
      ),
      @layers.dense(
        3,
        activation=Softmax,
        kernel_initializer=@layers.glorot_normal(seed=3),
      ),
    ],
    input_shape=[2],
  )
  println(model.summary())
  model.compile(
    optimizer=@tf.adam(learning_rate=0.01),
    loss=[SparseCategoricalCrossentropy],
    metrics=[Accuracy],
  )
  model.fit(xs, labels, epochs=100, seed=1, on_epoch_end=(epoch, logs) => {
    if (epoch + 1) % 20 == 0 {
      println(
        "epoch \{epoch + 1}: loss \{logs["loss"]}, accuracy \{logs["acc"]}",
      )
    }
    true
  })
  |> ignore
  println(model.predict(@tf.tensor([[0.0, 0.5], [0.5, 0.0]])))
}
