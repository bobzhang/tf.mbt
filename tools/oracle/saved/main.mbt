// Prints models saved by the port, for tools/oracle/check_saved.cjs to load with tfjs.

///|
fn u(shape : Array[Int32], seed : Int32) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, min=-2, max=2, seed~)
}

///|
fn describe(x : @tf.Tensor) -> Json raise @tf.TfError {
  { "shape": x.shape, "values": x.data() }
}

///|
/// Trains the model, saves it, and trains it further.
fn show(name : String, model : @layers.Model) -> Unit raise {
  let xs = []
  for i, s in model.inputs {
    xs.push(u([4] + s.shape[1:].to_owned(), i + 1))
  }
  let ys = []
  for i, s in model.outputs {
    ys.push(u([4] + s.shape[1:].to_owned(), i + 50).softmax())
  }
  model.fit(xs, ys, epochs=2, shuffle=false) |> ignore
  let artifacts = model.to_artifacts(include_optimizer=true)
  let predictions = model.predict_all(xs).map(describe)
  let history = model.fit(xs, ys, epochs=3, shuffle=false)
  let json : Json = {
    "name": name,
    "model": artifacts.model_json(),
    "weights": @base64.encode(artifacts.weight_data),
    "inputs": Json::array(xs.map(describe)),
    "targets": Json::array(ys.map(describe)),
    "predictions": Json::array(predictions),
    "losses": history.values["loss"],
  }
  println(json.stringify())
}

///|
fn main raise {
  let optimizers = [
    ("sgd", @tf.sgd(0.1)),
    ("momentum", @tf.momentum(0.05, 0.9, nesterov=true)),
    ("adagrad", @tf.adagrad(0.1)),
    ("adadelta", @tf.adadelta(learning_rate=0.1)),
    ("adam", @tf.adam(learning_rate=0.01)),
    ("rmsprop", @tf.rmsprop(0.01, momentum=0.5)),
  ]
  for pair in optimizers {
    let (name, optimizer) = pair
    let model = @layers.sequential(
      [
        @layers.dense(5, activation=Tanh, kernel_regularizer=@layers.l2()),
        @layers.batch_normalization(),
        @layers.dense(3, activation=Softmax),
      ],
      input_shape=[4],
    )
    model.compile(optimizer~, loss=[CategoricalCrossentropy], metrics=[Accuracy])
    show(name, model)
  }
  // tfjs gets NaN when a gradient is close to 0, so this one has to be simple.
  let line = @layers.sequential([@layers.dense(1)], input_shape=[2])
  line.compile(optimizer=@tf.rmsprop(0.001, centered=true), loss=[
    MeanSquaredError,
  ])
  show("rmsprop centered", line)
  let images = @layers.sequential(
    [
      @layers.conv2d(4, [3], pad=Same, activation=Relu),
      @layers.max_pooling2d(),
      @layers.depthwise_conv2d([2]),
      @layers.separable_conv2d(3, [2]),
      @layers.conv2d_transpose(2, [2], strides=[2]),
      // Not `Nearest`: its gradient is wrong in tfjs after the first image.
      @layers.up_sampling2d(interpolation=Bilinear),
      @layers.zero_padding2d(),
      @layers.cropping2d(rows=(1, 0)),
      @layers.global_average_pooling2d(),
    ],
    input_shape=[8, 8, 2],
  )
  images.compile(optimizer=@tf.sgd(0.1), loss=[MeanSquaredError])
  show("images", images)
  let x = @layers.input([5, 3])
  let y = @layers.input([3])
  let states = @layers.lstm(4, return_state=true).apply_multi([x])
  let both = @layers.bidirectional(back => {
    @layers.simple_rnn(3, go_backwards=back)
  }).apply(@layers.time_distributed(@layers.dense(3, activation=Gelu)).apply(x))
  let inner = @layers.sequential([@layers.dense(6), @layers.leaky_relu()], input_shape=[
    3,
  ])
  let merged = @layers.add().apply_all([both, inner.as_layer().apply(y)])
  let stacked = @layers.rnn(
    @layers.stacked_cells([@layers.gru_cell(2), @layers.lstm_cell(3)]),
  ).apply(x)
  let shared = @layers.dense(3, activation=Gelu)
  // The last one, because in tfjs all recurrent layers after it would get the state,
  // too. And no sequences, because it cannot add up losses with different ranks.
  let sequences = @layers.gru(4).apply_multi([
    shared.apply(shared.apply(x)),
    states[2],
  ])
  let functional = @layers.model([x, y], [
    @layers.concatenate().apply_all([merged, stacked]),
    sequences[0],
  ])
  functional.compile(optimizer=@tf.adam(), loss=[
    MeanSquaredError,
    MeanAbsoluteError,
  ])
  show("functional", functional)
  let frames = @layers.sequential(
    [
      @layers.conv_lstm2d(2, [2], data_format=ChannelsFirst),
      @layers.flatten(data_format=ChannelsFirst),
      @layers.layer_normalization(),
      @layers.prelu(),
    ],
    input_shape=[3, 1, 4, 4],
  )
  frames.compile(optimizer=@tf.sgd(0.01), loss=[MeanSquaredError])
  show("frames", frames)
}
