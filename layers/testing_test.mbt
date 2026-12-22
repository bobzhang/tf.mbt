// Helpers shared by the tests, a copy of those of the main package. `golden_test.mbt`
// relies on the same definitions as tools/oracle/generate.cjs.

///|
priv struct Expected {
  dtype : @tf.DType
  shape : Array[Int32]
  values : Array[Double]
}

///|
fn expected(
  dtype : @tf.DType,
  shape : Array[Int32],
  values : String,
) -> Expected raise {
  let values = values
    .split(" ")
    .filter(s => s != "")
    .map(s => s.to_owned())
    .collect()
  {
    dtype,
    shape,
    values: values.map(s => {
      match s {
        "nan" => 0.0 / 0.0
        "inf" => 1.0 / 0.0
        "-inf" => -1.0 / 0.0
        _ => @string.parse_double(s)
      }
    }),
  }
}

///|
/// Raised by `webgpu_setup_test.mbt`: GPUs approximate many functions.
let least_tolerance : Ref[Double] = Ref(0)

///|
fn close(a : Double, b : Double, tolerance : Double) -> Bool {
  let tolerance = Double::max(tolerance, least_tolerance.val)
  if a.is_nan() || b.is_nan() {
    a.is_nan() && b.is_nan()
  } else {
    a == b || (a - b).abs() <= tolerance * Double::max(1, b.abs())
  }
}

///|
fn check_close(
  actual : @tf.Tensor,
  values : Array[Double],
  tolerance~ : Double = 3.0e-6,
) -> Unit raise {
  let data = actual.data()
  assert_eq(data.length(), values.length())
  for i, v in values {
    if !close(data[i], v, tolerance) {
      fail("element \{i} is \{data[i]}, expected \{v}\n\{actual}")
    }
  }
}

///|
fn[T : @tf.TensorContainer] check(
  actual : T,
  expected : Array[Expected],
  tolerance? : Double,
) -> Unit raise {
  let actual = actual.tensors()
  assert_eq(actual.length(), expected.length())
  for i, e in expected {
    assert_eq(actual[i].shape, e.shape)
    assert_eq(actual[i].dtype, e.dtype)
    check_close(actual[i], e.values, tolerance?)
  }
}

///|
fn u(shape : Array[Int32], seed : Int32) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, min=-2, max=2, seed~)
}

///|
fn i(
  shape : Array[Int32],
  n : Int32,
  seed : Int32,
) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, max=n.to_double(), seed~).floor().cast(I32)
}

///|
fn g(seed : Int32) -> @layers.Initializer {
  @layers.glorot_uniform(seed~)
}

///|
fn o(seed : Int32) -> @layers.Initializer {
  @layers.orthogonal(seed~)
}

///|
fn run(shape : Array[Int32], layers : Array[@layers.Layer]) -> @tf.Tensor raise {
  let model = @layers.sequential(layers, input_shape=shape)
  let y = model.predict(u([3] + shape, 1))
  // The inferred shape must agree with the actual one.
  assert_eq(model.outputs[0].shape[1:].to_owned(), y.shape[1:].to_owned())
  y
}

///|
fn merge(
  shapes : Array[Array[Int32]],
  layer : @layers.Layer,
) -> @tf.Tensor raise {
  let inputs = shapes.map(s => @layers.input(s))
  let model = @layers.model(inputs, [layer.apply_all(inputs)])
  let xs = []
  for i, s in shapes {
    xs.push(u([3] + s, i + 1))
  }
  let y = model.predict(xs)
  assert_eq(model.outputs[0].shape[1:].to_owned(), y.shape[1:].to_owned())
  y
}

///|
fn train(
  shape : Array[Int32],
  layers : Array[@layers.Layer],
  y : @tf.Tensor,
  optimizer : @tf.Optimizer,
  loss : @layers.Loss,
  metrics : Array[@layers.Metric],
  class_weights? : Array[@layers.ClassWeights],
) -> Array[@tf.Tensor] raise {
  let model = @layers.sequential(layers, input_shape=shape)
  let x = u([10] + shape, 1)
  model.compile(optimizer~, loss=[loss], metrics~)
  let history = model.fit(
    x,
    y,
    epochs=3,
    batch_size=4,
    shuffle=false,
    validation_split=0.2,
    class_weights?,
  )
  // The values are in the order of insertion: first training, then validation.
  let results = []
  for _, v in history.values {
    results.push(@tf.tensor(v))
  }
  results.push(model.predict(x))
  results
}

///|
/// The number of epochs until a callback stops, if its metric has these values.
fn stops(
  callback : @layers.Callback,
  monitor : String,
  series : @tf.Tensor,
) -> @tf.Tensor raise {
  let model = @layers.sequential([@layers.dense(1)], input_shape=[1])
  model.compile(optimizer=@tf.sgd(0), loss=[MeanSquaredError])
  let values = series.data()
  let history = model.fit(
    @tf.zeros([1, 1]),
    @tf.zeros([1, 1]),
    epochs=values.length(),
    callbacks=[
      @layers.Callback::new(on_epoch_end=(epoch, logs) => {
        logs[monitor] = values[epoch]
        true
      }),
      callback,
    ],
  )
  @tf.scalar(history.epochs.to_double())
}

///|
/// Sets the weights of a decoder and applies it. Both normalizations get the same
/// weights, because tfjs has only one.
fn decoder(
  decoder : @layers.TransformerDecoder,
  xs : Array[@tf.Tensor],
) -> @tf.Tensor raise {
  let y = decoder.layer.call(xs)
  y.dispose()
  let weights = decoder.layer.weights()
  assert_eq(weights.length(), 16)
  for i, w in weights {
    let seed = if i >= 14 { 58 + i - 14 } else { 50 + i }
    w.variable.assign(u(w.variable.shape(), seed))
  }
  decoder.layer.call(xs)
}

///|
/// The outputs of a decoder that gets one position after the other, and its cache.
fn steps(
  block : @layers.TransformerDecoder,
  shape : Array[Int32],
) -> Array[@tf.Tensor] raise {
  let x = u(shape, 1)
  let whole = decoder(block, [x])
  let mut cache = block.cache(shape[0], shape[1], shape[2])
  let ys = []
  for i in 0..<shape[1] {
    let (y, next) = block.step(x.narrow(1, start=i, end=i + 1), cache, i)
    ys.push(y)
    cache = next
  }
  let y = @tf.concat(ys, axis=1)
  check_close(y, whole.data(), tolerance=1.0e-5)
  [y, cache]
}
