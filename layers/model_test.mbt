///|
fn close_to(actual : @tf.Tensor, values : Array[Double]) -> Unit raise {
  check_close(actual, values)
}

///|
test "learns xor" {
  let model = @layers.sequential(
    [
      @layers.dense(8, activation=Tanh, kernel_initializer=g(1)),
      @layers.dense(1, activation=Sigmoid, kernel_initializer=g(2)),
    ],
    input_shape=[2],
  )
  let x = @tf.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
  let y = @tf.tensor([[0.0], [1.0], [1.0], [0.0]])
  model.compile(
    optimizer=@tf.adam(learning_rate=0.1),
    loss=[BinaryCrossentropy],
    metrics=[Accuracy],
  )
  let before = @tf.memory().num_tensors
  let history = model.fit(x, y, epochs=1, seed=1)
  // The first step creates the state of the optimizer, after that nothing is left.
  let state = @tf.memory().num_tensors
  assert_eq(state - before, 8)
  let last = model.fit(x, y, epochs=100, seed=1)
  assert_eq(@tf.memory().num_tensors, state)
  assert_true(last.values["loss"][99] < 0.05)
  assert_true(last.values["loss"][99] < history.values["loss"][0])
  assert_eq(last.values["acc"][99], 1)
  assert_eq(model.evaluate(x, y)["acc"], 1)
  close_to(model.predict(x).round(), [0, 1, 1, 0])
}

///|
test "functional models" {
  let a = @layers.input([2])
  let b = @layers.input([3])
  let shared = @layers.dense(4, kernel_initializer=@layers.ones())
  let left = shared.apply(@layers.dense(3, kernel_initializer=g(1)).apply(a))
  let right = shared.apply(b)
  let sum = @layers.add().apply_all([left, right])
  let model = @layers.model([a, b], [
    sum,
    @layers.concatenate().apply_all([left, right]),
  ])
  assert_eq(model.layers.length(), 4)
  assert_eq(model.weights().length(), 4)
  assert_eq(model.outputs.map(s => s.shape), [[-1, 4], [-1, 8]])
  let ys = model.predict_all((u([5, 2], 1), u([5, 3], 2)), batch_size=2)
  assert_eq(ys.map(y => y.shape), [[5, 4], [5, 8]])
  // Two losses are added up.
  model.compile(
    optimizer=@tf.sgd(0.01),
    loss=[MeanSquaredError, MeanAbsoluteError],
    metrics=[LossMetric("mae", MeanAbsoluteError)],
  )
  let logs = model.train_on_batch(
    (u([5, 2], 1), u([5, 3], 2)),
    (u([5, 4], 3), u([5, 8], 4)),
  )
  assert_eq(logs.keys().collect(), [
    "loss", "output1_loss", "output2_loss", "output1_mae", "output2_mae",
  ])
  assert_true(
    (logs["loss"] - logs["output1_loss"] - logs["output2_loss"]).abs() < 1.0e-4,
  )
  // All inputs of the outputs must be known.
  let r = Ok(@layers.model([a], [sum])) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::InvalidArgument(_)))
}

///|
test "models as layers and frozen weights" {
  let base = @layers.sequential(
    [@layers.dense(3, activation=Relu, kernel_initializer=g(1))],
    input_shape=[2],
  )
  let layer = base.as_layer()
  let model = @layers.sequential(
    [layer, @layers.dense(1, kernel_initializer=g(2))],
    input_shape=[2],
  )
  assert_eq(model.weights().length(), 4)
  layer.set_trainable(false)
  assert_eq(model.trainable_weights().length(), 2)
  let x = u([4, 2], 1)
  let before = base.predict(x).data()
  model.compile(optimizer=@tf.sgd(0.1), loss=[MeanSquaredError])
  let old = model.predict(x).data()
  model.fit(x, u([4, 1], 2), epochs=2) |> ignore
  close_to(base.predict(x), before)
  assert_not_eq(model.predict(x).data(), old)
}

///|
test "saving weights" {
  let create = (seed : Int32) => {
    @layers.sequential(
      [
        @layers.dense(3, kernel_initializer=g(seed)),
        @layers.batch_normalization(),
        @layers.dense(2, kernel_initializer=g(seed + 1)),
      ],
      input_shape=[4],
    )
  }
  let a = create(1)
  let b = create(5)
  let x = u([3, 4], 1)
  let expected = a.predict(x).data()
  assert_not_eq(b.predict(x).data(), expected)
  let json = a.save_weights().stringify()
  b.load_weights(@json.parse(json))
  close_to(b.predict(x), expected)
  let r = Ok(b.load_weights({})) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::InvalidArgument(_)))
  let before = @tf.memory().num_tensors
  a.dispose()
  assert_eq(before - @tf.memory().num_tensors, 8)
}

///|
test "constraints are applied after updates" {
  // tfjs accepts constraints, but ignores them during training.
  let norm : @layers.Constraint = MaxNorm(max=0.3, axis=0)
  let layer = @layers.dense(2, kernel_initializer=g(1), kernel_constraint=norm)
  let model = @layers.sequential([layer], input_shape=[3])
  model.compile(optimizer=@tf.sgd(0.1), loss=[MeanSquaredError])
  model.train_on_batch(u([4, 3], 1), u([4, 2], 2)) |> ignore
  let norms = layer.weight("kernel").norm(axis=[0]).data()
  assert_true(norms.all(n => n < 0.3001))
  let w = @tf.tensor([[3.0, 0.1], [-4.0, 0.0]])
  let unit : @layers.Constraint = UnitNorm(axis=0)
  close_to(unit.apply(w), [0.6, 0.999999, -0.8, 0])
  let positive : @layers.Constraint = NonNeg
  close_to(positive.apply(w), [3, 0.1, 0, 0])
  let range : @layers.Constraint = MinMaxNorm(min=1, max=2, rate=1, axis=0)
  close_to(range.apply(w), [1.2, 0.999999, -1.6, 0])
}

///|
test "validation and early stopping" {
  let model = @layers.sequential([@layers.dense(1, kernel_initializer=g(1))], input_shape=[
    2,
  ])
  model.compile(optimizer=@tf.sgd(0), loss=[MeanSquaredError])
  let (x, y) = (u([8, 2], 1), u([8, 1], 2))
  let history = model.fit(x, y, epochs=10, validation_split=0.25, callbacks=[
    @layers.early_stopping(patience=2),
  ])
  // Nothing improves without learning.
  assert_eq(history.epochs, 3)
  assert_eq(history.values["val_loss"].length(), 3)
  let history = model.fit(x, y, validation_data=([x], [y]))
  assert_true(
    (history.values["val_loss"][0] - model.evaluate(x, y)["loss"]).abs() <
    1.0e-6,
  )
}

///|
test "layers that act during training" {
  let x = @tf.ones([50, 40])
  let mean = (layer : @layers.Layer) => {
    let y = layer.call([x], training=true)
    assert_eq(layer.call([x]).data(), x.data())
    assert_not_eq(y.data(), x.data())
    y.mean().item()
  }
  assert_true((mean(@layers.dropout(0.5, seed=1)) - 1).abs() < 0.1)
  assert_true((mean(@layers.gaussian_noise(0.5, seed=1)) - 1).abs() < 0.1)
  assert_true((mean(@layers.gaussian_dropout(0.3, seed=1)) - 1).abs() < 0.1)
  mean(@layers.alpha_dropout(0.3, seed=1)) |> ignore
  // Alpha dropout keeps the mean and variance of normal inputs.
  let normal = @tf.random_normal([100, 100], seed=1)
  let y = @layers.alpha_dropout(0.3, seed=2).call([normal], training=true)
  let (m, v) = y.moments()
  assert_true(m.item().abs() < 0.05 && (v.item() - 1).abs() < 0.05)
  let drop = @layers.spatial_dropout1d(0.5, seed=1)
  let y = drop.call([@tf.ones([2, 3, 8])], training=true)
  // Whole channels are dropped.
  close_to(y.max(axis=[1]).sub(y.min(axis=[1])), Array::make(16, 0))
  let lstm = @layers.lstm(3, dropout=0.5, recurrent_dropout=0.5)
  assert_eq(lstm.call([u([2, 4, 3], 1)], training=true).shape, [2, 3])
}

///|
test "metrics" {
  let y = @tf.tensor([1, 0, 1, 1])
  let p = @tf.tensor([1, 1, 0, 1])
  let precision : @layers.Metric = Precision
  let recall : @layers.Metric = Recall
  close_to(precision.apply(y, p), [2.0 / 3])
  close_to(recall.apply(y, p), [2.0 / 3])
  let r2 : @layers.Metric = R2Score
  let y = @tf.tensor([1.0, 2.0, 3.0])
  close_to(r2.apply(y, y), [1])
  close_to(r2.apply(y, @tf.tensor([1.0, 2.0, 4.0])), [0.5])
}

///|
test "wrong shapes" {
  let r = Ok(
    @layers.sequential([@layers.conv2d(1, [3])], input_shape=[2, 2, 1]),
  ) catch {
    e => Err(e)
  }
  assert_true(r is Err(@tf.TfError::ShapeMismatch(_)))
  let model = @layers.sequential([@layers.dense(1)], input_shape=[2])
  let r = Ok(model.predict(u([3, 3], 1))) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::ShapeMismatch(_)))
  let r = Ok(model.fit(u([3, 2], 1), u([3, 1], 1))) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::InvalidArgument(_)))
  model.compile(optimizer=@tf.sgd(0.1), loss=[MeanSquaredError])
  let r = Ok(model.fit(u([3, 2], 1), u([2, 1], 1))) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::ShapeMismatch(_)))
}

///|
test "summary" {
  let model = @layers.sequential(
    [@layers.dense(4), @layers.batch_normalization()],
    input_shape=[2],
  )
  let summary = model.summary()
  assert_true(summary.contains("Total params: 28\n"))
  assert_true(summary.contains("Non-trainable params: 8\n"))
}

///|
test "a part of a loaded model gets a new end" {
  let original = @layers.sequential(
    [
      @layers.dense(5, activation=Tanh, kernel_initializer=g(1)).named("first"),
      @layers.dense(4, activation=Tanh, kernel_initializer=g(2)).named("second"),
      @layers.dense(3, activation=Softmax).named("end"),
    ],
    input_shape=[2],
  )
  let trained = @layers.model_from_json(original.to_json())
  trained.set_weights(original.weights().map(w => w.variable.value()))
  let x = u([6, 2], 3)
  let features = @layers.model(trained.inputs, [trained.output_of("second")])
  let expected = original
    .layer("second")
    .call([original.layer("first").call([x])])
  check_close(features.predict(x), expected.data(), tolerance=0)
  for layer in features.layers {
    layer.set_trainable(false)
  }
  let y = @layers.dense(1).named("new").apply(trained.output_of("second"))
  let model = @layers.model(trained.inputs, [y])
  assert_eq(model.trainable_weights().map(w => w.name), ["kernel", "bias"])
  model.compile(optimizer=@tf.adam(learning_rate=0.1), loss=[MeanSquaredError])
  let history = model.fit(x, u([6, 1], 4), epochs=50)
  assert_true(history.values["loss"][49] < history.values["loss"][0])
  check_close(features.predict(x), expected.data(), tolerance=0)
  let message = try trained.output_of("second", application=1) catch {
    e => "\{e}"
  } noraise {
    _ => fail("no error")
  }
  inspect(message, content="Layer second has no output 0 of application 1")
}
