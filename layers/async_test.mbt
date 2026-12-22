///|
fn small_model() -> @layers.Model raise {
  let model = @layers.sequential(
    [
      @layers.dense(
        6,
        activation=Tanh,
        kernel_initializer=@layers.glorot_uniform(seed=1),
      ),
      @layers.dropout(0.2, seed=5),
      @layers.dense(
        3,
        activation=Softmax,
        kernel_initializer=@layers.glorot_uniform(seed=2),
      ),
    ],
    input_shape=[4],
  )
  model.compile(
    optimizer=@tf.adam(learning_rate=0.05),
    loss=[CategoricalCrossentropy],
    metrics=[Accuracy],
  )
  model
}

///|
async test "fit_async and evaluate_async" {
  let x = u([22, 4], 1)
  let y = u([22, 3], 2).softmax()
  let (a, b) = (small_model(), small_model())
  let expected = a.fit(
    x,
    y,
    epochs=3,
    batch_size=5,
    seed=7,
    validation_split=0.25,
  )
  let epochs = []
  let actual = b.fit_async(
    x,
    y,
    epochs=3,
    batch_size=5,
    seed=7,
    validation_split=0.25,
    on_epoch_end=(epoch, _) => {
      epochs.push(epoch)
      true
    },
  )
  assert_eq(epochs, [0, 1, 2])
  assert_eq(actual.values, expected.values)
  assert_eq(actual.values.keys().collect(), [
    "loss", "acc", "val_loss", "val_acc",
  ])
  assert_eq(b.evaluate_async(x, y), a.evaluate(x, y))
  let model = small_model()
  let history = model.fit_async(
    u([8, 4], 1),
    u([8, 3], 2).softmax(),
    epochs=10,
    on_epoch_end=(epoch, _) => epoch < 1,
  )
  assert_eq(history.epochs, 2)
}
