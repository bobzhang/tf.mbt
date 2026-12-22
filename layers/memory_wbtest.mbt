// In a file of its own, because async tests of one package run at the same time, and
// others would change the number of tensors.

///|
async test "asynchronous training keeps no tensors" {
  let model = sequential([dense(3, activation=Softmax)], input_shape=[2])
  model.compile(optimizer=@tf.sgd(0.1), loss=[CategoricalCrossentropy], metrics=[
    Accuracy,
  ])
  let (x, y) = (@tf.random_uniform([22, 2]), @tf.random_uniform([22, 3]))
  let before = @tf.memory().num_tensors
  model.fit_async(x, y, epochs=2, batch_size=5, validation_split=0.25) |> ignore
  model.evaluate_async(x, y, batch_size=5) |> ignore
  assert_eq(@tf.memory().num_tensors, before)
  let elements = () => {
    let x = @tf.random_uniform([4, 2], seed=1)
    let y = @tf.tidy(() => {
      @tf.tensor([0, 1, 2, 1], dtype=I32).one_hot(3).cast(F32)
    })
    (x, y)
  }
  let dataset : @data.Dataset[(@tf.Tensor, @tf.Tensor)] = @data.generator(() => {
    let mut n = 0
    () => {
      n += 1
      if n > 5 {
        None
      } else {
        Some(elements())
      }
    }
  })
  let weights : Array[ClassWeights] = [{ 0: 1, 1: 2, 2: 3 }]
  let before = @tf.memory().num_tensors
  model.fit_dataset(
    dataset.prefetch(2),
    epochs=2,
    class_weights=weights,
    validation_dataset=dataset,
  )
  |> ignore
  assert_eq(@tf.memory().num_tensors, before)
  model.fit_dataset(dataset.repeat(), epochs=2, batches_per_epoch=3) |> ignore
  assert_eq(@tf.memory().num_tensors, before)
  model.evaluate_dataset(dataset, batches=2) |> ignore
  assert_eq(@tf.memory().num_tensors, before)
  // Errors in the middle of everything.
  let failed = try
    model.fit_dataset(dataset.prefetch(3), class_weights=weights, on_batch_end=(
      batch,
      _,
    ) => {
      guard batch < 2 else { raise Failure("stop") }
      true
    })
  catch {
    Failure(_) => true
    _ => false
  } noraise {
    _ => false
  }
  assert_true(failed)
  assert_eq(@tf.memory().num_tensors, before)
  let failed = try
    model.fit_dataset(dataset.prefetch(3), class_weights=[{ 0: 1 }])
  catch {
    @tf.TfError::InvalidArgument(_) => true
    _ => false
  } noraise {
    _ => false
  }
  assert_true(failed)
  assert_eq(@tf.memory().num_tensors, before)
}
