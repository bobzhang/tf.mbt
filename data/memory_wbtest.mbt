///|
/// A pipeline with tensors that uses everything.
fn pipeline(items : Array[@tf.Tensor]) -> Dataset[@tf.Tensor] raise {
  from_array(items)
  .repeat(count=3)
  .shuffle(4, seed=1)
  .skip(1)
  .map(x => x.add(@tf.scalar(1)).mul(x))
  .filter(x => x.data()[0] > 5)
  .map_async(x => x.neg(), max_concurrency=3)
  .prefetch(2)
  .batch(3, small_last_batch=false)
}

///|
/// This is in a white-box test, which runs on its own: other asynchronous tests would run
/// at the same time and create tensors too.
async test "pipelines dispose their tensors" {
  let items = Array::makei(8, i => @tf.tensor([i.to_double(), 1]))
  let before = @tf.memory().num_tensors
  let mut count = 0
  let mut shape = []
  pipeline(items).for_each(x => {
    count += 1
    shape = x.shape
  })
  assert_true(count > 1)
  assert_eq(shape, [3, 2])
  assert_eq(@tf.memory().num_tensors, before)
  // Also if they are not used to the end,
  pipeline(items).take(1).for_each(_ => ())
  assert_eq(@tf.memory().num_tensors, before)
  pipeline(items).iterate(stream => stream.next().unwrap().dispose())
  assert_eq(@tf.memory().num_tensors, before)
  // or fail, at the end or in the middle.
  for
    d in [
      pipeline(items).map(_ => (fail("stop") : @tf.Tensor)),
      pipeline(items).map(x => if x.data()[0] < -30 { fail("large") } else { x }),
      from_array(items)
      .map_async(
        x => if x.data()[0] == 4 { fail("four") } else { x.neg() },
        max_concurrency=3,
      )
      .batch(8),
      from_array(items)
      .map(x => if x.data()[0] == 4 { fail("four") } else { x.neg() })
      .prefetch(3)
      .batch(8),
    ] {
    try d.to_array() catch {
      _ => ()
    } noraise {
      _ => fail("expected an error")
    }
    assert_eq(@tf.memory().num_tensors, before)
  }
  // The items are still there.
  assert_eq(items[3].data(), [3, 1])
}
