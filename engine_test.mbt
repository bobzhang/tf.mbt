///|
/// How many tensors `f` leaves behind, apart from its result.
fn[T : @tf.TensorContainer] leaked(f : () -> T raise) -> Int32 raise {
  let before = @tf.memory().num_tensors
  let result = f()
  @tf.dispose(result)
  @tf.memory().num_tensors - before
}

///|
test "operations free their intermediate tensors" {
  let x = u([4, 4], 1)
  let ints = i([4, 4], 4, 2)
  let v = u([8], 1)
  let img = u([2, 4, 4, 3], 1)
  let one = @tf.ones([4, 4])
  let w = u([2, 2, 3, 1], 1)
  let id = @tf.tensor([1, 0])
  let ops : Array[(String, () -> @tf.Tensor raise)] = [
    ("add", () => x.add(1.0)),
    ("mixed types", () => ints.mul(1.5)),
    ("compare", () => ints.greater(2.0)),
    ("exp of ints", () => ints.exp()),
    ("div_no_nan", () => x.div_no_nan(one)),
    ("where", () => x.greater(0.0).where_(x, 0.0)),
    ("mean", () => ints.mean(axis=[0])),
    ("norm", () => x.norm()),
    ("log_sum_exp", () => x.log_sum_exp()),
    ("reshape", () => x.reshape([4, 4])),
    ("slice", () => x.slice([0, 0], [4, 4])),
    ("cast", () => x.cast(F32)),
    ("concat", () => @tf.concat([x])),
    ("stack", () => @tf.stack([x, one])),
    ("mirror_pad", () => x.mirror_pad([(1, 1), (0, 0)])),
    ("strided_slice", () => x.strided_slice([0, 0], [4, 4], strides=[2, 1])),
    ("einsum", () => @tf.einsum("ij,jk->ik", [x, one])),
    ("dot", () => x.dot(x)),
    ("one_hot", () => ints.one_hot(4)),
    ("softmax", () => x.softmax(axis=0)),
    ("dropout", () => x.dropout(0.5)),
    ("conv2d", () => img.conv2d(w)),
    ("max_pool", () => img.max_pool([2])),
    ("batch_norm", () => x.batch_norm(one, one)),
    ("huber", () => @tf.huber_loss(x, one)),
    ("log_loss", () => @tf.log_loss(one, one)),
    (
      "softmax_cross_entropy",
      () => @tf.softmax_cross_entropy(one, x, label_smoothing=0.1),
    ),
    ("resize", () => img.resize_bilinear((2, 2))),
    ("grayscale", () => img.rgb_to_grayscale()),
    ("irfft", () => v.rfft().irfft()),
    ("stft", () => v.stft(4, 2)),
    ("gather", () => x.gather(id)),
    ("predicate", () => ints.equal(1).any()),
    ("grad", () => @tf.grad(x => x.square().mean())(x)),
    ("grad of matmul", () => @tf.grad(x => x.mat_mul(one).exp())(x)),
  ]
  for op in ops {
    let (name, f) = op
    let expected = match name {
      // These expressions consist of several operations.
      "where" | "irfft" | "predicate" => 1
      _ => 0
    }
    let n = @tf.tidy(() => leaked(f))
    if n != expected {
      fail("\{name} leaks \{n} tensors, expected \{expected}")
    }
  }
  assert_eq(leaked(() => x.qr()), 0)
  assert_eq(leaked(() => x.moments()), 0)
  assert_eq(leaked(() => x.unstack()), 0)
}

///|
test "tidy" {
  let before = @tf.memory()
  let y = @tf.tidy(() => {
    let a = t([1, 2, 3])
    let b = a.square()
    b.add(1.0)
  })
  assert_eq(@tf.memory().num_tensors, before.num_tensors + 1)
  check_close(y, [2, 5, 10])
  y.dispose()
  assert_eq(@tf.memory().num_tensors, before.num_tensors)
  assert_eq(@tf.memory().num_bytes, before.num_bytes)
  // Nested scopes hand their result to the outer one, `keep` escapes all of them.
  let kept = []
  @tf.tidy(() => {
    let inner = @tf.tidy(() => t([1]))
    assert_false(inner.is_disposed())
    kept.push(t([7]).keep())
  })
  assert_eq(@tf.memory().num_tensors, before.num_tensors + 1)
  check_close(kept[0], [7])
  kept[0].dispose()
  // Errors end the scope as well.
  let r = Ok(@tf.tidy(() => t([1, 2]).add(t([1, 2, 3])))) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::ShapeMismatch(_)))
  assert_eq(@tf.memory().num_tensors, before.num_tensors)
}

///|
test "disposed tensors" {
  let x = t([1, 2])
  let view = x.reshape([2, 1])
  x.dispose()
  x.dispose()
  assert_true(x.is_disposed())
  // Views share the data, which lives as long as any of them.
  check_close(view, [1, 2])
  let r = Ok(x.add(1.0)) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::Disposed(_)))
}

///|
test "variables" {
  let v = @tf.variable(t([1, 2]), name="v")
  let old = v.value().square()
  v.assign(v.value().add(1.0))
  check_close(v.value(), [2, 3])
  check_close(old, [1, 4])
  let r = Ok(@tf.variable(t([1]), name="v")) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::InvalidArgument(_)))
  let r = Ok(v.assign(t([1]))) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::ShapeMismatch(_)))
  // Assigning in a scope must not lose the new value.
  @tf.tidy(() => v.assign(t([5, 6])))
  check_close(v.value(), [5, 6])
  v.dispose()
  let again = @tf.variable(t([1]), name="v")
  again.dispose()
}

///|
test "invalid arguments" {
  let x = u([2, 3], 1)
  let fails : Array[(String, () -> @tf.Tensor raise @tf.TfError)] = [
    ("broadcast", () => x.add(u([2], 1))),
    ("mat_mul", () => x.mat_mul(x)),
    ("reshape", () => x.reshape([4])),
    ("slice", () => x.slice([1, 0], [2, 3])),
    ("concat", () => @tf.concat([x, u([2, 2], 1)], axis=0)),
    ("axis", () => x.sum(axis=[2])),
    ("transpose", () => x.transpose(perm=[0, 0])),
    ("tensor", () => @tf.tensor([1.0, 2.0], shape=[3])),
    ("ragged", () => @tf.tensor([[1.0], [1.0, 2.0]])),
    ("conv2d", () => u([1, 4, 4, 1], 1).conv2d(u([2, 2, 2, 1], 1))),
    ("window", () => u([1, 2, 2, 1], 1).max_pool([3])),
    ("dropout", () => x.dropout(1)),
    ("gather", () => x.gather(@tf.tensor([5]))),
    ("einsum", () => @tf.einsum("ij,jk->ik", [x])),
  ]
  for case in fails {
    let (name, f) = case
    let failed = try {
      f() |> ignore
      false
    } catch {
      _ => true
    }
    if !failed {
      fail("\{name} should have failed")
    }
  }
}

///|
test "show" {
  inspect(
    @tf.tensor([[1.5, 2.0], [3.0, 4.0]]),
    content=(
      #|Tensor(float32, [2,2]
      #|    [[1.5, 2],
      #|     [3, 4]])
    ),
  )
  inspect(
    @tf.tensor([1, 2]).equal(1),
    content=(
      #|Tensor(bool, [2]
      #|    [true, false])
    ),
  )
}

///|
test "profile" {
  let (_, records) = @tf.profile(() => t([1, 2]).square().sum())
  assert_true(records.length() >= 2)
}

///|
test "batched matrix products broadcast" {
  // tfjs returns a tensor with too few values here.
  let a = u([2, 1, 2, 3], 1)
  let b = u([1, 3, 3, 4], 2)
  let y = a.mat_mul(b)
  assert_eq(y.shape, [2, 3, 2, 4])
  for k in 0..<2 {
    for l in 0..<3 {
      let expected = a
        .slice([k], [1])
        .reshape([2, 3])
        .mat_mul(b.slice([0, l], [1, 1]).reshape([3, 4]))
      check_close(y.slice([k, l], [1, 1]), expected.data())
    }
  }
}

///|
test "transform handles every image of a batch" {
  // tfjs stops after the first one.
  let x = u([2, 4, 4, 1], 1)
  let shift = @tf.tensor([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
  let y = x.transform(shift, fill_value=9)
  for b in 0..<2 {
    let expected = x.slice([b], [1]).transform(shift, fill_value=9)
    check_close(y.slice([b], [1]), expected.data())
  }
  // Every pixel comes from its right neighbor.
  let expected = x
    .slice([1, 0, 1], [1, 4, 3])
    .pad([(0, 0), (0, 0), (0, 1), (0, 0)], value=9)
  check_close(y.slice([1], [1]), expected.data())
}

///|
test "empty tensors can be cut out and joined" {
  let x = @tf.range(0, 12).reshape([2, 3, 2])
  let none = x.narrow(1, start=0, end=0)
  assert_eq(none.shape, [2, 0, 2])
  assert_eq(none.data(), [])
  let y = @tf.concat([none, x, x.narrow(1, start=3, end=3)], axis=1)
  assert_eq(y.shape, x.shape)
  assert_eq(y.data(), x.data())
  // The result does not depend on the parts anymore.
  let z = @tf.concat([none, x], axis=1)
  let copy = z.clone()
  z.dispose()
  assert_eq(copy.data(), x.data())
  assert_eq(@tf.concat([none, none], axis=1).shape, [2, 0, 2])
  let df = @tf.grad(x => {
    let parts = [x.narrow(1, start=0, end=0), x, x.narrow(1, start=1, end=2)]
    @tf.concat(parts, axis=1).square().sum()
  })
  assert_eq(df(x).data(), [0, 2, 8, 12, 8, 10, 12, 14, 32, 36, 20, 22])
}
