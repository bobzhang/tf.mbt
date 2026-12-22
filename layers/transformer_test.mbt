///|
/// The model after saving and loading it computes the same.
fn check_round_trip(
  model : @layers.Model,
  xs : Array[@tf.Tensor],
) -> Json raise {
  let json = model.to_json()
  let copy = @layers.model_from_json(json)
  copy.set_weights(model.weights().map(w => w.variable.value()))
  assert_eq(
    copy.named_weights().keys().collect(),
    model.named_weights().keys().collect(),
  )
  let (a, b) = (model.predict_all(xs), copy.predict_all(xs))
  assert_eq(a.length(), b.length())
  for i, x in a {
    check_close(b[i], x.data(), tolerance=0)
  }
  json
}

///|
test "attention in a model" {
  let ids = @layers.input([4], name="ids", dtype=I32)
  let mask = @layers.input([4, 3], name="mask")
  let x = @layers.embedding(5, 6, mask_zero=true).named("words").apply(ids)
  let value = @layers.input([3, 6], name="value")
  let attention = @layers.multi_head_attention(
    2,
    3,
    dropout=0.2,
    attention_mask=true,
    return_attention_scores=true,
  ).named("attention")
  let outputs = attention.apply_multi([x, value, mask])
  assert_eq(outputs.map(s => s.shape), [[-1, 4, 6], [-1, 2, 4, 3]])
  let own = @layers.multi_head_attention(2, 3, use_causal_mask=true).named(
    "own",
  )
  let y = own.apply_all([outputs[0], outputs[0]])
  let model = @layers.model([ids, value, mask], [y, outputs[1]], name="m")
  let ids = @tf.tensor([1, 2, 0, 3, 4, 0, 0, 0], shape=[2, 4])
  let json = check_round_trip(model, [
    ids,
    u([2, 3, 6], 1),
    i([2, 4, 3], 2, 2).cast(F32),
  ])
  guard json
    is {
      "config": {
        "layers": Array(
          [.., { "inbound_nodes": first, .. }, { "inbound_nodes": second, .. }],
        ),
        ..
      },
      ..
    } else {
    fail("unexpected \{json.stringify()}")
  }
  // As in the files of Keras.
  @json.json_inspect(first, content=[
    [
      [
        "words",
        0,
        0,
        {
          "return_attention_scores": true,
          "value": ["value", 0, 0],
          "attention_mask": ["mask", 0, 0],
        },
      ],
    ],
  ])
  @json.json_inspect(second, content=[
    [
      [
        "attention",
        0,
        0,
        { "use_causal_mask": true, "value": ["attention", 0, 0] },
      ],
    ],
  ])
  debug_inspect(
    model.named_weights().keys().collect()[:5],
    content=(
      #|<ArrayView:
      #|  [
      #|    "words/embeddings",
      #|    "attention/query/kernel",
      #|    "attention/query/bias",
      #|    "attention/key/kernel",
      #|    "attention/key/bias",
      #|  ]>
    ),
  )
}

///|
test "masks of the inputs of attention" {
  let attention = @layers.multi_head_attention(2, 3)
  let (x, y) = (u([1, 4, 6], 1), u([1, 5, 6], 2))
  let mask = @tf.tensor([true, true, false, true, false], shape=[1, 5])
  let masked = attention.call_multi([x, y], masks=[None, Some(mask)])[0]
  let short = attention.call([x, y.gather(@tf.tensor([0, 1, 3]), axis=1)])
  check_close(masked, short.data())
}

///|
test "transformer in a model" {
  let x = @layers.input([4, 6])
  let padding = @layers.input([4])
  let decoder = @layers.TransformerDecoder::new(
    8,
    2,
    activation=Gelu,
    dropout=0.1,
    normalize_first=true,
    padding_mask=true,
    kernel_initializer=@layers.random_normal(std_dev=0.02),
  )
  let positions = @layers.position_embedding(7).apply(x)
  let y = @layers.add().apply_all([x, positions])
  let y = decoder.layer.apply_all([y, padding])
  let y = @layers.dense(2).apply(y)
  let model = @layers.model([x, padding], [y])
  check_round_trip(model, [u([3, 4, 6], 1), i([3, 4], 2, 2).cast(F32)])
  |> ignore
  model.compile(optimizer=@tf.adam(learning_rate=0.01), loss=[MeanSquaredError])
  let before = @tf.memory().num_tensors
  let inputs = (u([8, 4, 6], 1), @tf.ones([8, 4]))
  let target = u([8, 4, 2], 2)
  let history = model.fit(inputs, target, epochs=40, shuffle=false)
  let losses = history.values["loss"]
  // The weights are random. Usually 0.3 remains, and once in 150 runs more than 0.5.
  assert_true(losses[39] < 0.7 * losses[0])
  // Two accumulators for each weight, and the three tensors made here.
  assert_eq(
    @tf.memory().num_tensors - before,
    2 * model.trainable_weights().length() + 3,
  )
}

///|
test "positions do not see later ones" {
  let layer = @layers.TransformerDecoder::new(8, 2).layer
  let x = u([1, 4, 6], 1)
  let y = layer.call([x])
  let changed = @tf.concat(
    [x.narrow(1, start=0, end=2), u([1, 2, 6], 5)],
    axis=1,
  )
  let z = layer.call([changed])
  check_close(z.narrow(1, start=0, end=2), y.narrow(1, start=0, end=2).data())
}

///|
test "einsum_dense with an ellipsis" {
  let x = u([2, 3, 4, 5], 1)
  let dense = (equation, shape, bias) => {
    @layers.einsum_dense(
      equation,
      shape,
      bias_axes=bias,
      kernel_initializer=g(1),
      bias_initializer=g(2),
    )
  }
  let a = dense("...ab,bcd->...acd", [-1, 2, 3], "cd")
  let b = dense("xyab,bcd->xyacd", [3, -1, 2, 3], "cd")
  check_close(a.call([x]), b.call([x]).data(), tolerance=0)
  let a = dense("ab...,bcd->acd...", [2, 3], "cd")
  assert_eq(a.call([x]).shape, [2, 2, 3, 4, 5])
  assert_eq(a.weight("bias").shape, [2, 3, 1, 1])
  let model = @layers.sequential(
    [dense("...a,ab->...b", [7], "b"), dense("...a,ab->...b", [2], "b")],
    input_shape=[3, 4],
  )
  check_round_trip(model, [u([2, 3, 4], 1)]) |> ignore
}

///|
test "wrong einsum_dense" {
  let message = (equation, output, bias, input) => {
    let layer = @layers.einsum_dense(equation, output, bias_axes=bias)
    try layer.call([u(input, 1)]) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error for \{equation}")
    }
  }
  inspect(
    message("ab->b", [1], "b", [2, 3]),
    content=(
      #|Invalid einsum equation 'ab->b'. Equations must be in the form [X],[Y]->[Z], ...[X],[Y]->...[Z], or [X]...,[Y]->[Z]....
    ),
  )
  inspect(
    message("ab,bc->ad", [1], "d", [2, 3]),
    content=(
      #|Dimension 'd' was specified in the output 'ad' but has no corresponding dimension in the input spec 'ab' or weight spec 'bc'
    ),
  )
  inspect(
    message("ab,bcd->ac", [1], "c", [2, 3]),
    content=(
      #|Weight dimension 'd' did not have a match in either the input spec 'ab' or the output spec 'ac'. For this layer, the weight must be fully specified.
    ),
  )
  inspect(
    message("ab,bc->ac", [1], "b", [2, 3]),
    content=(
      #|Bias dimension 'b' was requested, but is not part of the output spec 'ac'
    ),
  )
  inspect(
    message("abc,bd->abd", [5, 1], "d", [2, 3, 4]),
    content=(
      #|Input shape and output shape do not match at shared dimension 'b'. Input shape is 3, and output shape is 5.
    ),
  )
  inspect(
    message("ab,bc->ac", [1], "c", [2, 3, 4]),
    content=(
      #|the input [2,3,4] does not fit 'ab' in the equation
    ),
  )
  inspect(
    message("ab,bc->ac", [1, 2], "c", [2, 3]),
    content=(
      #|output_shape [1,2] does not fit 'ac' in the equation
    ),
  )
}

///|
test "wrong attention" {
  let layer = @layers.multi_head_attention(2, 3).named("attention")
  let message = (inputs : Array[Array[Int32]]) => {
    try layer.call(inputs.map(s => u(s, 1))) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  inspect(
    message([[1, 2, 3]]),
    content=(
      #|multi_head_attention expects a query, a value, optionally a key, but got 1 input(s)
    ),
  )
  inspect(
    message([[1, 2, 3], [1, 2]]),
    content=(
      #|Layer attention: query, value and key must have the same rank, which is at least 3. Got [1,2,3], [1,2] and [1,2]
    ),
  )
  inspect(
    message([[1, 2, 3], [1, 2, 3], [1, 4, 3]]),
    content=(
      #|All dimensions of 'value' and 'key', except the last one, must be equal. Received [1,2,3] and [1,4,3]
    ),
  )
  let block = @layers.TransformerDecoder::new(8, 2)
  let cache = block.cache(1, 3, 4)
  inspect(
    try block.step(u([1, 2, 4], 1), cache, 2) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    },
    content=(
      #|the cache has 3 positions, but 4 are needed
    ),
  )
}

///|
test "preprocessing in a model" {
  let model = @layers.sequential(
    [
      @layers.random_height((0.5, 0.5), seed=1),
      @layers.random_width((-0.5, 0), interpolation=Nearest),
      @layers.center_crop(5, 6),
      @layers.resizing(4, 4, align_corners=false),
      @layers.resizing(3, 2, interpolation=Nearest),
      @layers.flatten(),
    ],
    input_shape=[8, 8, 1],
  )
  check_round_trip(model, [u([2, 8, 8, 1], 1)]) |> ignore
  // Images have a random size only while training.
  let layer = @layers.random_height((0.5, 0.5))
  let x = u([2, 8, 8, 1], 1)
  assert_eq(layer.call([x]).shape, [2, 8, 8, 1])
  assert_eq(layer.call([x], training=true).shape, [2, 12, 8, 1])
  let (a, b) = (@layers.input([3]), @layers.input([3]))
  let y = @layers.category_encoding(4, output_mode=Count).apply_all([a, b])
  let model = @layers.model([a, b], [y])
  check_round_trip(model, [i([2, 3], 4, 1).cast(F32), u([2, 3], 1)]) |> ignore
}
