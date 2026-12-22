///|
/// A small vocabulary, from the tests of tfjs.
fn airport() -> @nlp.BytePairTokenizer raise {
  @nlp.gpt2_tokenizer(
    {
      "!": 0,
      "air": 1,
      "Ġair": 2,
      "plane": 3,
      "Ġat": 4,
      "port": 5,
      "<|endoftext|>": 6,
    },
    [
      "Ġ a", "Ġ t", "Ġ i", "Ġ b", "a i", "p l", "n e", "Ġa t", "p o", "r t",
      "Ġt h", "ai r", "pl a", "po rt", "Ġai r", "Ġa i", "pla ne",
    ],
  )
}

///|
test "tokenizer" {
  let tokenizer = airport()
  assert_eq(tokenizer.encode("airplane at airport"), [1, 3, 4, 2, 5])
  assert_eq(tokenizer.decode([1, 3, 4, 2, 5, 99]), "airplane at airport")
  assert_eq(tokenizer.encode("air<|endoftext|><|endoftext|>!"), [1, 6, 6, 0])
  assert_eq(tokenizer.decode([1, 6, 0]), "air<|endoftext|>!")
  assert_eq(tokenizer.encode("fly"), [-1, -1, -1])
  assert_eq(tokenizer.token_to_id("Ġat"), Some(4))
  assert_eq(tokenizer.token_to_id("fly"), None)
  assert_eq(tokenizer.id_to_token(3), Some("plane"))
  assert_eq(tokenizer.vocabulary.length(), 7)
}

///|
test "tokenizer for tensors" {
  let tokenizer = @nlp.BytePairTokenizer::new(
    { "butter": 1, "fly": 2, "Ġ": 3 },
    ["b u", "t t", "e r", "bu tt", "butt er", "f l", "fl y"],
    sequence_length=2,
  )
  let texts = @tf.string_tensor(["butterfly", "butter", "butterflybutter"])
  let ids = tokenizer.tokenize(texts)
  assert_eq(ids.map(x => x.ints()), [[1, 2], [1, 0], [1, 2]])
  assert_eq(ids[0].dtype, I32)
  assert_eq(tokenizer.detokenize(ids).strings(), [
    "butterfly", "butter", "butterfly",
  ])
  let spaced = @nlp.BytePairTokenizer::new(
    tokenizer.vocabulary,
    tokenizer.merges,
    add_prefix_space=true,
  )
  assert_eq(spaced.encode("butterfly fly"), [3, 1, 2, 3, 2])
}

///|
test "the longest special token wins" {
  let tokenizer = @nlp.BytePairTokenizer::new(
    { "<a>": 0, "<a><b>": 1, "x": 2, "日": 3 },
    [],
    unsplittable_tokens=["<a>", "<a><b>", "日"],
  )
  assert_eq(tokenizer.encode("x<a><b><a>x日"), [2, 1, 0, 2, 3])
  assert_eq(tokenizer.decode([3, 2, 1]), "日x<a><b>")
}

///|
test "pack" {
  let (rows, mask) = @nlp.pack(
    [["a"], ["b", "c", "d", "e"], []],
    4,
    pad="_",
    start="<",
    end=">",
  )
  assert_eq(rows, [
    ["<", "a", ">", "_"],
    ["<", "b", "c", ">"],
    ["<", ">", "_", "_"],
  ])
  assert_eq(mask, [
    [true, true, true, false],
    [true, true, true, true],
    [true, true, false, false],
  ])
  let (rows, _) = @nlp.pack([[1, 2, 3], [4]], 2, pad=0)
  assert_eq(rows, [[1, 2], [4, 0]])
}

///|
test "gpt2 preprocessor" {
  let prepare = @nlp.Gpt2Preprocessor::new(airport(), sequence_length=8)
  let (ids, mask) = prepare.call(["airplane at airport", "!"])
  assert_eq(ids.shape, [2, 8])
  assert_eq(ids.ints(), [6, 1, 3, 4, 2, 5, 6, 0, 6, 0, 6, 0, 0, 0, 0, 0])
  assert_eq(mask.dtype, Bool)
  assert_eq(mask.ints(), [1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0])
  let (ids, _) = prepare.call(["airplane at airport"], sequence_length=4)
  assert_eq(ids.ints(), [6, 1, 3, 6])
  let plain = @nlp.Gpt2Preprocessor::new(
    airport(),
    sequence_length=6,
    add_start_token=false,
    add_end_token=false,
  )
  assert_eq(plain.call(["airplane at airport"]).0.ints(), [1, 3, 4, 2, 5, 0])
}

///|
fn small_gpt2() -> @layers.Model raise {
  @nlp.gpt2_backbone(
    vocabulary_size=11,
    num_layers=2,
    num_heads=2,
    hidden_dim=6,
    intermediate_dim=8,
    max_sequence_length=7,
  )
}

///|
/// The number of weights by the definition of the network.
fn gpt2_size(
  vocabulary : Int32,
  positions : Int32,
  layers : Int32,
  hidden : Int32,
  intermediate : Int32,
) -> Int32 {
  let attention = 4 * (hidden * hidden + hidden)
  let dense = 2 * hidden * intermediate + hidden + intermediate
  (vocabulary + positions) * hidden +
  layers * (attention + dense + 4 * hidden) +
  2 * hidden
}

///|
test "gpt2 backbone" {
  // The published size of the smallest model.
  assert_eq(gpt2_size(50257, 1024, 12, 768, 3072), 124439808)
  let model = small_gpt2()
  let size = model
    .weights()
    .fold(init=0, (n, w) => n + w.variable.value().size())
  assert_eq(size, gpt2_size(11, 7, 2, 6, 8))
  let ids = @tf.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], shape=[2, 5])
  let ones = @tf.ones([2, 5], dtype=Bool)
  let y = model.predict((ids, ones))
  assert_eq(y.shape, [2, 5, 6])
  let first = (y : @tf.Tensor) => y.narrow(1, start=0, end=3).data()
  // Later tokens do not matter, whether they are there or not.
  let other = @tf.tensor([1, 2, 3, 9, 9, 6, 7, 8, 0, 0], shape=[2, 5])
  let short = model.predict(
    (ids.narrow(1, start=0, end=3), ones.narrow(1, start=0, end=3)),
  )
  let close = (a : Array[Double], b : Array[Double]) => {
    a.length() == b.length() &&
    a.mapi((i, x) => (x - b[i]).abs() < 1.0e-5).all(ok => ok)
  }
  assert_true(close(first(model.predict((other, ones))), first(y)))
  assert_true(close(short.data(), first(y)))
  // It can be saved and loaded.
  let copy = @layers.model_from_json(model.to_json())
  copy.set_weights(model.weights().map(w => w.variable.value()))
  assert_true(close(copy.predict((ids, ones)).data(), y.data()))
}

///|
/// How much of the loss is left after training a new model.
fn gpt2_training() -> Double raise {
  let backbone = small_gpt2()
  let (ids, mask) = (
    @layers.input([4], dtype=I32),
    @layers.input([4], dtype=Bool),
  )
  let x = backbone.as_layer().apply_all([ids, mask])
  let y = @layers.dense(11, activation=Softmax).apply(x)
  let model = @layers.model([ids, mask], [y])
  model.compile(optimizer=@tf.adam(learning_rate=0.03), loss=[
    SparseCategoricalCrossentropy,
  ])
  // Each token predicts the next one.
  let tokens = @tf.tensor([1, 2, 3, 4, 5, 6, 7, 8], shape=[2, 4])
  let next = @tf.tensor([2.0, 3, 4, 5, 6, 7, 8, 9], shape=[2, 4, 1])
  let inputs = (tokens, @tf.ones([2, 4], dtype=Bool))
  let history = model.fit(inputs, next, epochs=100, shuffle=false)
  history.values["loss"][99] / history.values["loss"][0]
}

///|
test "gpt2 learns" {
  // Weights and dropout are random, and about 1 in 80 of these tiny models gets stuck.
  let mut left = 1.0
  for _ in 0..<3 {
    left = gpt2_training()
    if left < 0.3 {
      break
    }
  }
  assert_true(left < 0.3)
}

///|
test "wrong options" {
  let message = (f : () -> Unit raise) => {
    try f() catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  inspect(
    message(() => @nlp.gpt2_tokenizer({ "a": 1 }, []) |> ignore),
    content=(
      #|Cannot find token '<|endoftext|>' in the provided 'vocabulary'
    ),
  )
  inspect(
    message(() => {
      @nlp.Gpt2Preprocessor::new(@nlp.BytePairTokenizer::new({ "a": 1 }, []))
      |> ignore
    }),
    content=(
      #|Cannot find token '<|endoftext|>' in the provided 'vocabulary'
    ),
  )
  inspect(
    message(() => @nlp.pack([[1]], 0, pad=0) |> ignore),
    content=(
      #|length must be positive, but got 0
    ),
  )
}
