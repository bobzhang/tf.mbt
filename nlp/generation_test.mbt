// The network that writes texts must do the same as `gpt2_backbone`, which knows nothing of
// caches and packed weights.

///|
const VOCABULARY : Int32 = 50

///|
fn network(
  layers~ : Int32 = 3,
  heads~ : Int32 = 4,
  features~ : Int32 = 24,
  positions~ : Int32 = 32,
) -> @layers.Model raise {
  let model = @nlp.gpt2_backbone(
    vocabulary_size=VOCABULARY,
    num_layers=layers,
    num_heads=heads,
    hidden_dim=features,
    intermediate_dim=4 * features + 3,
    max_sequence_length=positions,
  )
  // Larger weights than usual, so that tokens matter and the scores differ clearly.
  model.set_weights(
    model
    .weights()
    .mapi((i, w) => {
      let shape = w.variable.shape()
      let x = @tf.random_uniform(shape, min=-0.5, max=0.5, seed=i + 1)
      if w.name == "gamma" {
        x.add(1.0)
      } else {
        x
      }
    }),
  )
  model
}

///|
/// How likely each token is the next one, for every position, computed all at once.
fn all_scores(
  model : @layers.Model,
  tokens : Array[Int32],
) -> Array[Array[Double]] raise {
  let ids = @tf.tensor(tokens, shape=[1, tokens.length()], dtype=I32)
  let mask = @tf.ones(ids.shape, dtype=Bool)
  let table = model.layer("token_embedding").weights()[0].variable.value()
  let y = model.call([ids, mask])[0]
    .squeeze(axis=[0])
    .mat_mul(table, transpose_b=true)
  let data = y.data()
  Array::makei(tokens.length(), i => {
    data[i * VOCABULARY:(i + 1) * VOCABULARY].to_owned()
  })
}

///|
fn ids(tokens : Array[Int32]) -> @tf.Tensor raise {
  @tf.tensor(tokens, dtype=I32)
}

///|
fn check_scores(
  actual : @tf.Tensor,
  expected : Array[Double],
  tolerance : Double,
) -> Unit raise {
  let actual = actual.data()
  assert_eq(actual.length(), expected.length())
  for i, v in expected {
    if !((actual[i] - v).abs() <= tolerance * Double::max(1, v.abs())) {
      fail("score \{i} is \{actual[i]}, not \{v}")
    }
  }
}

///|
fn best(scores : Array[Double]) -> Int32 {
  let mut best = 0
  for i, v in scores {
    if v > scores[best] {
      best = i
    }
  }
  best
}

///|
test "the cache does not change the scores" {
  let model = network()
  let weights = @nlp.Gpt2Weights::from_backbone(model)
  let size = model
    .weights()
    .fold(init=0, (n, w) => n + w.variable.value().size())
  assert_eq(weights.size(), size)
  assert_eq(weights.byte_size(), 4 * size)
  assert_eq(weights.max_length(), 32)
  assert_eq(weights.vocabulary_size(), VOCABULARY)
  let tokens = Array::makei(32, i => (i * 17 + i * i) % VOCABULARY)
  let expected = all_scores(model, tokens)
  // The parts in which the text gets read
  for parts in [[1, 1, 1, 1, 1], [5, 1, 1, 3], [32], [2, 29, 1]] {
    let writer = @nlp.Gpt2Writer::new(weights)
    let mut n = 0
    for part in parts {
      let scores = writer.read(ids(tokens[n:n + part].to_owned()))
      n += part
      assert_eq(writer.length, n)
      check_scores(scores, expected[n - 1], 1.0e-3)
    }
    writer.dispose()
  }
  weights.dispose()
}

///|
test "the cache does not change the tokens" {
  for heads in [1, 4] {
    let model = network(heads~, layers=2)
    let weights = @nlp.Gpt2Weights::from_backbone(model)
    let writer = @nlp.Gpt2Writer::new(weights)
    // Computing everything again for each token
    let slow = [3, 1, 4]
    while slow.length() < 32 {
      let scores = all_scores(model, slow)
      slow.push(best(scores[slow.length() - 1]))
    }
    // With the cache, and without waiting for any token
    let fast = [ids([3, 1, 4])]
    while fast.length() < 30 {
      let scores = writer.read(fast[fast.length() - 1])
      fast.push(@nlp.choose_token(scores, temperature=0))
    }
    assert_eq(@tf.concat(fast).ints(), slow)
    writer.dispose()
    weights.dispose()
  }
}

///|
test "long prompts are read in parts" {
  let model = network(layers=2, positions=300)
  let weights = @nlp.Gpt2Weights::from_backbone(model)
  let writer = @nlp.Gpt2Writer::new(weights)
  let tokens = Array::makei(300, i => (i * i + 5 * i) % VOCABULARY)
  let expected = all_scores(model, tokens)
  for part in [(0, 270), (270, 299), (299, 300)] {
    let scores = writer.read(ids(tokens[part.0:part.1].to_owned()))
    assert_eq(writer.length, part.1)
    check_scores(scores, expected[part.1 - 1], 1.0e-3)
  }
  // Exactly as many as fit into some parts
  writer.rewind(0)
  let scores = writer.read(ids(tokens[:256].to_owned()))
  check_scores(scores, expected[255], 1.0e-3)
  writer.dispose()
  weights.dispose()
}

///|
test "going back in a text" {
  let model = network(layers=2)
  let weights = @nlp.Gpt2Weights::from_backbone(model)
  let writer = @nlp.Gpt2Writer::new(weights, capacity=10)
  writer.read(ids([1, 2, 3, 4, 5, 6, 7, 8])) |> ignore
  writer.rewind(3)
  let scores = writer.read(ids([9, 8]))
  check_scores(scores, all_scores(model, [1, 2, 3, 9, 8])[4], 1.0e-3)
  writer.rewind(0)
  let scores = writer.read(ids([7]))
  check_scores(scores, all_scores(model, [7])[0], 1.0e-3)
  writer.dispose()
  weights.dispose()
}

///|
test "packed weights" {
  let model = network(layers=2)
  let tokens = [3, 1, 4, 1, 5, 9, 2, 6]
  for bits in [(4, 8), (8, 8), (4, 4), (8, 32), (32, 4)] {
    let precision = @nlp.Precision::{
      bits: bits.0,
      token_bits: bits.1,
      group: 8,
    }
    let weights = @nlp.Gpt2Weights::from_backbone(model, precision~)
    // A model with the rounded weights has to give the same scores as the packed ones.
    let rounded = network(layers=2)
    let round = (x : @tf.Tensor, bits : Int32) => {
      if bits == 32 {
        x
      } else {
        @tf.PackedMatrix::new(x, bits~, group=8).unpack()
      }
    }
    let values = []
    for name, w in rounded.named_weights() {
      let x = w.variable.value()
      values.push(
        if name == "token_embedding/embeddings" {
          round(x, bits.1)
        } else if name.contains("/kernel") {
          // Dense layers have [inputs, outputs], attention [24, 4, 6] or [4, 6, 24].
          let inputs = if name.contains("dense") { x.shape[0] } else { 24 }
          round(x.reshape([inputs, -1]).transpose(), bits.0)
          .transpose()
          .reshape(x.shape)
        } else {
          x
        },
      )
    }
    rounded.set_weights(values)
    let expected = all_scores(rounded, tokens)
    let writer = @nlp.Gpt2Writer::new(weights)
    let first = writer.read(ids(tokens[:5].to_owned()))
    check_scores(first, expected[4], 1.0e-3)
    for i in 5..<8 {
      check_scores(writer.read(ids([tokens[i]])), expected[i], 1.0e-3)
    }
    assert_true(weights.byte_size() < weights.size() * 4)
    writer.dispose()
    weights.dispose()
  }
}

///|
test "choosing tokens" {
  let scores = @tf.tensor([1.0, 3, 2, -4, 2.9])
  let count = (temperature : Double, min_p : Double) => {
    let counts = Array::make(5, 0)
    for seed in 0..<400 {
      let id = @nlp.choose_token(scores, temperature~, min_p~, seed~)
      assert_eq(id.shape, [1])
      assert_eq(id.dtype, I32)
      counts[id.ints()[0]] += 1
    }
    counts
  }
  assert_eq(count(0, 0), [0, 400, 0, 0, 0])
  // The probabilities are 0.05, 0.4, 0.15, 0.0004 and 0.37.
  let counts = count(1, 0)
  assert_true(counts[1] > 120 && counts[1] < 200)
  assert_true(counts[4] > 110 && counts[4] < 190)
  assert_true(counts[2] > 30 && counts[2] < 90)
  assert_true(counts[0] > 5 && counts[0] < 45)
  assert_true(counts[3] < 5)
  let counts = count(1, 0.5)
  assert_eq(counts[0] + counts[2] + counts[3], 0)
  assert_true(counts[1] > 150 && counts[4] > 130)
  // A low temperature prefers what is likely, a high one does not care.
  assert_true(count(0.1, 0)[2] == 0)
  assert_true(count(100, 0)[3] > 40)
}

///|
test "discouraging recent tokens" {
  let scores = @tf.tensor([1.0, 3, 2, -4, 2.5])
  let recent = @tf.tensor([1, 3, 1, 1], dtype=I32)
  let changed = @nlp.discourage(scores, recent, penalty=0.5)
  assert_eq(changed.data(), [1, 1.5, 2, -4.5, 2.5])
  assert_eq(@nlp.choose_token(changed, temperature=0).ints(), [4])
  let same = @nlp.discourage(scores, recent, penalty=0)
  assert_eq(same.data(), scores.data())
}

///|
test "discouraging the same phrases" {
  let scores = @tf.zeros([6])
  let changed = (tokens : Array[Int32], length : Int32) => {
    @nlp.discourage_phrases(scores, ids(tokens), length~, penalty=2).data()
  }
  // After 1 2 came 3, 3 again, and 4.
  let text = [1, 2, 3, 1, 2, 3, 5, 2, 1, 2, 4, 1, 2]
  assert_eq(changed(text, 2), [0, 0, 0, -4, -2, 0])
  // After 2 alone, there was also 1.
  assert_eq(changed(text, 1), [0, -2, 0, -4, -2, 0])
  assert_eq(changed(text, 3), [0, 0, 0, 0, 0, 0])
  // Phrases may overlap.
  assert_eq(changed([5, 5, 5, 5], 2), [0, 0, 0, 0, 0, -4])
  // Texts that are too short to repeat anything
  assert_eq(changed([1, 2], 2), [0, 0, 0, 0, 0, 0])
  assert_eq(changed([1], 2), [0, 0, 0, 0, 0, 0])
}

///|
test "memory of the generator" {
  let model = network(layers=1)
  let before = @tf.memory().num_tensors
  let weights = @nlp.Gpt2Weights::from_backbone(model, precision={
    bits: 4,
    token_bits: 8,
    group: 32,
  })
  let writer = @nlp.Gpt2Writer::new(weights)
  let made = @tf.memory().num_tensors
  let token = ids([1])
  for _ in 0..<5 {
    writer.read(token).dispose()
  }
  token.dispose()
  assert_eq(@tf.memory().num_tensors, made)
  writer.dispose()
  weights.dispose()
  assert_eq(@tf.memory().num_tensors, before)
}

///|
test "wrong use of the generator" {
  let model = network(layers=1)
  let weights = @nlp.Gpt2Weights::from_backbone(model)
  let message = (f : () -> Unit raise) => {
    try f() catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  let writer = @nlp.Gpt2Writer::new(weights, capacity=4)
  inspect(
    message(() => writer.read(ids([1, 2, 3, 4, 5])) |> ignore),
    content="there is room for 4 tokens, but 5 are needed",
  )
  inspect(
    message(() => writer.read(@tf.ones([1, 2], dtype=I32)) |> ignore),
    content="expected a vector of tokens, but got [1,2]",
  )
  inspect(
    message(() => writer.rewind(1)),
    content="the text has 0 tokens, not 1",
  )
  inspect(
    message(() => @nlp.Gpt2Writer::new(weights, capacity=33) |> ignore),
    content="the network has 32 positions, which does not allow 33 tokens",
  )
  inspect(
    message(() => @nlp.discourage(ids([1, 2]), @tf.ones([1, 2])) |> ignore),
    content="the scores and the recent tokens must be vectors",
  )
  inspect(
    message(() => {
      @nlp.discourage_phrases(ids([1, 2]), ids([1]), length=0) |> ignore
    }),
    content="the scores and the tokens must be vectors, and length positive",
  )
}

///|
test "saving and loading what writes texts" {
  let model = network(layers=2)
  let vocabulary = Map([])
  for i in 0..<VOCABULARY {
    vocabulary[if i == 7 { "<|endoftext|>" } else { "t\{i}" }] = i
  }
  let tokenizer = @nlp.gpt2_tokenizer(vocabulary, ["a b", "Ġ ü"])
  for
    precision in (
      [
        { bits: 4, token_bits: 8, group: 16, },
        { bits: 32, token_bits: 4, group: 5, },
      ] : Array[@nlp.Precision]) {
    let weights = @nlp.Gpt2Weights::from_backbone(model, precision~)
    let saved = weights.to_artifacts(tokenizer)
    // As if it had been in files
    let json = @json.parse(saved.model_json().stringify())
    let before = @tf.memory().num_tensors
    let (copy, words) = @nlp.gpt2_from_artifacts(
      @io.ModelArtifacts::from_model_json(json, saved.weight_data),
    )
    assert_eq(copy.size(), weights.size())
    assert_eq(copy.byte_size(), weights.byte_size())
    assert_eq(saved.weight_data.length(), weights.byte_size())
    assert_eq(words.vocabulary, vocabulary)
    assert_eq(words.merges, tokenizer.merges)
    let scores = [weights, copy].map(w => {
      let writer = @nlp.Gpt2Writer::new(w)
      let scores = writer.read(ids([5, 4, 3])).data()
      writer.dispose()
      scores
    })
    assert_eq(scores[0], scores[1])
    copy.dispose()
    // The tokens and scores of both runs
    assert_eq(@tf.memory().num_tensors, before + 4)
    weights.dispose()
  }
}

///|
test "loading something else" {
  let message = (artifacts : @io.ModelArtifacts) => {
    try @nlp.gpt2_from_artifacts(artifacts) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  inspect(
    message(network().to_artifacts()),
    content="expected a model with the format gpt2-packed, not layers-model",
  )
}
