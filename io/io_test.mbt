///|
fn parse_specs(text : String) -> Array[@io.WeightSpec] raise {
  guard @json.parse(text) is Array(items) else { fail("not a list") }
  items.map(@io.WeightSpec::from_json)
}

///|
fn some_weights() -> Array[(String, @tf.Tensor)] raise {
  [
    ("floats", @tf.tensor([[1.5, -0.0], [3.0e-40, @double.infinity]])),
    ("flags", @tf.tensor([1.0, 0, 1], dtype=Bool)),
    ("ints", @tf.tensor([[-2147483648.0], [7]], dtype=I32)),
    ("texts", @tf.Tensor::from_buffer(Str(["", "grüße", "日本 𝒳"]), [3])),
    ("complex", @tf.complex(@tf.tensor([1.0, 2]), @tf.tensor([3.0, -4]))),
    ("empty", @tf.zeros([0, 2])),
  ]
}

///|
test "weights have the same bytes as those of tfjs" {
  let (data, specs) = @io.encode_weights(some_weights())
  assert_eq(@base64.encode(data), encoded_by_tfjs)
  let json = Json::array(specs.map(s => s.to_json()))
  assert_eq(json, @json.parse(specs_by_tfjs))
}

///|
async test "weights are encoded the same way asynchronously" {
  let (data, _) = @io.encode_weights_async(some_weights())
  assert_eq(@base64.encode(data), encoded_by_tfjs)
}

///|
test "weights encoded by tfjs are decoded" {
  let decoded = @io.decode_weights(
    @base64.decode(encoded_by_tfjs),
    parse_specs(specs_by_tfjs),
  )
  for pair in some_weights() {
    let (name, expected) = pair
    let x = decoded[name]
    assert_eq(x.shape, expected.shape)
    assert_eq(x.dtype.name(), expected.dtype.name())
    match (x.buffer(), expected.buffer()) {
      (Str(a), Str(b)) => assert_true(a == b)
      (F32(a), F32(b)) => assert_true(a == b)
      (I32(a), I32(b)) => assert_true(a == b)
      (Bool(a), Bool(b)) => assert_true(a == b)
      (Complex64(re, im), Complex64(re2, im2)) =>
        assert_true(re == re2 && im == im2)
      _ => fail("\{name} has the wrong type")
    }
  }
}

///|
test "quantized weights are decoded like in tfjs" {
  let decoded = @io.decode_weights(
    @base64.decode(quantized_data),
    parse_specs(quantized_specs),
  )
  for pair in quantized_values {
    let (name, expected) = pair
    for i, x in decoded[name].data() {
      let y = expected[i]
      assert_true(x == y || (x - y).abs() <= 1.0e-6 * y.abs())
    }
  }
}

///|
test "damaged weights are errors" {
  let specs = parse_specs(specs_by_tfjs)
  let data = @base64.decode(encoded_by_tfjs)
  for n in [0, 5, 20, data.length() - 1] {
    let part = Bytes::from_array(data.to_array()[:n])
    let failed = try {
      @io.decode_weights(part, specs) |> ignore
      false
    } catch {
      _ => true
    }
    assert_true(failed)
  }
}

///|
fn example() -> @io.ModelArtifacts raise {
  let (weight_data, weight_specs) = @io.encode_weights(some_weights())
  {
    format: "layers-model",
    topology: { "class_name": "Sequential", "config": { "layers": [] } },
    weight_specs,
    weight_data,
    extra: { "generatedBy": "test", "userDefinedMetadata": { "a": [1, 2] } },
  }
}

///|
fn assert_same(a : @io.ModelArtifacts, b : @io.ModelArtifacts) -> Unit raise {
  assert_eq(a.model_json(), b.model_json())
  assert_true(a.weight_data == b.weight_data)
}

///|
async test "a model is kept in memory" {
  let memory = @io.memory()
  memory.save(example())
  assert_same(memory.load(), example())
}

///|
async test "weights are read from several files next to the model" {
  let artifacts = example()
  guard artifacts.model_json() is Object(json) else { fail("not an object") }
  json["weightsManifest"] = [
    {
      "paths": ["./a.bin", "b.bin"],
      "weights": Json::array(artifacts.weight_specs.map(s => s.to_json())),
    },
  ]
  let data = artifacts.weight_data.to_array()
  let requested = []
  fn read(path : String) -> Bytes {
    requested.push(path)
    if path.contains("model.json") {
      @utf8.encode(Json::object(json).stringify())
    } else if path.contains("a.bin") {
      Bytes::from_array(data[:7])
    } else {
      Bytes::from_array(data[7:])
    }
  }

  let url = "https://example.com/dir/model.json?token=a/b"
  assert_same(@io.files_with(url, read=path => read(path)).load(), artifacts)
  assert_eq(requested, [
    url, "https://example.com/dir/a.bin?token=a/b", "https://example.com/dir/b.bin?token=a/b",
  ])
  requested.clear()
  @io.files_with("model.json", read=path => read(path), weights_prefix="other/").load()
  |> ignore
  assert_eq(requested, ["model.json", "other/a.bin", "other/b.bin"])
}
