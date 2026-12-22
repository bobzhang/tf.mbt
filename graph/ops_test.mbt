// What tfjs can't run, or runs differently from TensorFlow, and how models behave.

///|
/// Writes graphs in the format of the converter.
priv struct Graph {
  nodes : Array[Json]
  functions : Array[Json]
}

///|
fn Graph::new() -> Graph {
  { nodes: [], functions: [], }
}

///|
fn node(
  name : String,
  op : String,
  inputs : Array[String],
  attrs : Map[String, Json],
) -> Json {
  { "name": name, "op": op, "input": inputs, "attr": attrs }
}

///|
fn Graph::op(
  self : Graph,
  op : String,
  inputs : Array[String],
  attrs~ : Map[String, Json] = Map([]),
  name? : String,
) -> String {
  let name = name.unwrap_or("\{op}_\{self.nodes.length()}")
  self.nodes.push(node(name, op, inputs, attrs))
  name
}

///|
fn Graph::input(self : Graph, name : String) -> String {
  self.op("Placeholder", [], name~)
}

///|
fn Graph::function(
  self : Graph,
  name : String,
  args : Array[String],
  nodes : Array[Json],
  results : Array[String],
) -> Unit {
  let ret : Map[String, Json] = Map([])
  for i, r in results {
    ret["r\{i}"] = Json::string(r)
  }
  self.functions.push({
    "signature": {
      "name": name,
      "inputArg": args.map(a => ({ "name": a, "type": "DT_FLOAT" } : Json)),
      "outputArg": results.mapi((i, _) => ({ "name": "r\{i}" } : Json)),
    },
    "nodeDef": nodes,
    "ret": ret,
  })
}

///|
fn Graph::model(
  self : Graph,
  weights~ : Map[String, @tf.Tensor] = Map([]),
  extra~ : Map[String, Json] = Map([]),
  custom_ops~ : Map[String, @graph.CustomOp] = Map([]),
) -> @graph.GraphModel raise {
  let (weight_data, weight_specs) = @io.encode_weights(weights.to_array())
  @graph.GraphModel::from_artifacts(
    {
      format: "graph-model",
      topology: {
        "node": self.nodes,
        "library": { "function": self.functions },
      },
      weight_specs,
      weight_data,
      extra,
    },
    custom_ops~,
  )
}

///|
/// Runs a graph with inputs `a`, `b`, and so on.
fn Graph::run(
  self : Graph,
  inputs : Array[@tf.Tensor],
  outputs : Array[String],
) -> Array[@tf.Tensor] raise {
  let feeds : Map[String, @tf.Tensor] = Map([])
  for i, x in inputs {
    let name = (97 + i).unsafe_to_char().to_string()
    self.input(name) |> ignore
    feeds[name] = x
  }
  self.model().execute(feeds, outputs~)
}

///|
fn run_op(
  op : String,
  inputs : Array[@tf.Tensor],
  attrs~ : Map[String, Json] = Map([]),
  outputs~ : Int32 = 1,
) -> Array[@tf.Tensor] raise {
  let g = Graph::new()
  let names = inputs.mapi((i, _) => (97 + i).unsafe_to_char().to_string())
  let y = g.op(op, names, attrs~)
  g.run(inputs, Array::makei(outputs, i => "\{y}:\{i}"))
}

///|
fn type_of(name : String) -> Json {
  { "type": name }
}

///|
fn ints(values : Array[Int32], shape? : Array[Int32]) -> @tf.Tensor raise {
  @tf.tensor(values, shape=shape.unwrap_or([values.length()]))
}

///|
fn check(
  x : @tf.Tensor,
  shape : Array[Int32],
  numbers : Array[Double],
) -> Unit raise {
  Value::check({ dtype: x.dtype, shape, numbers, texts: [], }, x)
}

///|
fn message(f : () -> Unit raise) -> String {
  try f() catch {
    e => "\{e}"
  } noraise {
    _ => "no error"
  }
}

///|
fn expect_error(f : () -> Unit raise, text : String) -> Unit raise {
  let actual = message(f)
  guard actual.contains(text) else {
    fail("expected an error with \"\{text}\", but got: \{actual}")
  }
}

///|
test "both limits of a band" {
  let x = @tf.tensor([1.0, 2, 3, 4, 5, 6, 7, 8, 9], shape=[3, 3])
  // tfjs uses the lower limit for both.
  check(
    run_op("MatrixBandPart", [x, ints([1], shape=[]), ints([-1], shape=[])])[0],
    [3, 3],
    [1, 2, 3, 4, 5, 6, 0, 8, 9],
  )
}

///|
test "bits" {
  check(run_op("BitwiseAnd", [ints([12, 7]), ints([10, 3])])[0], [2], [8, 3])
}

///|
test "shapes that are partly known" {
  let x = @tf.ones([2, 6])
  check(run_op("EnsureShape", [x, ints([-1, 6])])[0], [2, 6], [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  ])
  expect_error(
    () => run_op("EnsureShape", [x, ints([-1, 5])]) |> ignore,
    "[-1,5]",
  )
}

///|
test "ragged tensors" {
  let range = run_op(
    "RaggedRange",
    [ints([0, 5, 8]), ints([8, 7, 8]), ints([2, 1, 1])],
    outputs=2,
  )
  check(range[0], [4], [0, 4, 6, 6])
  check(range[1], [6], [0, 2, 4, 6, 5, 6])
  let partitions : Json = {
    "list": { "s": ["RklSU1RfRElNX1NJWkU=", "VkFMVUVfUk9XSURT"] },
  }
  let dense = run_op(
    "RaggedTensorToTensor",
    [
      ints([4, 4]),
      @tf.tensor([1.0, 2, 3, 4, 5, 6, 7, 8, 9]),
      @tf.scalar(1.5),
      ints([4], shape=[]),
      ints([0, 0, 0, 2, 2, 2, 2, 3, 3]),
    ],
    attrs={ "row_partition_types": partitions },
  )
  check(dense[0], [4, 4], [
    1, 2, 3, 1.5, 1.5, 1.5, 1.5, 1.5, 4, 5, 6, 7, 8, 9, 1.5, 1.5,
  ])
  // Rows [[1, 2], []], [[3]]
  let gathered = run_op(
    "RaggedGather",
    [ints([0, 2, 3]), ints([0, 2, 2, 3]), @tf.tensor([1.0, 2, 3]), ints([1, 0])],
    outputs=3,
  )
  check(gathered[0], [3], [0, 1, 3])
  check(gathered[1], [4], [0, 1, 3, 3])
  check(gathered[2], [3], [3, 1, 2])
}

///|
let float_list : Map[String, Json] = { "element_dtype": type_of("DT_FLOAT") }

///|
test "lists of tensors" {
  let g = Graph::new()
  // a: values, b: element shape, c: lengths, d: a number
  let list = g.op("TensorListSplit", ["a", "b", "c"], attrs=float_list)
  let joined = g.op("TensorListConcatV2", [list, "b"], attrs=float_list)
  let popped = g.op("TensorListPopBack", [list, "b"], attrs=float_list)
  let rest = g.op("TensorListConcat", [popped], attrs=float_list)
  let longer = g.op("TensorListResize", [popped, "d"])
  let length = g.op("TensorListLength", [longer])
  // Changing a list does not affect others.
  let again = g.op("TensorListLength", [list])
  let x = @tf.tensor([1.0, 2, 3, 4, 5, 6], shape=[3, 2])
  let r = g.run([x, ints([-1, 2]), ints([1, 2]), ints([4], shape=[])], [
    joined,
    "\{joined}:1",
    "\{popped}:1",
    rest,
    length,
    again,
  ])
  check(r[0], [3, 2], [1, 2, 3, 4, 5, 6])
  check(r[1], [2], [1, 2])
  check(r[2], [2, 2], [3, 4, 5, 6])
  check(r[3], [1, 2], [1, 2])
  check(r[4], [], [4])
  check(r[5], [], [2])
}

///|
test "elements of a list that were not set are zeros" {
  let g = Graph::new()
  let list = g.op("TensorListReserve", ["a", "b"], attrs=float_list)
  let one = g.op("TensorListSetItem", [list, "c", "d"], attrs=float_list)
  let all = g.op("TensorListStack", [one, "a"], attrs=float_list)
  let r = g.run(
    [ints([2]), ints([3], shape=[]), ints([1], shape=[]), @tf.tensor([5.0, 6])],
    [all],
  )
  check(r[0], [3, 2], [0, 0, 5, 6, 0, 0])
}

///|
test "arrays of tensors" {
  let attrs : Map[String, Json] = {
    "dtype": type_of("DT_FLOAT"),
    "clear_after_read": { "b": false },
    "dynamic_size": { "b": true },
  }
  let g = Graph::new()
  let array = g.op("TensorArrayV3", ["a"], attrs~)
  let first = g.op("TensorArrayWriteV3", [array, "b", "c", "\{array}:1"])
  let second = g.op("TensorArrayWriteV3", [array, "a", "c", first])
  let size = g.op("TensorArraySizeV3", [array, second])
  let item = g.op("TensorArrayReadV3", [array, "a", second])
  let r = g.run(
    [ints([1], shape=[]), ints([0], shape=[]), @tf.tensor([3.0, 4])],
    [size, item],
  )
  check(r[0], [], [2])
  check(r[1], [2], [3, 4])
  // Writing the same element twice is an error.
  let g = Graph::new()
  let array = g.op("TensorArrayV3", ["a"], attrs~)
  let first = g.op("TensorArrayWriteV3", [array, "b", "c", "\{array}:1"])
  let second = g.op("TensorArrayWriteV3", [array, "b", "c", first])
  expect_error(
    () => {
      g.run([ints([1], shape=[]), ints([0], shape=[]), @tf.tensor([3.0, 4])], [
        second,
      ])
      |> ignore
    },
    "already been written",
  )
}

///|
test "a loop that fills a list" {
  let g = Graph::new()
  let cond : Array[Json] = [node("less", "Less", ["i", "n"], Map([]))]
  let body : Array[Json] = [
    node("next", "AddV2", ["i", "step"], Map([])),
    node("cast", "Cast", ["i"], { "DstT": type_of("DT_FLOAT") }),
    node("item", "Mul", ["x", "cast:y:0"], Map([])),
    node("set", "TensorListSetItem", ["list", "i", "item:z:0"], float_list),
  ]
  let args = ["i", "list", "x", "n", "step"]
  g.function("cond", args, cond, ["less:z:0"])
  g.function("body", args, body, [
    "next:z:0", "set:output_handle:0", "x", "n", "step",
  ])
  let list = g.op("TensorListReserve", ["a", "b"], attrs=float_list)
  let loop_ = g.op("StatelessWhile", ["c", list, "d", "b", "e"], attrs={
    "cond": { "func": { "name": "cond" } },
    "body": { "func": { "name": "body" } },
  })
  let all = g.op("TensorListStack", ["\{loop_}:1", "a"], attrs=float_list)
  let scalar = (x : Int32) => ints([x], shape=[])
  let r = g.run(
    [ints([2]), scalar(4), scalar(0), @tf.tensor([1.0, 10]), scalar(1)],
    [all, loop_],
  )
  check(r[0], [4, 2], [0, 0, 1, 10, 2, 20, 3, 30])
  check(r[1], [], [4])
}

///|
/// Adds `outer` times `inner` to a number, one by one, with nested loops as in
/// TensorFlow 1. The nodes `zero` and `one` are inputs.
fn nested_loops() -> Graph {
  let g = Graph::new()
  let frame = (name : String, constant : Bool) => {
    let r : Map[String, Json] = {
      "frame_name": { "s": @base64.encode(@utf8.encode(name)) },
      "is_constant": { "b": constant },
    }
    r
  }
  // Returns the values inside of the loop, and a function to end it.
  let begin = (name : String, limit : String, variables : Array[String]) => {
    let one = g.op(
      "Enter",
      ["one"],
      attrs=frame(name, true),
      name="\{name}/one",
    )
    let limit = g.op(
      "Enter",
      [limit],
      attrs=frame(name, true),
      name="\{name}/n",
    )
    let merged = variables.mapi((i, x) => {
      let enter = g.op(
        "Enter",
        [x],
        attrs=frame(name, false),
        name="\{name}/e\{i}",
      )
      g.op("Merge", [enter, "\{name}/next\{i}"], name="\{name}/m\{i}")
    })
    let test_ = g.op("LoopCond", [g.op("Less", [merged[0], limit])])
    let switches = merged.map(m => g.op("Switch", [m, test_]))
    (switches, one)
  }
  let end = (name : String, results : Array[String]) => {
    for i, r in results {
      g.op("NextIteration", [r], name="\{name}/next\{i}") |> ignore
    }
  }
  let (outer, one) = begin("outer", "a", ["zero", "c"])
  // The start of the inner loop belongs to the outer one.
  let start = g.op("Enter", ["zero"], attrs=frame("outer", true), name="start")
  let start = g.op("Identity", [start, "^\{outer[0]}:1"])
  let count = g.op("Enter", ["b"], attrs=frame("outer", true), name="count")
  let inner_one = g.op(
    "Enter",
    ["outer/one"],
    attrs=frame("inner", true),
    name="i1",
  )
  let n = g.op("Enter", [count], attrs=frame("inner", true), name="in")
  let ek = g.op("Enter", [start], attrs=frame("inner", false), name="ek")
  let ex = g.op(
    "Enter",
    ["\{outer[1]}:1"],
    attrs=frame("inner", false),
    name="ex",
  )
  let k = g.op("Merge", [ek, "nk"])
  let x = g.op("Merge", [ex, "nx"])
  let go_on = g.op("LoopCond", [g.op("Less", [k, n])])
  let sk = g.op("Switch", [k, go_on])
  let sx = g.op("Switch", [x, go_on])
  g.op("NextIteration", [g.op("AddV2", ["\{sk}:1", inner_one])], name="nk")
  |> ignore
  g.op("NextIteration", [g.op("AddV2", ["\{sx}:1", "\{sx}:1"])], name="nx")
  |> ignore
  let result = g.op("Exit", [sx])
  end("outer", [g.op("AddV2", ["\{outer[0]}:1", one]), result])
  g.op("Exit", [outer[1]], name="result") |> ignore
  g
}

///|
test "nested loops" {
  let g = nested_loops()
  let scalar = (x : Int32) => ints([x], shape=[])
  for name in ["a", "b", "c", "zero", "one"] {
    g.input(name) |> ignore
  }
  let model = g.model()
  for counts in [(3, 2), (1, 5), (4, 0), (0, 3)] {
    let (outer, inner) = counts
    let feeds = {
      "a": scalar(outer),
      "b": scalar(inner),
      "c": @tf.scalar(1),
      "zero": scalar(0),
      "one": scalar(1),
    }
    let before = @tf.memory().num_tensors
    let r = model.execute(feeds, outputs=["result"])
    check(r[0], [], [(1 << (outer * inner)).to_double()])
    assert_eq(@tf.memory().num_tensors - before, 1)
  }
}

///|
/// One constant for each case, as the converter writes `tf.cond` with constant results.
test "constants in the branches of a condition" {
  let g = Graph::new()
  let s = g.op("Switch", ["a", "a"])
  let no = g.op("Identity", [s])
  let yes = g.op("Identity", ["\{s}:1"])
  g.op("Const", ["^\{no}"], name="no") |> ignore
  g.op("Const", ["^\{yes}"], name="yes") |> ignore
  let m = g.op("Merge", ["no", "yes"])
  g.input("a") |> ignore
  let model = g.model(weights={
    "no": @tf.tensor([1.0]),
    "yes": @tf.tensor([2.0]),
  })
  for flag in [true, false] {
    let feeds = { "a": @tf.tensor([flag], shape=[]) }
    let r = model.execute(feeds, outputs=[m, "\{m}:1"])
    check(r[0], [1], [if flag { 2 } else { 1 }])
    check(r[1], [], [if flag { 1 } else { 0 }])
  }
}

///|
test "an output in a branch that did not run" {
  let g = Graph::new()
  let s = g.op("Switch", ["a", "b"])
  let y = g.op("Neg", ["\{s}:1"])
  expect_error(
    () => g.run([@tf.scalar(1), @tf.tensor([false], shape=[])], [y]) |> ignore,
    "could not be computed",
  )
}

///|
test "random numbers" {
  let shape = ints([200, 5])
  let r = run_op("RandomUniform", [shape], attrs={
    "dtype": type_of("DT_FLOAT"),
    "seed": { "i": "3" },
  })
  assert_eq(r[0].shape, [200, 5])
  assert_true(r[0].data().all(x => x >= 0 && x < 1))
  let r = run_op("RandomUniformInt", [
    shape,
    ints([3], shape=[]),
    ints([6], shape=[]),
  ])
  assert_eq(r[0].dtype, I32)
  assert_true(r[0].data().all(x => x >= 3 && x < 6))
  assert_true([3.0, 4, 5].all(x => r[0].data().contains(x)))
  let r = run_op("RandomStandardNormal", [shape], attrs={
    "dtype": type_of("DT_FLOAT"),
  })
  assert_true(r[0].mean().data()[0].abs() < 0.2)
  let r = run_op("TruncatedNormal", [shape], attrs={
    "dtype": type_of("DT_FLOAT"),
    "stdDev": { "f": 1 },
  })
  assert_true(r[0].data().all(x => x.abs() <= 2))
  let r = run_op("Multinomial", [
    @tf.tensor([0.0, -100, 0], shape=[1, 3]),
    ints([50], shape=[]),
  ])
  assert_eq(r[0].shape, [1, 50])
  assert_true(r[0].data().all(x => x == 0 || x == 2))
}

///|
test "custom operations" {
  let g = Graph::new()
  let y = g.op("Scale", ["a"], attrs={ "factor": { "f": 2.5 } })
  g.input("a") |> ignore
  let feeds = { "a": @tf.tensor([1.0, 2]) }
  expect_error(
    () => g.model().execute(feeds, outputs=[y]) |> ignore,
    "the operation Scale is not supported",
  )
  let model = g.model(custom_ops={
    "Scale": call => [call.input(0).mul(@tf.scalar(call.number("factor")))],
  })
  check(model.execute(feeds, outputs=[y])[0], [2], [2.5, 5])
}

///|
/// x -> x² + w, with a signature.
fn simple_model() -> @graph.GraphModel raise {
  let g = Graph::new()
  g.op("Placeholder", [], name="x", attrs={
    "dtype": type_of("DT_FLOAT"),
    "shape": { "shape": { "dim": [{ "size": "-1" }, { "size": "2" }] } },
  })
  |> ignore
  let w = g.op("Const", [], name="w")
  g.op("AddV2", [g.op("Square", ["x"], name="square"), w], name="y") |> ignore
  g.model(weights={ "w": @tf.tensor([10.0, 20]) }, extra={
    "signature": {
      "inputs": { "picture": { "name": "x:0", "dtype": "DT_FLOAT" } },
      "outputs": { "score": { "name": "y:0", "dtype": "DT_FLOAT" } },
    },
    "userDefinedMetadata": { "structuredOutputKeys": ["result"] },
  })
}

///|
test "ways to name inputs and outputs" {
  let model = simple_model()
  let x = @tf.tensor([1.0, 2], shape=[1, 2])
  for name in ["x", "x:0", "picture"] {
    for output in ["y", "y:0", "score"] {
      let r = model.execute(Map([(name, x)]), outputs=[output])
      check(r[0], [1, 2], [11, 24])
    }
  }
  assert_eq(model.inputs().map(i => i.name), ["x:0"])
  assert_eq(model.outputs().map(i => i.key), [Some("score")])
  let named = model.name_outputs(model.predict([x]))
  check(named["result"], [1, 2], [11, 24])
  // Any tensor can be asked for, or given.
  check(model.execute({ "x": x }, outputs=["square"])[0], [1, 2], [1, 4])
  check(model.execute({ "square": x }, outputs=["y"])[0], [1, 2], [11, 22])
}

///|
test "errors" {
  let model = simple_model()
  let x = @tf.ones([1, 2])
  let run = (feeds, outputs) => () => model.execute(feeds, outputs~) |> ignore
  expect_error(
    run({ "x": @tf.ones([1, 3]) }, ["y"]),
    "must be [-1,2], but was [1,3]",
  )
  expect_error(
    run({ "x": ints([1, 2], shape=[1, 2]) }, ["y"]),
    "must be float32",
  )
  expect_error(run({ "z": x }, ["y"]), "z, which is not part of the graph")
  expect_error(run({ "x": x }, ["z"]), "The output 'z' is not found")
  expect_error(run(Map([]), ["y"]), "Missing the following inputs: [x]")
  expect_error(
    () => model.predict([x, x]) |> ignore,
    "Input tensor count mismatch",
  )
  // Errors tell which node they are from, and leave nothing behind.
  let g = Graph::new()
  let y = g.op("MatMul", [g.op("Neg", ["a"]), "b"], name="product")
  for name in ["a", "b"] {
    g.input(name) |> ignore
  }
  let model = g.model()
  let feeds = { "a": @tf.ones([2, 3]), "b": @tf.ones([2, 3]) }
  let before = @tf.memory().num_tensors
  expect_error(
    () => model.execute(feeds, outputs=[y]) |> ignore,
    "node product (MatMul)",
  )
  assert_eq(@tf.memory().num_tensors, before)
}

///|
test "gradients through a graph" {
  let model = simple_model()
  let x = @tf.tensor([1.0, 2, 3, 4], shape=[2, 2])
  let g = @tf.grad(x => model.predict([x])[0].sum())(x)
  check(g, [2, 2], [2, 4, 6, 8])
}

///|
#cfg(not(target="wasm-gc"))
async test "saving a graph model" {
  let memory = @io.memory()
  simple_model().save(memory)
  let model = @graph.load_graph_model(memory)
  let x = @tf.tensor([1.0, 2], shape=[1, 2])
  check(model.predict_async([x])[0], [1, 2], [11, 24])
}

///|
/// Converters did not always write the format, for example that of MobileNet v2 at
/// https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224/model.json.
test "a model without a format" {
  let json : Json = {
    "modelTopology": {
      "node": [
        {
          "name": "x",
          "op": "Placeholder",
          "attr": { "dtype": { "type": "DT_FLOAT" } },
        },
        { "name": "y", "op": "Relu6", "input": ["x"], "attr": {} },
      ],
    },
    "weightsManifest": [],
  }
  let artifacts = @io.ModelArtifacts::from_model_json(json, b"")
  assert_eq(artifacts.format, "graph-model")
  let model = @graph.GraphModel::from_artifacts(artifacts)
  let y = model.predict([@tf.tensor([-1.0, 3, 8])])[0]
  assert_eq(y.data(), [0, 3, 6])
}
