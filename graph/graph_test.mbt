// Runs graphs that were also run by tfjs, see tools/oracle/graph_cases.cjs.

///|
priv struct Value {
  dtype : @tf.DType
  shape : Array[Int32]
  numbers : Array[Double]
  texts : Array[String]
}

///|
priv struct Case {
  name : String
  model : String
  weights : String
  inputs : Array[(String, Value)]
  outputs : Array[(String, Value)]
  tolerance : Double
}

///|
fn value(dtype : @tf.DType, shape : Array[Int32], numbers : String) -> Value {
  let numbers = numbers
    .split(" ")
    .filter(s => s != "")
    .map(s => {
      match s {
        "nan" => 0.0 / 0.0
        "inf" => 1.0 / 0.0
        "-inf" => -1.0 / 0.0
        _ => @string.parse_double(s) catch { _ => abort("not a number: \{s}") }
      }
    })
    .collect()
  { dtype, shape, numbers, texts: [], }
}

///|
fn text(shape : Array[Int32], texts : Array[String]) -> Value {
  { dtype: Str, shape, numbers: [], texts, }
}

///|
fn Value::tensor(self : Value) -> @tf.Tensor raise {
  if self.dtype == Str {
    @tf.string_tensor(self.texts, shape=self.shape)
  } else {
    @tf.tensor(self.numbers, shape=self.shape, dtype=self.dtype)
  }
}

///|
/// Raised by `webgpu_setup_test.mbt`: GPUs approximate many functions.
let least_tolerance : Ref[Double] = Ref(0)

///|
fn close(a : Double, b : Double, tolerance : Double) -> Bool {
  let tolerance = Double::max(tolerance, least_tolerance.val)
  if a.is_nan() || b.is_nan() {
    a.is_nan() && b.is_nan()
  } else {
    a == b || (a - b).abs() <= tolerance * Double::max(1, b.abs())
  }
}

///|
fn Value::check(
  self : Value,
  actual : @tf.Tensor,
  tolerance~ : Double = 3.0e-6,
) -> Unit raise {
  assert_eq(actual.shape, self.shape)
  assert_eq(actual.dtype, self.dtype)
  if self.dtype == Str {
    assert_eq(actual.strings(), self.texts)
  } else {
    let data = actual.data()
    for i, x in self.numbers {
      if !close(data[i], x, tolerance) {
        fail("element \{i} is \{data[i]}, expected \{x}\n\{actual}")
      }
    }
  }
}

///|
fn load(
  json : String,
  weights~ : String = "",
  custom_ops~ : Map[String, @graph.CustomOp] = Map([]),
) -> @graph.GraphModel raise {
  let artifacts = @io.ModelArtifacts::from_model_json(
    @json.parse(json),
    @base64.decode(weights),
  )
  @graph.GraphModel::from_artifacts(artifacts, custom_ops~)
}

///|
fn Case::load(self : Case) -> @graph.GraphModel raise {
  load(self.model, weights=self.weights)
}

///|
fn Case::feeds(self : Case) -> Map[String, @tf.Tensor] raise {
  let feeds : Map[String, @tf.Tensor] = Map([])
  for input in self.inputs {
    feeds[input.0] = input.1.tensor()
  }
  feeds
}

///|
fn Case::check(self : Case, results : Array[@tf.Tensor]) -> Unit raise {
  assert_eq(results.length(), self.outputs.length())
  for i, output in self.outputs {
    output.1.check(results[i], tolerance=self.tolerance) catch {
      e => fail("\{self.name}, output \{i}: \{e}")
    }
  }
}

///|
test "graphs that tfjs ran" {
  let failures = []
  for c in cases {
    try {
      let before = @tf.memory().num_tensors
      let model = c.load()
      let feeds = c.feeds()
      let results = model.execute(feeds, outputs=c.outputs.map(o => o.0))
      c.check(results)
      // The second time uses the same plan. Nothing but the results may be left. (The
      // first time may fill a table, which stays.)
      let kept = @tf.memory().num_tensors
      let again = model.execute(feeds, outputs=c.outputs.map(o => o.0))
      c.check(again)
      let created = @tf.memory().num_tensors - kept
      if created != again.length() {
        fail("\{c.name}: \{again.length()} results, but \{created} tensors")
      }
      @tf.dispose(results)
      @tf.dispose(again)
      for _, x in feeds {
        x.dispose()
      }
      model.dispose()
      assert_eq(@tf.memory().num_tensors, before)
    } catch {
      e => failures.push("\{c.name}: \{e}")
    }
  }
  if !failures.is_empty() {
    fail(failures.join("\n"))
  }
}

///|
#cfg(not(target="wasm-gc"))
async test "graphs that tfjs ran, asynchronously" {
  let failures = []
  for c in cases {
    try {
      let model = c.load()
      let feeds = c.feeds()
      let results = model.execute_async(feeds, outputs=c.outputs.map(o => o.0))
      c.check(results)
      model.dispose()
    } catch {
      e => failures.push("\{c.name}: \{e}")
    }
  }
  if !failures.is_empty() {
    fail(failures.join("\n"))
  }
}
