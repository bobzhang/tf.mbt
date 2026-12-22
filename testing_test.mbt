// Helpers shared by the tests. `golden_test.mbt` relies on the same definitions as
// tools/oracle/generate.cjs.

///|
priv struct Expected {
  dtype : @tf.DType
  shape : Array[Int32]
  values : Array[Double]
  texts : Array[String]
}

///|
fn expected(
  dtype : @tf.DType,
  shape : Array[Int32],
  values : String,
) -> Expected raise {
  let values = values
    .split(" ")
    .filter(s => s != "")
    .map(s => s.to_owned())
    .collect()
  {
    dtype,
    shape,
    values: values.map(s => {
      match s {
        "nan" => 0.0 / 0.0
        "inf" => 1.0 / 0.0
        "-inf" => -1.0 / 0.0
        _ => @string.parse_double(s)
      }
    }),
    texts: [],
  }
}

///|
fn expected_text(shape : Array[Int32], texts : Array[String]) -> Expected {
  { dtype: Str, shape, values: [], texts, }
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
fn check_close(
  actual : @tf.Tensor,
  values : Array[Double],
  tolerance~ : Double = 3.0e-6,
) -> Unit raise {
  let data = actual.data()
  assert_eq(data.length(), values.length())
  for i, v in values {
    if !close(data[i], v, tolerance) {
      fail("element \{i} is \{data[i]}, expected \{v}\n\{actual}")
    }
  }
}

///|
fn[T : @tf.TensorContainer] check(
  actual : T,
  expected : Array[Expected],
  tolerance? : Double,
) -> Unit raise {
  let actual = actual.tensors()
  assert_eq(actual.length(), expected.length())
  for i, e in expected {
    assert_eq(actual[i].shape, e.shape)
    assert_eq(actual[i].dtype, e.dtype)
    if e.dtype == Str {
      assert_eq(actual[i].strings(), e.texts)
    } else {
      check_close(actual[i], e.values, tolerance?)
    }
  }
}

///|
fn t(values : Array[Double]) -> @tf.Tensor raise {
  @tf.tensor(values)
}

///|
fn u(shape : Array[Int32], seed : Int32) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, min=-2, max=2, seed~)
}

///|
fn p(shape : Array[Int32], seed : Int32) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, min=0.1, max=2, seed~)
}

///|
fn i(
  shape : Array[Int32],
  n : Int32,
  seed : Int32,
) -> @tf.Tensor raise @tf.TfError {
  @tf.random_uniform(shape, max=n.to_double(), seed~).floor().cast(I32)
}

///|
fn gr(
  f : (Array[@tf.Tensor]) -> @tf.Tensor raise,
  xs : Array[@tf.Tensor],
) -> Array[@tf.Tensor] raise {
  @tf.value_and_grads(f, xs, dy=u(f(xs).shape, 99)).1
}

///|
fn optimize(opt : @tf.Optimizer) -> @tf.Tensor raise {
  let w = @tf.variable(u([3], 1))
  let x = u([4, 3], 2)
  let y = u([4], 3)
  for _ in 0..<5 {
    opt.minimize(() => x.dot(w.value()).sub(y).square().mean(), variables=[w])
    |> ignore
  }
  w.value()
}

///|
/// Checks that `f` fails with a message that contains `text`.
fn[T] expect_error(f : () -> T raise @tf.TfError, text : String) -> Unit raise {
  let message = try f() catch {
    e => "\{e}"
  } noraise {
    _ => fail("there was no error, but expected: \{text}")
  }
  if !message.contains(text) {
    fail("expected an error with \{text}, but got: \{message}")
  }
}
