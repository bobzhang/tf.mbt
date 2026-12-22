// Every vector kernel must agree with the one of the CPU backend. Sizes are chosen to
// cover whole vectors, remainders and tensors smaller than a vector.

///|
fn sample(shape : Array[Int32], seed : Int32) -> Value {
  let r = alloc_f32(size_of(shape))
  let mut state = seed.reinterpret_as_uint() * 2654435761 + 12345
  for i in 0..<r.length() {
    state = state * 1664525 + 1013904223
    r[i] = Float::from_double((state >> 8).to_double() / 16777216.0 * 4.0 - 2.0)
  }
  Value::host(shape, F32(r))
}

///|
/// Runs `kernel` on both backends. Fails if there is no vector kernel for it.
fn compare(
  kernel : Kernel,
  xs : Array[Value],
  tolerance~ : Double = 2.0e-6,
) -> Unit raise {
  guard simd_run(kernel, xs) is Some(actual) else {
    fail("not handled: \{@debug.to_string(kernel)}")
  }
  let expected = Backend::run(CpuBackend::{ }, kernel, xs)[0]
  assert_eq(actual.shape, expected.shape)
  assert_eq(actual.dtype, expected.dtype)
  let a = host(actual).view()
  let e = host(expected).view()
  assert_eq(a.length(), e.length())
  for i in 0..<e.length() {
    let same = if e[i].is_nan() || a[i].is_nan() {
      e[i].is_nan() && a[i].is_nan()
    } else {
      a[i] == e[i] ||
      (a[i] - e[i]).abs() <= tolerance * Double::max(1, e[i].abs())
    }
    if !same {
      fail(
        "\{@debug.to_string(kernel)}: element \{i} is \{a[i]}, expected \{e[i]}",
      )
    }
  }
}

///|
test "unary" {
  let ops : Array[UnaryOp] = [
    Abs,
    Ceil,
    Exp,
    Floor,
    Neg,
    Reciprocal,
    Relu,
    Relu6,
    Round,
    Rsqrt,
    Sigmoid,
    Sqrt,
    Square,
    Tanh,
    Step(0),
    Step(0.3),
    LeakyRelu(0.2),
    ClipByValue(-0.5, 1.1),
  ]
  let special = [
    0.0 / 0.0,
    1.0 / 0.0,
    -1.0 / 0.0,
    0.0,
    0.5,
    -0.5,
    1.5,
    2.5,
    -2.5,
    0.624,
    0.626,
    7.0,
    -7.0,
    50.0,
    88.0,
    88.72,
    89.0,
    -87.0,
    -88.0,
    -100.0,
    -104.0,
    1.0e30,
    -1.0e30,
  ]
  let special = Value::host(
    [special.length()],
    F32(
      FixedArray::makei(special.length(), i => Float::from_double(special[i])),
    ),
  )
  for op in ops {
    for n in [0, 1, 2, 3, 4, 7, 33] {
      compare(Unary(op), [sample([n], n)])
    }
    compare(Unary(op), [special])
  }
}

///|
test "exp is accurate over its whole range" {
  let n = 20000
  let x = alloc_f32(n)
  for i in 0..<n {
    x[i] = Float::from_double(-87.0 + 175.0 * i.to_double() / n.to_double())
  }
  guard simd_run(Unary(Exp), [Value::host([n], F32(x))]) is Some(y) else {
    fail("not handled")
  }
  guard y.data is Host(F32(y)) else { fail("not a float tensor") }
  let mut worst = 0.0
  for i in 0..<n {
    let e = @math.exp(x[i].to_double())
    worst = Double::max(worst, (y[i].to_double() - e).abs() / e)
  }
  // Two units in the last place.
  assert_true(worst < 2.4e-7)
}

///|
test "binary" {
  let ops : Array[BinaryOp] = [
    Add,
    Sub,
    Mul,
    RealDiv,
    Maximum,
    Minimum,
    SquaredDifference,
  ]
  let shapes = [
    ([7], [7]),
    ([3, 5], [5]),
    ([3, 5], [3, 1]),
    ([3, 1], [1, 6]),
    ([2, 3, 9], []),
    ([], [11]),
    ([2, 1, 4], [3, 1]),
    ([0], [1]),
  ]
  for op in ops {
    for s in shapes {
      compare(Binary(op), [sample(s.0, 1), sample(s.1, 2)])
      compare(Binary(op), [sample(s.1, 3), sample(s.0, 4)])
    }
  }
}

///|
test "reductions and softmax" {
  let ops : Array[ReduceOp] = [Sum, Mean, Max, Min]
  for op in ops {
    for n in [1, 3, 4, 6, 13] {
      let x = sample([3, 5, n], n)
      for axes in [[2], [1, 2], [0, 1, 2], [0], [0, 1], []] {
        compare(Reduce(op, axes~), [x])
      }
    }
  }
  for n in [1, 3, 4, 6, 13] {
    compare(Softmax, [sample([4, n], n)])
  }
}

///|
test "transpose" {
  for s in [(1, 9), (4, 4), (5, 7), (8, 3), (37, 70)] {
    let (m, n) = s
    compare(Transpose([1, 0]), [sample([m, n], 1)])
    compare(Transpose([0, 2, 1]), [sample([2, m, n], 1)])
    compare(Transpose([2, 0, 1]), [sample([m, 3, n], 1)])
    compare(Transpose([1, 2, 0]), [sample([m, 3, n], 1)])
    compare(Transpose([1, 3, 2, 0]), [sample([m, 1, 1, n], 1)])
  }
  // Left to the CPU backend.
  assert_true(simd_run(Transpose([2, 1, 0]), [sample([2, 3, 4], 1)]) is None)
}

///|
test "mat_mul" {
  for s in [(1, 1, 1), (4, 3, 8), (5, 7, 9), (9, 300, 17), (3, 2, 20)] {
    let (m, k, n) = s
    for ta in [false, true] {
      for tb in [false, true] {
        let a = if ta { [k, m] } else { [m, k] }
        let b = if tb { [n, k] } else { [k, n] }
        for batch in [(1, 1), (2, 2), (1, 3), (3, 1)] {
          compare(
            MatMul(transpose_a=ta, transpose_b=tb),
            [sample([batch.0, ..a], 1), sample([batch.1, ..b], 2)],
            tolerance=2.0e-5,
          )
        }
      }
    }
  }
}

///|
/// Window sizes, strides, dilations and paddings of different kinds.
fn windows_to_test() -> Array[(Array[Int32], Array[Int32], Array[Int32], Pad)] {
  [
    ([1, 1], [1, 1], [1, 1], Valid),
    ([1, 1], [2, 2], [1, 1], Valid),
    ([3, 3], [1, 1], [1, 1], Same),
    ([3, 2], [2, 1], [1, 1], Same),
    ([2, 3], [1, 1], [2, 2], Same),
    ([5, 5], [1, 2], [1, 1], Valid),
  ]
}

///|
test "convolutions and their gradients" {
  for w in windows_to_test() {
    let (window, strides, dilations, pad) = w
    for channels in [(1, 1), (3, 8), (5, 11)] {
      let (ci, co) = channels
      let info = ConvInfo::new(
        [2, 9, 10, ci],
        [..window, ci, co],
        strides~,
        dilations~,
        pad~,
      )
      let x = sample(info.in_shape, 1)
      let filter = sample(info.filter_shape, 2)
      let dy = sample(info.out_shape, 3)
      compare(Conv(info), [x, filter], tolerance=2.0e-5)
      compare(ConvBackpropInput(info), [dy, filter], tolerance=2.0e-5)
      compare(ConvBackpropFilter(info), [x, dy], tolerance=2.0e-5)
    }
  }
}

///|
test "convolutions in chunks" {
  // More pixels than are processed at a time, and in three dimensions.
  let info = ConvInfo::new(
    [2, 5, 9, 11, 3],
    [2, 3, 3, 3, 6],
    strides=[1, 1, 1],
    dilations=[1, 1, 1],
    pad=Same,
  )
  assert_true(info.pixels() > info.chunk() * 2)
  let x = sample(info.in_shape, 1)
  let filter = sample(info.filter_shape, 2)
  let dy = sample(info.out_shape, 3)
  compare(Conv(info), [x, filter], tolerance=2.0e-5)
  compare(ConvBackpropInput(info), [dy, filter], tolerance=2.0e-5)
  compare(ConvBackpropFilter(info), [x, dy], tolerance=3.0e-5)
}

///|
test "depthwise convolutions, pooling and batch normalization" {
  for w in windows_to_test() {
    let (window, strides, dilations, pad) = w
    for c in [1, 3, 4, 10] {
      let info = ConvInfo::new(
        [2, 9, 10, c],
        [..window, c, 1],
        strides~,
        dilations~,
        pad~,
        depthwise=true,
      )
      let x = sample(info.in_shape, 1)
      let filter = sample(info.filter_shape, 2)
      let dy = sample(info.out_shape, 3)
      compare(DepthwiseConv(info), [x, filter], tolerance=1.0e-5)
      compare(DepthwiseConvBackpropInput(info), [dy, filter], tolerance=1.0e-5)
      compare(DepthwiseConvBackpropFilter(info), [x, dy], tolerance=2.0e-5)
      let info = ConvInfo::pool(
        [2, 9, 10, c],
        window,
        strides~,
        dilations~,
        pad~,
      )
      compare(MaxPool(info), [x])
      compare(AvgPool(info), [x])
      compare(AvgPoolGrad(info), [sample(info.out_shape, 3)])
    }
  }
  let stats = sample([6], 5)
  let variance = Value::host([6], F32(FixedArray::make(6, 0.7)))
  let one = Value::host([], F32(FixedArray::make(1, 1)))
  let x = sample([3, 4, 6], 4)
  compare(BatchNorm(epsilon=0.001), [x, stats, variance, stats, stats])
  compare(BatchNorm(epsilon=0.001), [x, stats, variance, one, one])
}
