// Matrices with 4 or 8 bits for each element, and variables that change in place. The
// expected results come from plain loops over the packed numbers.

///|
/// The matrix by the definition of the format.
fn unpacked(m : @tf.PackedMatrix) -> Array[Array[Double]] raise {
  let (words, scales) = m.parts()
  let (words, scales) = (words.ints(), scales.data())
  let per_word = 32 / m.bits
  let row_words = (m.columns + per_word - 1) / per_word
  let row_scales = (m.columns + m.group - 1) / m.group
  assert_eq(words.length(), m.rows * row_words)
  assert_eq(scales.length(), m.rows * row_scales)
  let count = 1 << m.bits
  Array::makei(m.rows, i => {
    Array::makei(m.columns, j => {
      let word = words[i * row_words + j / per_word].reinterpret_as_uint()
      let bits = (word >> (j % per_word * m.bits)).reinterpret_as_int()
      let n = bits & (count - 1)
      let n = if n >= count / 2 { n - count } else { n }
      n.to_double() * scales[i * row_scales + j / m.group]
    })
  })
}

///|
fn check_packed(
  batch : Array[Int32],
  n : Int32,
  columns : Int32,
  rows : Int32,
  bits : Int32,
  group : Int32,
) -> Unit raise {
  let seed = columns * 7 + rows
  let m = @tf.PackedMatrix::new(u([rows, columns], seed), bits~, group~)
  let x = u([..batch, n, columns], seed + 1)
  let table = unpacked(m)
  let vectors = x.data()
  let expected = []
  for i in 0..<(vectors.length() / columns) {
    for row in table {
      let mut sum = 0.0
      for j, v in row {
        sum += vectors[i * columns + j] * v
      }
      expected.push(sum)
    }
  }
  let y = x.mat_mul_packed(m)
  assert_eq(y.shape, [..batch, n, rows])
  // Sums can be close to zero, so rounding is relative to the number of terms.
  check_close(y, expected, tolerance=2.0e-6 * (columns + 4).to_double())
  // What follows may become a part of the same shader.
  let z = x.mat_mul_packed(m).add(1.0).mul(2.0)
  check_close(
    z,
    expected.map(v => 2 * (v + 1)),
    tolerance=4.0e-6 * (columns + 4).to_double(),
  )
  check_close(m.unpack(), table.flatten())
  m.dispose()
}

///|
test "packed products of all shapes and groups" {
  for bits in [4, 8] {
    for columns in [1, 2, 3, 4, 5, 8, 11, 31, 33, 64, 100] {
      for group in [1, 3, 4, 6, 8, 12, 32, 200] {
        // Few vectors and many of them go different ways.
        check_packed([], 1, columns, 4, bits, group)
        check_packed([], 6, columns, 5, bits, group)
      }
    }
  }
}

///|
test "packed products of many sizes" {
  for bits in [4, 8] {
    for n in [1, 2, 4, 5, 33] {
      for rows in [1, 3, 4, 7, 32, 37, 68] {
        check_packed([], n, 40, rows, bits, 16)
        check_packed([], n, 37, rows, bits, 5)
      }
    }
    // These are split into several sums.
    check_packed([], 1, 700, 12, bits, 32)
    check_packed([], 9, 700, 12, bits, 32)
    check_packed([], 9, 701, 13, bits, 7)
  }
}

///|
test "packed products of batches" {
  for bits in [4, 8] {
    check_packed([2], 1, 12, 6, bits, 4)
    check_packed([3], 5, 13, 8, bits, 8)
    check_packed([2, 3], 4, 9, 3, bits, 3)
  }
}

///|
test "rows of a packed matrix" {
  for bits in [4, 8] {
    for columns in [1, 6, 8, 21] {
      for group in [1, 5, 8] {
        let m = @tf.PackedMatrix::new(u([9, columns], 3), bits~, group~)
        let table = unpacked(m)
        let ids = [3, 0, 8, 3, 5, 1]
        let y = m.gather(@tf.tensor(ids, shape=[2, 3], dtype=I32))
        assert_eq(y.shape, [2, 3, columns])
        check_close(y, ids.map(i => table[i]).flatten())
        // The GPU has numbers of its own as well.
        let last = m.gather(u([4], 1).mul(0).add(8).cast(I32))
        check_close(last, Array::make(4, table[8]).flatten())
        m.dispose()
      }
    }
  }
}

///|
test "how precise packed matrices are" {
  let x = u([20, 50], 4)
  for bits in [4, 8] {
    for group in [1, 7, 32] {
      let m = @tf.PackedMatrix::new(x, bits~, group~)
      let (values, rounded) = (x.data(), m.unpack().data())
      let steps = (1 << (bits - 1)).to_double()
      for i, v in values {
        let (row, j) = (i / 50, i % 50)
        let mut most = 0.0
        for k in (j / group * group)..<Int32::min(50, (j / group + 1) * group) {
          let other = values[row * 50 + k]
          if other.abs() > most.abs() {
            most = other
          }
        }
        // The largest integer is one step short of the opposite of the lowest one.
        let step = most.abs() / steps
        let opposite = v * most < 0 && v.abs() > most.abs() - step
        let limit = if opposite { step } else { step / 2 }
        assert_true((v - rounded[i]).abs() <= limit * 1.0001 + 1.0e-6)
        if v == most {
          assert_true((v - rounded[i]).abs() < 1.0e-6)
        }
      }
      m.dispose()
    }
  }
  // Groups of zeros have no scale.
  let zeros = @tf.PackedMatrix::new(@tf.zeros([2, 5]), group=2)
  assert_eq(zeros.unpack().data(), Array::make(10, 0.0))
  assert_eq(zeros.byte_size(), 2 * (4 + 12))
  zeros.dispose()
}

///|
test "saving and restoring a packed matrix" {
  let m = @tf.PackedMatrix::new(u([3, 10], 1), bits=8, group=4)
  let (words, scales) = m.parts()
  let words = @tf.tensor(words.ints(), shape=words.shape, dtype=I32)
  let scales = @tf.tensor(scales.data(), shape=scales.shape)
  let before = @tf.memory().num_tensors
  let copy = @tf.PackedMatrix::from_parts(
    words,
    scales,
    columns=10,
    bits=8,
    group=4,
  )
  assert_eq(copy.unpack().data(), m.unpack().data())
  copy.dispose()
  // `unpack` made two.
  assert_eq(@tf.memory().num_tensors, before + 2)
  m.dispose()
}

///|
test "wrong packed matrices" {
  let x = u([2, 6], 1)
  expect_error(() => @tf.PackedMatrix::new(x, bits=5), "4 or 8 bits, not 5")
  expect_error(() => @tf.PackedMatrix::new(x, group=0), "must not be empty")
  expect_error(() => @tf.PackedMatrix::new(u([6], 1)), "only matrices")
  expect_error(() => @tf.PackedMatrix::new(x.cast(I32)), "only float32")
  expect_error(
    () => @tf.PackedMatrix::new(@tf.tensor([[1.0, 0.0 / 0.0]])),
    "only finite numbers",
  )
  let m = @tf.PackedMatrix::new(x)
  expect_error(() => u([2, 5], 1).mat_mul_packed(m), "rows of 6 elements")
  expect_error(() => u([6], 1).mat_mul_packed(m), "rows of 6 elements")
  expect_error(() => m.gather(@tf.tensor([2], dtype=I32)), "not in [0, 1]")
  let (words, scales) = m.parts()
  expect_error(
    () => {
      @tf.PackedMatrix::from_parts(words, scales, columns=9, bits=4, group=32)
    },
    "need 2 integers and 1 floats",
  )
  m.dispose()
}

///|
/// Writes a part into a plain array.
fn write_plain(
  all : Array[Double],
  shape : Array[Int32],
  begin : Array[Int32],
  part : @tf.Tensor,
) -> Unit raise {
  for i, v in part.data() {
    let mut rest = i
    let mut at = 0
    let mut stride = 1
    for d in 0..<shape.length() {
      let d = shape.length() - 1 - d
      at += (begin[d] + rest % part.shape[d]) * stride
      rest = rest / part.shape[d]
      stride *= shape[d]
    }
    all[at] = v
  }
}

///|
test "variables that change in part" {
  let random = @kernel.Alea::new("write")
  let below = (n : Int32) => (random.next() * n.to_double()).to_int()
  for shape in [[7], [5, 6], [3, 4, 5], [2, 3, 2, 4]] {
    let initial = u(shape, 1)
    let v = @tf.variable(initial)
    // As long as something else shares the memory, it must not change.
    if shape.length() > 1 {
      initial.dispose()
    }
    let plain = v.value().data()
    // Computed from the value at some time, but only read at the end
    let waiting = []
    for k in 0..<12 {
      let begin = shape.map(n => below(n))
      let size = shape.mapi((d, n) => below(n - begin[d]) + 1)
      if k % 3 == 0 {
        waiting.push((v.value().mul(2.0), plain.map(x => 2.0 * x)))
      }
      if k % 4 == 1 {
        waiting.push((v.value().clone(), plain.copy()))
      }
      if k % 5 == 2 {
        assert_eq(v.value().data(), plain)
      }
      let part = u(size, k + 2).add(1.0)
      v.write(begin, part)
      write_plain(plain, shape, begin, part)
    }
    assert_eq(v.value().data(), plain)
    for w in waiting {
      assert_eq(w.0.data(), w.1)
    }
    if shape.length() == 1 {
      assert_eq(initial.data(), u(shape, 1).data())
    }
    v.dispose()
  }
}

///|
test "writing to variables" {
  let zeros = @tf.zeros([2, 3])
  let v = @tf.variable(zeros)
  zeros.dispose()
  let old = v.value()
  let memory = @tf.memory()
  let part = @tf.ones([1, 2])
  v.write([1, 1], part)
  part.dispose()
  assert_true(old.is_disposed())
  assert_eq(@tf.memory().num_tensors, memory.num_tensors)
  assert_eq(@tf.memory().num_bytes, memory.num_bytes)
  assert_eq(v.value().data(), [0, 0, 0, 0, 1, 1])
  // The part can be computed from the variable itself.
  v.write([0, 0], v.value().narrow(1, start=1, end=3).add(1.0))
  assert_eq(v.value().data(), [1, 1, 0, 2, 2, 1])
  v.write([0, 0], @tf.zeros([0, 3]))
  assert_eq(v.value().data(), [1, 1, 0, 2, 2, 1])
  // Gradients refer to the value at the time.
  let g = @tf.grad(x => {
    let y = x.mul(v.value()).sum()
    v.write([0, 0], @tf.fill([2, 3], 9))
    y
  })(@tf.ones([2, 3]))
  assert_eq(g.data(), [1, 1, 0, 2, 2, 1])
  expect_error(() => v.write([1, 2], @tf.ones([1, 2])), "is not inside")
  expect_error(() => v.write([0], @tf.ones([1])), "is not inside")
  expect_error(() => v.write([-1, 0], @tf.ones([1, 1])), "is not inside")
  expect_error(() => v.write([0, 0], @tf.ones([1, 1], dtype=I32)), "must match")
  v.dispose()
}
