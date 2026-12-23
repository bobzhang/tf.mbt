// Matrices whose elements take 4 or 8 bits. Every row is cut into groups of elements, and
// each group has a scale of its own: an element is a small integer times that scale.

///|
/// How the rows of a matrix are stored.
///
/// The integers are signed. Those of a row follow each other in 32-bit words, from the lowest
/// bits to the highest, and every row starts with a new word. Unused bits are zero.
#derive(Eq, Debug)
pub(all) struct Packing {
  /// For each integer: 4 or 8
  bits : Int32
  /// How many adjacent elements of a row share a scale. The last ones may be fewer.
  group : Int32
  columns : Int32
}

///|
pub fn Packing::check(self : Packing) -> Unit raise TfError {
  guard self.bits is (4 | 8) else {
    raise InvalidArgument(
      "matrices are packed with 4 or 8 bits, not \{self.bits}",
    )
  }
  guard self.group > 0 && self.columns > 0 else {
    raise InvalidArgument(
      "groups and rows must not be empty, but got \{self.group} and \{self.columns} elements",
    )
  }
}

///|
/// The number of integers in a word.
pub fn Packing::per_word(self : Packing) -> Int32 {
  32 / self.bits
}

///|
/// The number of words for a row.
pub fn Packing::words(self : Packing) -> Int32 {
  (self.columns - 1) / self.per_word() + 1
}

///|
/// The number of scales for a row.
pub fn Packing::groups(self : Packing) -> Int32 {
  (self.columns - 1) / self.group + 1
}

///|
/// Finds the scales and integers for the rows of a matrix, `(words, scales)`.
///
/// The scale is chosen so that the element of the group that is furthest from zero becomes
/// the lowest integer, which has no positive counterpart.
pub fn Packing::pack(
  self : Packing,
  x : FixedArray[Float],
) -> (FixedArray[Int32], FixedArray[Float]) raise TfError {
  self.check()
  let { bits, group, columns, } = self
  guard x.length() % columns == 0 else {
    raise ShapeMismatch("\{x.length()} elements do not make rows of \{columns}")
  }
  let rows = x.length() / columns
  let (words, groups, per_word) = (self.words(), self.groups(), self.per_word())
  let packed = alloc_i32(rows * words)
  let scales = alloc_f32(rows * groups)
  let lowest = -(1 << (bits - 1))
  let mask = (1 << bits) - 1
  for row in 0..<rows {
    for g in 0..<groups {
      let from = g * group
      let to = from + Int32::min(group, columns - from)
      let mut furthest = 0.0
      for j in from..<to {
        let v = x[row * columns + j].to_double()
        guard !(v.is_nan() || v.is_inf()) else {
          raise InvalidArgument("only finite numbers can be packed, not \{v}")
        }
        if v.abs() > furthest.abs() {
          furthest = v
        }
      }
      let scale = Float::from_double(furthest / lowest.to_double())
      scales[row * groups + g] = scale
      let scale = scale.to_double()
      if scale == 0 {
        continue
      }
      for j in from..<to {
        let n = (x[row * columns + j].to_double() / scale).round().to_int()
        let n = Int32::max(lowest, Int32::min(-lowest - 1, n))
        let at = row * words + j / per_word
        packed[at] = packed[at] | ((n & mask) << (j % per_word * bits))
      }
    }
  }
  (packed, scales)
}

///|
/// Checks the arguments and returns the number of rows.
fn Packing::rows(
  self : Packing,
  words : Value,
  scales : Value,
) -> Int32 raise TfError {
  self.check()
  let rows = words.shape[0]
  guard words.shape == [rows, self.words()] &&
    scales.shape == [rows, self.groups()] else {
    raise ShapeMismatch(
      "a packed matrix of \{rows} rows does not consist of \{show_shape(words.shape)} words and \{show_shape(scales.shape)} scales",
    )
  }
  rows
}

///|
/// Writes the elements of a row to `r`, from position `at` on.
fn Packing::unpack(
  self : Packing,
  words : FixedArray[Int32],
  scales : FixedArray[Double],
  row : Int32,
  r : FixedArray[Double],
  at : Int32,
) -> Unit {
  let { bits, group, columns, } = self
  let per_word = self.per_word()
  let (first_word, first_scale) = (row * self.words(), row * self.groups())
  for j in 0..<columns {
    let word = words[first_word + j / per_word]
    // Moves the integer to the highest bits, and back with its sign.
    let n = word << (32 - bits - j % per_word * bits) >> (32 - bits)
    r[at + j] = n.to_double() * scales[first_scale + j / group]
  }
}

///|
fn packed_mat_mul(
  x : Value,
  words : Value,
  scales : Value,
  packing : Packing,
) -> Value raise TfError {
  let rows = packing.rows(words, scales)
  let { columns, .. } = packing
  let shape = x.shape
  guard shape.length() == 3 && shape[2] == columns else {
    raise ShapeMismatch(
      "\{show_shape(shape)} can not be multiplied with rows of \{columns} elements",
    )
  }
  let n = shape[0] * shape[1]
  let x = host(x).view()
  let words = host(words).ints()
  let scales = host(scales).view()
  let y = alloc_f64(columns)
  let r = out(F32, n * rows)
  guard x.length() == n * columns else {
    raise InvalidArgument("the shape does not fit the data")
  }
  for row in 0..<rows {
    packing.unpack(words, scales, row, y, 0)
    for i in 0..<n {
      let mut sum = 0.0
      for j in 0..<columns {
        sum += x.unsafe_get(i * columns + j) * y.unsafe_get(j)
      }
      r[i * rows + row] = sum
    }
  }
  Value::host([shape[0], shape[1], rows], Buffer::seal(F32, r))
}

///|
fn packed_gather(
  words : Value,
  scales : Value,
  indices : Value,
  packing : Packing,
) -> Value raise TfError {
  let rows = packing.rows(words, scales)
  let { columns, .. } = packing
  let ids = host(indices).ints()
  let words = host(words).ints()
  let scales = host(scales).view()
  let r = out(F32, ids.length() * columns)
  for i, id in ids {
    guard id >= 0 && id < rows else {
      raise InvalidArgument("the index value \{id} is not in [0, \{rows - 1}]")
    }
    packing.unpack(words, scales, id, r, i * columns)
  }
  Value::host([..indices.shape, columns], Buffer::seal(F32, r))
}
