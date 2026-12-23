// Matrices with 4 or 8 bits for each element, for large models that are only used and not
// trained.

///|
/// A matrix that takes 4 or 8 bits for each element. Adjacent elements of a row share a
/// scale. It never gets expanded: products and rows are computed from the packed numbers.
///
/// ```mbt check
/// test {
///   let m = @tf.tensor([[1.0, -2, 3], [0.5, 0, -4]])
///   let packed = @tf.PackedMatrix::new(m, bits=8)
///   let x = @tf.tensor([[1.0, 1, 1]])
///   let y = x.mat_mul_packed(packed).data()
///   assert_true((y[0] - 2).abs() < 0.05 && (y[1] + 3.5).abs() < 0.05)
/// }
/// ```
pub struct PackedMatrix {
  rows : Int32
  columns : Int32
  /// 4 or 8
  bits : Int32
  /// How many elements share a scale
  group : Int32
  priv words : Variable
  priv scales : Variable
}

///|
fn PackedMatrix::packing(self : PackedMatrix) -> @kernel.Packing {
  { bits: self.bits, group: self.group, columns: self.columns, }
}

///|
/// Rounds a matrix. The most precise element of a group is the largest one; with 4 bits,
/// others are off by up to a sixteenth of it, or an eighth if it has the opposite sign.
///
/// This happens on the host. Reading `x` blocks the page if it is on a GPU.
pub fn PackedMatrix::new(
  x : Tensor,
  bits~ : Int32 = 4,
  group~ : Int32 = 32,
) -> PackedMatrix raise TfError {
  guard x.shape is [rows, columns] && rows > 0 else {
    raise ShapeMismatch(
      "only matrices can be packed, but the shape is \{show_shape(x.shape)}",
    )
  }
  guard x.buffer() is F32(values) else {
    raise InvalidArgument("only float32 matrices can be packed")
  }
  let packing = @kernel.Packing::{ bits, group, columns, }
  let (words, scales) = packing.pack(values)
  let words = from_buffer([rows, packing.words()], I32(words))
  let scales = from_buffer([rows, packing.groups()], F32(scales))
  let m = PackedMatrix::from_parts(words, scales, columns~, bits~, group~)
  // The matrix has its own handles on the data.
  words.dispose()
  scales.dispose()
  m
}

///|
/// The matrix that has these `parts`.
pub fn PackedMatrix::from_parts(
  words : Tensor,
  scales : Tensor,
  columns~ : Int32,
  bits~ : Int32,
  group~ : Int32,
) -> PackedMatrix raise TfError {
  let packing = @kernel.Packing::{ bits, group, columns, }
  packing.check()
  guard words.shape is [rows, n] &&
    rows > 0 &&
    n == packing.words() &&
    scales.shape == [rows, packing.groups()] &&
    words.dtype == I32 &&
    scales.dtype == F32 else {
    raise ShapeMismatch(
      "rows of \{columns} elements with \{bits} bits in groups of \{group} need \{packing.words()} integers and \{packing.groups()} floats, but got \{show_shape(words.shape)} and \{show_shape(scales.shape)}",
    )
  }
  {
    rows,
    columns,
    bits,
    group,
    words: variable(words, trainable=false),
    scales: variable(scales, trainable=false),
  }
}

///|
/// The numbers that the matrix is made of, to save them: 32-bit words with several signed
/// integers each, from the lowest bits to the highest, and the scales. Both have a row for
/// every row of the matrix.
pub fn PackedMatrix::parts(self : PackedMatrix) -> (Tensor, Tensor) {
  (self.words.value(), self.scales.value())
}

///|
/// The number of bytes that the matrix takes.
pub fn PackedMatrix::byte_size(self : PackedMatrix) -> Int32 {
  let packing = self.packing()
  self.rows * 4 * (packing.words() + packing.groups())
}

///|
/// The rows with these numbers, of shape `[..indices.shape, columns]`.
pub fn PackedMatrix::gather(
  self : PackedMatrix,
  indices : Tensor,
) -> Tensor raise TfError {
  tidy(() => {
    let (words, scales) = self.parts()
    run1(PackedGather(self.packing()), [words, scales, indices.cast(I32)])
  })
}

///|
/// The whole matrix as floats.
pub fn PackedMatrix::unpack(self : PackedMatrix) -> Tensor raise TfError {
  tidy(() => self.gather(range(0, self.rows.to_double(), dtype=I32)))
}

///|
pub fn PackedMatrix::dispose(self : PackedMatrix) -> Unit {
  self.words.dispose()
  self.scales.dispose()
}

///|
/// The product of `self` and the transposed matrix, like
/// `self.mat_mul(m.unpack(), transpose_b=true)`: every element is the product of a row of
/// `self` and a row of `m`. There are no gradients.
pub fn Tensor::mat_mul_packed(
  self : Tensor,
  m : PackedMatrix,
) -> Tensor raise TfError {
  let rank = self.rank()
  guard rank >= 2 && self.shape[rank - 1] == m.columns else {
    raise ShapeMismatch(
      "\{show_shape(self.shape)} can not be multiplied with rows of \{m.columns} elements",
    )
  }
  tidy(() => {
    let (words, scales) = m.parts()
    let x = self.cast(F32).reshape([-1, self.shape[rank - 2], m.columns])
    run1(PackedMatMul(m.packing()), [x, words, scales]).reshape(
      [..self.shape[:rank - 1], m.rows],
    )
  })
}
