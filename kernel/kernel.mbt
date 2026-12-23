///|
/// Element-wise operations on one tensor.
#derive(Eq, Debug)
pub(all) enum UnaryOp {
  Abs
  Acos
  Acosh
  Asin
  Asinh
  Atan
  Atanh
  Ceil
  Cos
  Cosh
  Elu
  Erf
  Exp
  Expm1
  Floor
  Log
  Log1p
  Neg
  Reciprocal
  Relu
  Relu6
  Round
  Rsqrt
  Selu
  Sigmoid
  Sign
  Sin
  Sinh
  Softplus
  Sqrt
  Square
  Tan
  Tanh
  IsFinite
  IsInf
  IsNaN
  LogicalNot
  /// 1 for positive inputs, `alpha` for the others.
  Step(Double)
  LeakyRelu(Double)
  ClipByValue(Double, Double)
}

///|
/// Element-wise, broadcasting operations on two tensors.
#derive(Eq, Debug)
pub(all) enum BinaryOp {
  Add
  Sub
  Mul
  RealDiv
  FloorDiv
  Mod
  Pow
  Maximum
  Minimum
  SquaredDifference
  Atan2
  Prelu
  /// Gradient of `Elu`, from `(dy, y)`.
  EluGrad
  Equal
  NotEqual
  Less
  LessEqual
  Greater
  GreaterEqual
  LogicalAnd
  LogicalOr
  BitwiseAnd
}

///|
#derive(Eq, Debug)
pub(all) enum ReduceOp {
  Sum
  Prod
  Mean
  Max
  Min
  All
  Any
}

///|
#derive(Eq, Debug)
pub(all) enum Interpolation {
  Nearest
  Bilinear
}

///|
/// What `Transform` reads outside of the image.
#derive(Eq, Debug)
pub(all) enum FillMode {
  Constant
  Reflect
  Wrap
  Nearest
}

///|
/// An operation together with its attributes: the vocabulary shared by the engine,
/// the backends and the gradients.
///
/// Attributes are already validated and normalized (axes are non-negative, shapes
/// are resolved), so that every backend sees the same canonical form.
#derive(Eq, Debug)
pub(all) enum Kernel {
  // Element-wise
  Unary(UnaryOp)
  Binary(BinaryOp)
  Cast(DType)
  /// `(condition, t, e)`, all of the same shape.
  Select
  // Reductions. Reduced axes are dropped from the output.
  Reduce(ReduceOp, axes~ : Array[Int32])
  ArgMax(axis~ : Int32)
  ArgMin(axis~ : Int32)
  Cumsum(axis~ : Int32, exclusive~ : Bool, reverse~ : Bool)
  Cumprod(axis~ : Int32, exclusive~ : Bool, reverse~ : Bool)
  /// Over the last axis.
  Softmax
  LogSoftmax
  // Structure
  Identity
  Reshape(Array[Int32])
  Transpose(Array[Int32])
  BroadcastTo(Array[Int32])
  Slice(begin~ : Array[Int32], size~ : Array[Int32])
  Concat(axis~ : Int32)
  Pad(Array[(Int32, Int32)], value~ : Double)
  Tile(Array[Int32])
  Reverse(axes~ : Array[Int32])
  /// `(x, indices)`; the first `batch_dims` dimensions are shared.
  Gather(axis~ : Int32, batch_dims~ : Int32)
  GatherNd
  /// `(indices, updates)`
  ScatterNd(Array[Int32])
  /// `(tensor, indices, updates)`
  TensorScatterUpdate
  /// `(indices, values, default)`
  SparseToDense(Array[Int32])
  OneHot(depth~ : Int32, on~ : Double, off~ : Double, dtype~ : DType)
  /// `(x, segment_ids)`; segments are taken along the first axis.
  UnsortedSegmentSum(num_segments~ : Int32)
  /// Returns `(values, indices)`.
  TopK(k~ : Int32)
  /// Returns `(values, indices)`.
  Unique(axis~ : Int32)
  /// `(sorted_sequence, values)`, both of shape `[batch, n]`.
  SearchSorted(right~ : Bool)
  /// `(x, weights)`, with empty weights meaning 1. `x` has rank 1 or 2.
  Bincount(size~ : Int32, binary_output~ : Bool)
  // Linear algebra, on `[batch, rows, cols]` tensors
  MatMul(transpose_a~ : Bool, transpose_b~ : Bool)
  /// `(x, words, scales)`, with `x` of shape `[batch, n, columns]`. Multiplies `x` with the
  /// transposed matrix, without expanding it first.
  PackedMatMul(Packing)
  /// `(words, scales, indices)`: rows of the matrix
  PackedGather(Packing)
  // Neural networks
  /// `(x, filter)`
  Conv(ConvInfo)
  /// `(dy, filter)`
  ConvBackpropInput(ConvInfo)
  /// `(x, dy)`
  ConvBackpropFilter(ConvInfo)
  DepthwiseConv(ConvInfo)
  DepthwiseConvBackpropInput(ConvInfo)
  DepthwiseConvBackpropFilter(ConvInfo)
  MaxPool(ConvInfo)
  /// `(dy, x)`
  MaxPoolGrad(ConvInfo)
  /// Returns `(values, flat indices)`.
  MaxPoolWithArgmax(ConvInfo, include_batch~ : Bool)
  AvgPool(ConvInfo)
  /// `(dy)`
  AvgPoolGrad(ConvInfo)
  /// `(x, filter)`, where `filter` is `[height, width, channels]`.
  Dilation2D(ConvInfo)
  /// `(x, filter, dy)`
  Dilation2DBackpropInput(ConvInfo)
  /// `(x, filter, dy)`
  Dilation2DBackpropFilter(ConvInfo)
  /// `(x, mean, variance, offset, scale)`; statistics have the shape of `x` or
  /// apply to its last dimension.
  BatchNorm(epsilon~ : Double)
  LRN(depth_radius~ : Int32, bias~ : Double, alpha~ : Double, beta~ : Double)
  /// `(x, y, dy)`
  LRNGrad(
    depth_radius~ : Int32,
    bias~ : Double,
    alpha~ : Double,
    beta~ : Double,
  )
  /// `(probabilities)`
  Multinomial(num_samples~ : Int32, seed~ : String)
  // Images, on `[batch, height, width, channels]` tensors
  Resize(
    Interpolation,
    size~ : (Int32, Int32),
    align_corners~ : Bool,
    half_pixel_centers~ : Bool,
  )
  /// `(dy, images)`
  ResizeGrad(Interpolation, align_corners~ : Bool, half_pixel_centers~ : Bool)
  /// `(image, boxes, box_indices)`
  CropAndResize(
    Interpolation,
    size~ : (Int32, Int32),
    extrapolation_value~ : Double,
  )
  /// `fill` has one value per channel.
  RotateWithOffset(
    radians~ : Double,
    fill~ : Array[Double],
    center~ : (Double, Double),
  )
  /// `(image, transforms)`
  Transform(
    Interpolation,
    fill_mode~ : FillMode,
    fill_value~ : Double,
    size~ : (Int32, Int32),
  )
  /// `(boxes, scores)`; returns `(indices, scores, number of valid outputs)`.
  NonMaxSuppression(
    max_output_size~ : Int32,
    iou_threshold~ : Double,
    score_threshold~ : Double,
    soft_nms_sigma~ : Double,
    pad~ : Bool,
  )
  // Complex numbers
  /// `(real, imag)`
  Complex
  Real
  Imag
  ComplexAbs
  /// Over the last axis.
  FFT(inverse~ : Bool)
  // Sparse tensors
  /// `(indices, values, dense_shape, default_value)`
  SparseFillEmptyRows
  /// `(indices, dense_shape, new_shape)`
  SparseReshape
  /// `(data, indices, segment_ids)`
  SparseSegment(mean~ : Bool)
  // Strings
  /// `(data, splits)`; returns the n-grams and their splits.
  StringNGrams(
    separator~ : String,
    widths~ : Array[Int32],
    left_pad~ : String,
    right_pad~ : String,
    pad_width~ : Int32,
    preserve_short~ : Bool,
  )
  /// `(input, delimiter)`; returns the indices, values and shape of a sparse tensor.
  StringSplit(skip_empty~ : Bool)
  StringToHashBucket(buckets~ : Int32)
  RegexReplace(pattern~ : String, rewrite~ : String, all~ : Bool)
  // Ragged tensors
  /// `(starts, limits, deltas)`; returns the splits and values.
  RaggedRange
  /// `(..splits, values, indices)`; returns the splits and values.
  RaggedGather
  /// `(shape, values, default_value, ..partitions)`
  RaggedToDense(Array[Partition])
}

///|
/// How a tensor describes the rows of a ragged tensor.
#derive(Eq, Debug)
pub(all) enum Partition {
  /// The number of rows. This must be the first one.
  FirstDimSize
  /// For every value, its row.
  ValueRowIds
  /// For every row, where its values start, followed by the number of values.
  RowSplits
}

///|
/// How random numbers are distributed.
pub(all) enum Distribution {
  /// From the first number (included) to the second one
  Uniform(Double, Double)
  /// With a mean and a standard deviation
  Normal(Double, Double)
}

///|
/// A canvas of a web page, for backends that can draw.
#external
pub type Canvas

///|
/// Executes kernels.
pub(open) trait Backend {
  /// Runs a kernel. `Identity` and `Reshape` are handled by the engine and never
  /// get here.
  fn run(Self, Kernel, Array[Value]) -> Array[Value] raise TfError
  /// Moves host data to the backend.
  fn upload(Self, Buffer) -> Data = _
  /// Makes data that is the same number `length` times.
  fn fill(Self, DType, Int32, Double) -> Data = _
  /// Makes `length` random floats that depend on the seed, if the backend can do this
  /// faster than the host. They need not be those that tfjs has for this seed.
  fn random(Self, Distribution, Int32, seed~ : Int32) -> Data? = _
  /// Says that the data will be used for long, like the value of a variable. Backends
  /// that delay computations can take this into account.
  fn settle(Self, Data) -> Unit = _
  /// Replaces a part of a tensor, from the position `begin` on, in its own memory. Returns
  /// `false` without doing anything if something else may still need the old elements, or if
  /// the backend can not do this. Nobody but the caller may refer to the data.
  fn overwrite(Self, Value, begin~ : Array[Int32], Value) -> Bool raise TfError = _
  /// Copies data back to the host. The result must not be written to.
  fn download(Self, Data) -> Buffer raise TfError = _
  /// Like `download`, without blocking the thread while a device is busy.
  async fn read(Self, Data) -> Buffer = _
  /// Draws a picture of shape `[height, width, channels]` onto a canvas without taking
  /// the detour through the host. Returns `false` if the backend can not do this.
  async fn draw(Self, Value, Canvas, alpha~ : Double) -> Bool = _
  /// Frees data that is no longer referenced.
  fn dispose(Self, Data) -> Unit = _
}

///|
impl Backend with fn upload(_, buffer) {
  Host(buffer)
}

///|
impl Backend with fn fill(self, dtype, length, value) {
  self.upload(Buffer::filled(dtype, length, value))
}

///|
impl Backend with fn random(_, _, _, seed~) {
  let _ = seed
  None
}

///|
impl Backend with fn settle(_, _) {

}

///|
impl Backend with fn overwrite(_, _, begin~, _) {
  let _ = begin
  false
}

///|
impl Backend with fn read(self, data) {
  self.download(data)
}

///|
impl Backend with fn draw(_, _, _, alpha~) {
  let _ = alpha
  false
}

///|
impl Backend with fn download(_, data) {
  match data {
    Host(buffer) => buffer
    Handle(id) => raise Unsupported("Unknown data handle \{id}")
  }
}

///|
impl Backend with fn dispose(_, _) {

}
