///|
/// The reference backend: portable MoonBit, no native dependencies.
///
/// A port of `tfjs-backend-cpu`. Other backends can delegate the kernels they do
/// not implement to it, as long as their data is on the host.
pub(all) struct CpuBackend {}

///|
fn host(v : Value) -> Buffer raise TfError {
  match v.data {
    Host(buffer) => buffer
    Handle(id) => raise Unsupported("The CPU backend can not read handle \{id}")
  }
}

///|
pub impl Backend for CpuBackend with fn run(_, kernel, xs) {
  let one = v => [v]
  match kernel {
    Unary(op) => one(unary(op, xs[0]))
    Binary(op) => one(binary(op, xs[0], xs[1]))
    Cast(dtype) => one(Value::host(xs[0].shape, cast(host(xs[0]), dtype)))
    Select => one(select(xs[0], xs[1], xs[2]))
    Reduce(op, axes~) => one(reduce(op, xs[0], axes))
    ArgMax(axis~) => one(arg_reduce(xs[0], axis, (a, b) => a > b))
    ArgMin(axis~) => one(arg_reduce(xs[0], axis, (a, b) => a < b))
    Cumsum(axis~, exclusive~, reverse~) =>
      one(cumulate(xs[0], axis, exclusive, reverse, 0, (a, b) => a + b))
    Cumprod(axis~, exclusive~, reverse~) =>
      one(cumulate(xs[0], axis, exclusive, reverse, 1, (a, b) => a * b))
    Softmax => one(softmax(xs[0]))
    LogSoftmax => one(log_softmax(xs[0]))
    Identity => one(xs[0])
    Reshape(shape) => one({ ..xs[0], shape, })
    Transpose(perm) => one(transpose(xs[0], perm))
    BroadcastTo(shape) => one(broadcast_to(xs[0], shape))
    Slice(begin~, size~) => one(slice(xs[0], begin, size))
    Concat(axis~) => one(concat(xs, axis))
    Pad(paddings, value~) => one(pad(xs[0], paddings, value))
    Tile(reps) => one(tile(xs[0], reps))
    Reverse(axes~) => one(reverse(xs[0], axes))
    Gather(axis~, batch_dims~) => one(gather(xs[0], xs[1], axis, batch_dims))
    GatherNd => one(gather_nd(xs[0], xs[1]))
    ScatterNd(shape) =>
      one(
        scatter(
          Value::host(shape, Buffer::zeros(xs[1].dtype, size_of(shape))),
          xs[0],
          xs[1],
          accumulate=true,
        ),
      )
    TensorScatterUpdate => one(scatter(xs[0], xs[1], xs[2], accumulate=false))
    SparseToDense(shape) =>
      one(scatter(broadcast_to(xs[2], shape), xs[0], xs[1], accumulate=false))
    OneHot(depth~, on~, off~, dtype~) =>
      one(one_hot(xs[0], depth, on, off, dtype))
    UnsortedSegmentSum(num_segments~) =>
      one(unsorted_segment_sum(xs[0], xs[1], num_segments))
    TopK(k~) => top_k(xs[0], k)
    Unique(axis~) => unique(xs[0], axis)
    SearchSorted(right~) => one(search_sorted(xs[0], xs[1], right))
    Bincount(size~, binary_output~) =>
      one(bincount(xs[0], xs[1], size, binary_output))
    MatMul(transpose_a~, transpose_b~) =>
      one(mat_mul(xs[0], xs[1], transpose_a, transpose_b))
    PackedMatMul(packing) => one(packed_mat_mul(xs[0], xs[1], xs[2], packing))
    PackedGather(packing) => one(packed_gather(xs[0], xs[1], xs[2], packing))
    Conv(info) => one(conv(xs[0], xs[1], info))
    ConvBackpropInput(info) => one(conv_backprop_input(xs[0], xs[1], info))
    ConvBackpropFilter(info) => one(conv_backprop_filter(xs[0], xs[1], info))
    DepthwiseConv(info) => one(depthwise_conv(xs[0], xs[1], info))
    DepthwiseConvBackpropInput(info) =>
      one(depthwise_backprop_input(xs[0], xs[1], info))
    DepthwiseConvBackpropFilter(info) =>
      one(depthwise_backprop_filter(xs[0], xs[1], info))
    MaxPool(info) => one(max_pool(xs[0], info))
    MaxPoolGrad(info) => one(max_pool_grad(xs[0], xs[1], info))
    MaxPoolWithArgmax(info, include_batch~) =>
      max_pool_with_argmax(xs[0], info, include_batch)
    AvgPool(info) => one(avg_pool(xs[0], info))
    AvgPoolGrad(info) => one(avg_pool_grad(xs[0], info))
    Dilation2D(info) => one(dilation2d(xs[0], xs[1], info))
    Dilation2DBackpropInput(info) =>
      one(dilation2d_grad(xs[0], xs[1], xs[2], info, wrt_filter=false))
    Dilation2DBackpropFilter(info) =>
      one(dilation2d_grad(xs[0], xs[1], xs[2], info, wrt_filter=true))
    BatchNorm(epsilon~) =>
      one(batch_norm(xs[0], xs[1], xs[2], xs[3], xs[4], epsilon))
    LRN(depth_radius~, bias~, alpha~, beta~) =>
      one(lrn(xs[0], depth_radius, bias, alpha, beta))
    LRNGrad(depth_radius~, bias~, alpha~, beta~) =>
      one(lrn_grad(xs[0], xs[1], xs[2], depth_radius, bias, alpha, beta))
    Multinomial(num_samples~, seed~) =>
      one(multinomial(xs[0], num_samples, seed))
    Resize(mode, size~, align_corners~, half_pixel_centers~) =>
      one(resize(xs[0], mode, size, align_corners, half_pixel_centers))
    ResizeGrad(mode, align_corners~, half_pixel_centers~) =>
      one(resize_grad(xs[0], xs[1], mode, align_corners, half_pixel_centers))
    CropAndResize(mode, size~, extrapolation_value~) =>
      one(crop_and_resize(xs[0], xs[1], xs[2], mode, size, extrapolation_value))
    RotateWithOffset(radians~, fill~, center~) =>
      one(rotate_with_offset(xs[0], radians, fill, center))
    Transform(mode, fill_mode~, fill_value~, size~) =>
      one(transform(xs[0], xs[1], mode, fill_mode, fill_value, size))
    NonMaxSuppression(
      max_output_size~,
      iou_threshold~,
      score_threshold~,
      soft_nms_sigma~,
      pad~,
    ) =>
      non_max_suppression(
        xs[0],
        xs[1],
        max_output_size,
        iou_threshold,
        score_threshold,
        soft_nms_sigma,
        pad,
      )
    Complex => one(complex(xs[0], xs[1]))
    Real => one(complex_part(xs[0], imag=false))
    Imag => one(complex_part(xs[0], imag=true))
    ComplexAbs => one(complex_abs(xs[0]))
    FFT(inverse~) => one(fft(xs[0], inverse))
    SparseFillEmptyRows => sparse_fill_empty_rows(xs[0], xs[1], xs[2], xs[3])
    SparseReshape => sparse_reshape(xs[0], xs[1], xs[2])
    SparseSegment(mean~) =>
      one(sparse_segment_reduce(xs[0], xs[1], xs[2], mean))
    StringNGrams(
      separator~,
      widths~,
      left_pad~,
      right_pad~,
      pad_width~,
      preserve_short~,
    ) =>
      string_n_grams(
        xs[0],
        xs[1],
        separator,
        widths,
        left_pad,
        right_pad,
        pad_width,
        preserve_short,
      )
    StringSplit(skip_empty~) => string_split(xs[0], xs[1], skip_empty)
    StringToHashBucket(buckets~) => one(string_to_hash_bucket(xs[0], buckets))
    RegexReplace(pattern~, rewrite~, all~) =>
      one(regex_replace(xs[0], pattern, rewrite, all))
    RaggedRange => ragged_range(xs[0], xs[1], xs[2])
    RaggedGather => ragged_gather(xs)
    RaggedToDense(partitions) => one(ragged_to_dense(xs, partitions))
  }
}
