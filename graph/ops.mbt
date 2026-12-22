// The operations of TensorFlow.

///|
type Run = (OpCall) -> Array[Item] raise

///|
fn tensors(xs : Array[@tf.Tensor]) -> Array[Item] {
  xs.map(x => Item::Tensor(x))
}

///|
fn[T : @tf.TensorContainer] parts(xs : T) -> Array[Item] {
  tensors(@tf.TensorContainer::tensors(xs))
}

///|
fn one(f : (OpCall) -> @tf.Tensor raise) -> Run? {
  Some(c => [Tensor(f(c))])
}

///|
fn unary(f : (@tf.Tensor) -> @tf.Tensor raise) -> Run? {
  Some(c => [Tensor(f(c.input(0)))])
}

///|
fn binary(f : (@tf.Tensor, @tf.Tensor) -> @tf.Tensor raise) -> Run? {
  Some(c => [Tensor(f(c.input(0), c.input(1)))])
}

///|
fn two(f : (OpCall) -> (@tf.Tensor, @tf.Tensor) raise) -> Run? {
  Some(c => {
    let (a, b) = f(c)
    [Tensor(a), Tensor(b)]
  })
}

///|
fn reduce(f : (@tf.Tensor, Array[Int32], Bool) -> @tf.Tensor raise) -> Run? {
  one(c => {
    let x = c.input(0)
    let axis = c.ints_at(1)
    // Here no axis means none, not all of them.
    if axis.is_empty() {
      x
    } else {
      f(x, axis, c.flag("keep_dims"))
    }
  })
}

///|
fn ints_tensor(values : Array[Int32]) -> @tf.Tensor raise @tf.TfError {
  @tf.tensor(values)
}

///|
/// The seed of a random operation. Zero stands for a different one in every run.
fn OpCall::seed(self : OpCall) -> Int32? {
  let seed = self.int("seed")
  if seed != 0 {
    Some(seed)
  } else {
    let seed = self.int("seed2")
    if seed != 0 {
      Some(seed)
    } else {
      None
    }
  }
}

///|
fn find_op(name : String) -> Run? {
  match name {
    // Arithmetic
    "Add" | "AddV2" => binary((a, b) => a.add(b))
    "BiasAdd" => one(c => add_bias(c, c.input(0), c.input(1)))
    "AddN" => one(c => @tf.add_n(c.inputs()))
    "Sub" => binary((a, b) => a.sub(b))
    "RealDiv" | "Div" => binary((a, b) => a.div(b))
    "DivNoNan" => binary((a, b) => a.div_no_nan(b))
    "FloorDiv" => binary((a, b) => a.floor_div(b))
    "Mul" => binary((a, b) => a.mul(b))
    "Maximum" => binary((a, b) => a.maximum(b))
    "Minimum" => binary((a, b) => a.minimum(b))
    "Pow" => binary((a, b) => a.pow(b))
    "SquaredDifference" => binary((a, b) => a.squared_difference(b))
    "Mod" | "FloorMod" => binary((a, b) => a.mod(b))
    "Atan2" => binary((a, b) => a.atan2(b))
    // Functions of one tensor
    "Abs" | "ComplexAbs" => unary(x => x.abs())
    "Acos" => unary(x => x.acos())
    "Acosh" => unary(x => x.acosh())
    "Asin" => unary(x => x.asin())
    "Asinh" => unary(x => x.asinh())
    "Atan" => unary(x => x.atan())
    "Atanh" => unary(x => x.atanh())
    "Ceil" => unary(x => x.ceil())
    "Cos" => unary(x => x.cos())
    "Cosh" => unary(x => x.cosh())
    "Elu" => unary(x => x.elu())
    "Erf" => unary(x => x.erf())
    "Exp" => unary(x => x.exp())
    "Expm1" => unary(x => x.expm1())
    "Floor" => unary(x => x.floor())
    "Imag" => unary(x => x.imag())
    "IsFinite" => unary(x => x.is_finite())
    "IsInf" => unary(x => x.is_inf())
    "IsNan" => unary(x => x.is_nan())
    "LeakyRelu" =>
      one(c => c.input(0).leaky_relu(alpha=c.number("alpha", default=0.2)))
    "Log" => unary(x => x.log())
    "Log1p" => unary(x => x.log1p())
    "Neg" => unary(x => x.neg())
    "Prelu" => binary((x, alpha) => x.prelu(alpha))
    "Real" => unary(x => x.real())
    "Reciprocal" => unary(x => x.reciprocal())
    "Relu" => unary(x => x.relu())
    "Relu6" => unary(x => x.relu6())
    "Round" => unary(x => x.round())
    "Rsqrt" => unary(x => x.rsqrt())
    "Selu" => unary(x => x.selu())
    "Sigmoid" => unary(x => x.sigmoid())
    "Sign" => unary(x => x.sign())
    "Sin" => unary(x => x.sin())
    "Sinh" => unary(x => x.sinh())
    "Softplus" => unary(x => x.softplus())
    "Sqrt" => unary(x => x.sqrt())
    "Square" => unary(x => x.square())
    "Tan" => unary(x => x.tan())
    "Tanh" => unary(x => x.tanh())
    "ClipByValue" =>
      one(c => c.input(0).clip_by_value(c.number_at(1), c.number_at(2)))
    "Complex" => binary((re, im) => @tf.complex(re, im))
    // Comparisons
    "Equal" => binary((a, b) => a.equal(b))
    "NotEqual" => binary((a, b) => a.not_equal(b))
    "Greater" => binary((a, b) => a.greater(b))
    "GreaterEqual" => binary((a, b) => a.greater_equal(b))
    "Less" => binary((a, b) => a.less(b))
    "LessEqual" => binary((a, b) => a.less_equal(b))
    "LogicalAnd" => binary((a, b) => a.logical_and(b))
    "LogicalNot" => unary(x => x.logical_not())
    "LogicalOr" => binary((a, b) => a.logical_or(b))
    "BitwiseAnd" => binary((a, b) => a.bitwise_and(b))
    "Select" | "SelectV2" => one(select)
    // Creating tensors
    "Fill" => one(fill)
    "LinSpace" =>
      one(c => @tf.linspace(c.number_at(0), c.number_at(1), c.int_at(2)))
    "OneHot" => one(one_hot)
    "Ones" =>
      one(c => @tf.ones(c.ints_at(0), dtype=c.dtype("T").unwrap_or(F32)))
    "Zeros" =>
      one(c => @tf.zeros(c.ints_at(0), dtype=c.dtype("T").unwrap_or(F32)))
    "OnesLike" => unary(x => x.ones_like())
    "ZerosLike" => unary(x => x.zeros_like())
    "Range" =>
      one(c => {
        let dtype = c.dtype("Tidx").unwrap_or(c.input(0).dtype)
        let (start, stop) = (c.number_at(0), c.number_at(1))
        @tf.range(start, stop, step=c.number_at(2), dtype~)
      })
    "RandomStandardNormal" =>
      one(c => {
        let dtype = c.dtype("dtype").unwrap_or(F32)
        @tf.random_normal(c.ints_at(0), dtype~, seed?=c.seed())
      })
    "RandomUniform" =>
      one(c => {
        @tf.random_uniform(
          c.ints_at(0),
          min=c.number("minval"),
          max=c.number("maxval", default=1),
          dtype=c.dtype("dtype").unwrap_or(F32),
          seed?=c.seed(),
        )
      })
    "RandomUniformInt" =>
      one(c => {
        // TensorFlow passes the limits as inputs, tfjs expects attributes.
        let (min, max) = if c.length() > 2 {
          (c.number_at(1), c.number_at(2))
        } else {
          (c.number("minval"), c.number("maxval"))
        }
        @tf.random_uniform(c.ints_at(0), min~, max~, dtype=I32, seed?=c.seed())
      })
    "TruncatedNormal" =>
      one(c => {
        @tf.truncated_normal(
          c.ints_at(0),
          mean=c.number("means"),
          std_dev=c.number("stddev", default=1),
          dtype=c.dtype("dtype").unwrap_or(F32),
          seed?=c.seed(),
        )
      })
    "Multinomial" =>
      one(c => c.input(0).multinomial(c.int_at(1), seed?=c.seed()))
    // Reductions
    "Max" => reduce((x, axis, keep_dims) => x.max(axis~, keep_dims~))
    "Mean" => reduce((x, axis, keep_dims) => x.mean(axis~, keep_dims~))
    "Min" => reduce((x, axis, keep_dims) => x.min(axis~, keep_dims~))
    "Sum" => reduce((x, axis, keep_dims) => x.sum(axis~, keep_dims~))
    "All" => reduce((x, axis, keep_dims) => x.all(axis~, keep_dims~))
    "Any" => reduce((x, axis, keep_dims) => x.any(axis~, keep_dims~))
    "Prod" => reduce((x, axis, keep_dims) => x.prod(axis~, keep_dims~))
    "EuclideanNorm" => reduce((x, axis, keep_dims) => x.norm(axis~, keep_dims~))
    "ArgMax" => one(c => c.input(0).arg_max(axis=c.int_at(1)))
    "ArgMin" => one(c => c.input(0).arg_min(axis=c.int_at(1)))
    "Cumprod" =>
      one(c => {
        let (exclusive, reverse) = (c.flag("exclusive"), c.flag("reverse"))
        c.input(0).cumprod(axis=c.int_at(1), exclusive~, reverse~)
      })
    "Cumsum" =>
      one(c => {
        let (exclusive, reverse) = (c.flag("exclusive"), c.flag("reverse"))
        c.input(0).cumsum(axis=c.int_at(1), exclusive~, reverse~)
      })
    "Bincount" | "DenseBincount" =>
      one(c => {
        let weights = if c.length() > 2 && c.input(2).size() > 0 {
          Some(c.input(2))
        } else {
          None
        }
        let binary_output = c.flag("binary_output")
        c.input(0).bincount(c.int_at(1), weights?, binary_output~)
      })
    // Matrices
    "MatMul" =>
      one(c => {
        let transpose_a = c.flag("transpose_a")
        let transpose_b = c.flag("transpose_b")
        c.input(0).mat_mul(c.input(1), transpose_a~, transpose_b~)
      })
    "BatchMatMul" | "BatchMatMulV2" =>
      one(c => {
        let transpose_a = c.flag("adj_x")
        let transpose_b = c.flag("adj_y")
        c.input(0).mat_mul(c.input(1), transpose_a~, transpose_b~)
      })
    "_FusedMatMul" =>
      one(c => {
        let transpose_a = c.flag("transpose_a")
        let transpose_b = c.flag("transpose_b")
        fused(c, c.input(0).mat_mul(c.input(1), transpose_a~, transpose_b~))
      })
    "Transpose" => one(c => c.input(0).transpose(perm=c.ints_at(1)))
    "Einsum" => one(c => @tf.einsum(c.text("equation"), c.inputs()))
    "MatrixBandPart" => one(c => c.input(0).band_part(c.int_at(1), c.int_at(2)))
    // Neural networks
    "Conv1D" =>
      one(c => {
        c
        .input(0)
        .conv1d(
          c.input(1),
          stride=c.int("stride", default=1),
          pad=c.pad(1),
          dilation=c.int("dilation", default=1),
          format=c.format(),
        )
      })
    "Conv2D" => one(conv2d)
    "_FusedConv2D" => one(c => fused(c, conv2d(c)))
    "DepthwiseConv2d" | "DepthwiseConv2dNative" => one(depthwise_conv2d)
    "FusedDepthwiseConv2dNative" => one(c => fused(c, depthwise_conv2d(c)))
    "Conv2DBackpropInput" | "Conv2dTranspose" =>
      one(c => {
        c
        .input(2)
        .conv2d_transpose(
          c.input(1),
          c.ints_at(0),
          strides=c.window("strides", 2),
          pad=c.pad(2),
          dilations=c.window("dilations", 2),
          format=c.format(),
        )
      })
    "Conv3D" =>
      one(c => {
        c
        .input(0)
        .conv3d(
          c.input(1),
          strides=c.window("strides", 3),
          pad=c.pad(3),
          dilations=c.window("dilations", 3),
          format=c.format(),
        )
      })
    "AvgPool" =>
      one(c => {
        c
        .input(0)
        .avg_pool(
          c.window("ksize", 2),
          strides=c.window("strides", 2),
          pad=c.pad(2),
          format=c.format(),
        )
      })
    "MaxPool" =>
      one(c => {
        c
        .input(0)
        .max_pool(
          c.window("ksize", 2),
          strides=c.window("strides", 2),
          pad=c.pad(2),
          format=c.format(),
        )
      })
    "MaxPoolWithArgmax" =>
      two(c => {
        c
        .input(0)
        .max_pool_with_argmax(
          c.window("ksize", 2),
          strides=c.window("strides", 2),
          pad=c.pad(2),
          include_batch_in_index=c.flag("include_batch_in_index"),
        )
      })
    "AvgPool3D" =>
      one(c => {
        c
        .input(0)
        .avg_pool3d(
          c.window("ksize", 3),
          strides=c.window("strides", 3),
          pad=c.pad(3),
          format=c.format(),
        )
      })
    "MaxPool3D" =>
      one(c => {
        c
        .input(0)
        .max_pool3d(
          c.window("ksize", 3),
          strides=c.window("strides", 3),
          pad=c.pad(3),
          format=c.format(),
        )
      })
    "Dilation2D" =>
      one(c => {
        c
        .input(0)
        .dilation2d(
          c.input(1),
          strides=c.window("strides", 2),
          pad=c.pad(2),
          dilations=c.window("rates", 2),
        )
      })
    "FusedBatchNorm" | "FusedBatchNormV2" | "FusedBatchNormV3" =>
      one(c => {
        let epsilon = c.number("epsilon", default=0.001)
        batch_norm(c, c.input(0), c.inputs(start=1, end=5), epsilon)
      })
    "LRN" =>
      one(c => {
        c
        .input(0)
        .local_response_normalization(
          depth_radius=c.int("depth_radius", default=5),
          bias=c.number("bias", default=1),
          alpha=c.number("alpha", default=1),
          beta=c.number("beta", default=0.5),
        )
      })
    "Softmax" => unary(x => x.softmax())
    "LogSoftmax" => unary(x => x.log_softmax())
    // Parts of tensors
    "Concat" =>
      one(c => {
        let axis = c.int_at(0)
        @tf.concat(c.inputs(start=1), axis~)
      })
    "ConcatV2" =>
      one(c => {
        let n = c.length() - 1
        @tf.concat(c.inputs(end=n), axis=c.int_at(n))
      })
    "Gather" => binary((x, indices) => x.gather(indices, axis=0))
    "GatherV2" =>
      one(c => {
        let axis = if c.length() > 2 { c.int_at(2) } else { 0 }
        c.input(0).gather(c.input(1), axis~, batch_dims=c.int("batch_dims"))
      })
    "GatherNd" => binary((x, indices) => x.gather_nd(indices))
    "Reverse" =>
      one(c => {
        let axis = []
        for i, flag in c.ints_at(1) {
          if flag != 0 {
            axis.push(i)
          }
        }
        c.input(0).reverse(axis~)
      })
    "ReverseV2" => one(c => c.input(0).reverse(axis=c.ints_at(1)))
    "Slice" => one(c => c.input(0).slice(c.ints_at(1), c.ints_at(2)))
    "StridedSlice" =>
      one(c => {
        let (begin, end) = (c.ints_at(1), c.ints_at(2))
        c
        .input(0)
        .strided_slice(
          begin,
          end,
          strides=c.ints_at(3),
          begin_mask=c.int("begin_mask"),
          end_mask=c.int("end_mask"),
          ellipsis_mask=c.int("ellipsis_mask"),
          new_axis_mask=c.int("new_axis_mask"),
          shrink_axis_mask=c.int("shrink_axis_mask"),
        )
      })
    "Pack" => one(pack)
    "Unpack" => Some(c => tensors(c.input(0).unstack(axis=c.int("axis"))))
    "Tile" => one(c => c.input(0).tile(c.ints_at(1)))
    "Split" =>
      Some(c => {
        let axis = c.int_at(0)
        tensors(c.input(1).split(c.int("num_split", default=1), axis~))
      })
    "SplitV" => Some(split_sizes)
    "ScatterNd" =>
      one(c => @tf.scatter_nd(c.input(0), c.input(1), c.ints_at(2)))
    "SparseToDense" =>
      one(c => {
        let shape = c.ints_at(1)
        let default_value = if c.length() > 3 { c.number_at(3) } else { 0 }
        @tf.sparse_to_dense(c.input(0), c.input(2), shape, default_value~)
      })
    "TensorScatterUpdate" =>
      one(c => c.input(0).tensor_scatter_update(c.input(1), c.input(2)))
    // Shapes and types
    "Cast" => one(c => c.input(0).cast(c.dtype("DstT").unwrap_or(F32)))
    "ExpandDims" => one(c => c.input(0).expand_dims(axis=c.int_at(1)))
    "MirrorPad" =>
      one(c => {
        let symmetric = c.text("mode").to_lower() == "symmetric"
        c.input(0).mirror_pad(c.pairs_at(1), symmetric~)
      })
    "Pad" => one(c => c.input(0).pad(c.pairs_at(1)))
    "PadV2" => one(c => c.input(0).pad(c.pairs_at(1), value=c.number_at(2)))
    "Reshape" => one(c => c.input(0).reshape(c.ints_at(1)))
    "EnsureShape" =>
      one(c => {
        let x = c.input(0)
        merge_shapes(c.shape_at(1), Some(x.shape)) |> ignore
        x
      })
    "Squeeze" =>
      one(c => {
        let axis = match c.ints("squeeze_dims") {
          [] => c.ints("axis")
          axis => axis
        }
        if axis.is_empty() {
          c.input(0).squeeze()
        } else {
          c.input(0).squeeze(axis~)
        }
      })
    "SpaceToBatchND" =>
      one(c => c.input(0).space_to_batch_nd(c.ints_at(1), c.pairs_at(2)))
    "BatchToSpaceND" =>
      one(c => c.input(0).batch_to_space_nd(c.ints_at(1), c.pairs_at(2)))
    "DepthToSpace" =>
      one(c => c.input(0).depth_to_space(c.int("block_size"), format=c.format()))
    "BroadcastTo" => one(c => c.input(0).broadcast_to(c.ints_at(1)))
    "BroadcastArgs" => one(broadcast_args)
    // The graph itself
    "Identity"
    | "StopGradient"
    | "Snapshot"
    | "PlaceholderWithDefault"
    // Quantization only matters for training.
    | "FakeQuantWithMinMaxVars"
    | "Enter"
    | "Exit"
    | "NextIteration"
    | "LoopCond" => Some(c => [c.item(0)])
    "IdentityN" => Some(c => c.items.copy())
    "Shape" => unary(x => ints_tensor(x.shape))
    "ShapeN" => Some(c => tensors(c.inputs().map(x => ints_tensor(x.shape))))
    "Size" => unary(x => @tf.tensor(x.size()))
    "Rank" => unary(x => @tf.tensor(x.rank()))
    "NoOp" => one(_ => @tf.scalar(1))
    "Print" => one(print)
    // Images
    "ResizeBilinear" =>
      one(c => {
        let align_corners = c.flag("align_corners")
        let half_pixel_centers = c.flag("half_pixel_centers")
        c
        .input(0)
        .resize_bilinear(c.size_at(1), align_corners~, half_pixel_centers~)
      })
    "ResizeNearestNeighbor" =>
      one(c => {
        let align_corners = c.flag("align_corners")
        let half_pixel_centers = c.flag("half_pixel_centers")
        c
        .input(0)
        .resize_nearest_neighbor(
          c.size_at(1),
          align_corners~,
          half_pixel_centers~,
        )
      })
    "CropAndResize" =>
      one(c => {
        c
        .input(0)
        .crop_and_resize(
          c.input(1),
          c.input(2),
          c.size_at(3),
          interpolation=c.interpolation("method"),
          extrapolation_value=c.number("extrapolation_value"),
        )
      })
    "ImageProjectiveTransformV3" => one(transform)
    // Results of a size that depends on the values
    "NonMaxSuppressionV2"
    | "NonMaxSuppressionV3"
    | "NonMaxSuppressionV4"
    | "NonMaxSuppressionV5" => Some(non_max_suppression)
    "Where" => one(c => c.host_input(0).cast(Bool).where_indices())
    "ListDiff" => two(c => c.host_input(0).setdiff1d(c.host_input(1)))
    "LowerBound" => binary((a, b) => @tf.lower_bound(a, b))
    "UpperBound" => binary((a, b) => @tf.upper_bound(a, b))
    "TopKV2" => two(c => c.input(0).topk(k=c.int_at(1)))
    "Unique" => two(c => c.host_input(0).flatten().unique())
    "UniqueV2" =>
      two(c => {
        let x = c.host_input(0)
        match c.ints_at(1) {
          [axis, ..] => x.unique(axis~)
          [] => x.unique()
        }
      })
    // Fourier transforms
    "FFT" => unary(x => x.fft())
    "IFFT" => unary(x => x.ifft())
    "RFFT" =>
      one(c => {
        if c.length() > 1 {
          c.input(0).rfft(fft_length=c.int_at(1))
        } else {
          c.input(0).rfft()
        }
      })
    "IRFFT" =>
      one(c => {
        let r = c.input(0).irfft()
        if c.length() > 1 && c.int_at(1) != r.shape[r.rank() - 1] {
          raise @tf.TfError::Unsupported(
            "the length \{c.int_at(1)} is not twice that of the input minus 2",
          )
        }
        r
      })
    // Sparse and ragged tensors
    "SparseFillEmptyRows" =>
      Some(c => {
        let xs = c.host_inputs()
        parts(@tf.sparse_fill_empty_rows(xs[0], xs[1], xs[2], xs[3]))
      })
    "SparseReshape" =>
      two(c => {
        let xs = c.host_inputs()
        @tf.sparse_reshape(xs[0], xs[1], xs[2])
      })
    "SparseSegmentMean" =>
      one(c => {
        let xs = c.host_inputs()
        @tf.sparse_segment_mean(xs[0], xs[1], xs[2])
      })
    "SparseSegmentSum" =>
      one(c => {
        let xs = c.host_inputs()
        @tf.sparse_segment_sum(xs[0], xs[1], xs[2])
      })
    "RaggedGather" =>
      Some(c => {
        let xs = c.host_inputs()
        let n = xs.length()
        guard n > 2 else {
          raise @tf.TfError::InvalidArgument(
            "paramsNestedSplits must be non empty",
          )
        }
        let ragged : @tf.Ragged = {
          splits: xs[:n - 2].to_owned(),
          values: xs[n - 2],
        }
        parts(ragged.gather(xs[n - 1]))
      })
    "RaggedRange" =>
      Some(c => {
        let xs = c.host_inputs()
        parts(@tf.ragged_range(xs[0], xs[1], xs[2]))
      })
    "RaggedTensorToTensor" => one(ragged_to_dense)
    // Strings
    "StaticRegexReplace" =>
      one(c => {
        c
        .input(0)
        .regex_replace(
          c.text("pattern"),
          c.text("rewrite"),
          all=c.flag("replace_global", default=true),
        )
      })
    "StringNGrams" =>
      Some(c => {
        parts(
          @tf.string_n_grams(
            c.input(0),
            c.host_input(1),
            separator=c.text("separator"),
            widths=c.ints("ngram_widths"),
            left_pad=c.text("left_pad"),
            right_pad=c.text("right_pad"),
            pad_width=c.int("pad_width"),
            preserve_short=c.flag("preserve_short_sequences"),
          ),
        )
      })
    "StringSplit" =>
      Some(c => {
        let skip_empty = c.flag("skip_empty", default=true)
        let delimiter = c.input(1).strings()
        let delimiter = delimiter.get(0).unwrap_or("")
        parts(c.input(0).string_split(delimiter, skip_empty~))
      })
    "StringToHashBucketFast" =>
      one(c => c.input(0).string_to_hash_bucket_fast(c.int("num_buckets")))
    _ => find_list_op(name)
  }
}

///|
fn OpCall::host_inputs(self : OpCall) -> Array[@tf.Tensor] raise {
  Array::makei(self.length(), i => self.host_input(i))
}

///|
/// The size of an image.
fn OpCall::size_at(self : OpCall, i : Int32) -> (Int32, Int32) raise {
  guard self.ints_at(i) is [height, width] else {
    raise @tf.TfError::InvalidArgument("the size of an image has 2 elements")
  }
  (height, width)
}

///|
fn OpCall::interpolation(self : OpCall, key : String) -> @tf.Interpolation {
  if self.text(key).to_lower() == "nearest" {
    Nearest
  } else {
    Bilinear
  }
}

///|
fn OpCall::format(self : OpCall) -> @tf.DataFormat {
  match self.text("data_format").to_upper() {
    "NCHW" | "NCDHW" | "NCW" => ChannelsFirst
    _ => ChannelsLast
  }
}

///|
/// The part of an attribute with a number for every dimension that is about the
/// spatial ones.
fn OpCall::window(
  self : OpCall,
  key : String,
  rank : Int32,
) -> Array[Int32] raise @tf.TfError {
  let all = self.ints(key)
  if all.is_empty() {
    return Array::make(rank, 1)
  }
  guard all.length() == rank + 2 else {
    raise InvalidArgument("\{key} should have \{rank + 2} elements")
  }
  let first = if self.format() == ChannelsFirst { 2 } else { 1 }
  guard all[0] == 1 && all[if first == 2 { 1 } else { rank + 1 }] == 1 else {
    raise Unsupported(
      "\{key} must be 1 for batches and channels, but is \{show(Some(all))}",
    )
  }
  all[first:first + rank].to_owned()
}

///|
fn OpCall::pad(self : OpCall, rank : Int32) -> @tf.Pad raise @tf.TfError {
  match self.text("padding").to_lower() {
    "same" => Same
    "explicit" => {
      let all = self.ints("explicit_paddings")
      guard all.length() == 2 * (rank + 2) else {
        raise InvalidArgument(
          "explicit_paddings should have \{2 * (rank + 2)} elements",
        )
      }
      let first = if self.format() == ChannelsFirst { 2 } else { 1 }
      Explicit(
        Array::makei(rank, i => (all[2 * (first + i)], all[2 * (first + i) + 1])),
      )
    }
    _ => Valid
  }
}

///|
fn conv2d(c : OpCall) -> @tf.Tensor raise {
  c
  .input(0)
  .conv2d(
    c.input(1),
    strides=c.window("strides", 2),
    pad=c.pad(2),
    dilations=c.window("dilations", 2),
    format=c.format(),
  )
}

///|
fn depthwise_conv2d(c : OpCall) -> @tf.Tensor raise {
  c
  .input(0)
  .depthwise_conv2d(
    c.input(1),
    strides=c.window("strides", 2),
    pad=c.pad(2),
    dilations=c.window("dilations", 2),
    format=c.format(),
  )
}

///|
/// Gives a vector with an element per channel a shape that broadcasts to `x`.
fn OpCall::per_channel(
  self : OpCall,
  x : @tf.Tensor,
  v : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  if self.format() == ChannelsFirst && v.rank() == 1 && x.rank() > 2 {
    v.reshape([v.size()] + Array::make(x.rank() - 2, 1))
  } else {
    v
  }
}

///|
fn add_bias(
  c : OpCall,
  x : @tf.Tensor,
  bias : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  x.add(c.per_channel(x, bias))
}

///|
/// `args` are the scale, offset, mean and variance.
fn batch_norm(
  c : OpCall,
  x : @tf.Tensor,
  args : Array[@tf.Tensor],
  epsilon : Double,
) -> @tf.Tensor raise @tf.TfError {
  guard args is [scale, offset, mean, variance] else {
    raise InvalidArgument("batch normalization needs 4 arguments")
  }
  guard mean.size() > 0 && !c.flag("is_training") else {
    raise Unsupported("batch normalization is only supported for inference")
  }
  let v = (x_ : @tf.Tensor) => {
    // Without the batch dimension of the normalized tensor.
    let v = c.per_channel(x, x_)
    if v.rank() > 1 {
      v.expand_dims()
    } else {
      v
    }
  }
  x.batch_norm(v(mean), v(variance), offset=v(offset), scale=v(scale), epsilon~)
}

///|
/// Applies the operations that were fused into the one that computed `x`.
fn fused(c : OpCall, x : @tf.Tensor) -> @tf.Tensor raise {
  let mut x = x
  let mut next = 2
  let arg = () => {
    next += 1
    c.input(next - 1)
  }
  for op in c.texts("fused_ops") {
    x = match op.to_lower() {
      "biasadd" => add_bias(c, x, arg())
      "fusedbatchnorm" => {
        let args = c.inputs(start=next, end=next + 4)
        next += 4
        batch_norm(c, x, args, c.number("epsilon", default=0.0001))
      }
      "relu" => x.relu()
      "relu6" => x.relu6()
      "elu" => x.elu()
      "sigmoid" => x.sigmoid()
      "tanh" => x.tanh()
      "prelu" => x.prelu(arg())
      "leakyrelu" =>
        x.leaky_relu(alpha=c.number("leakyrelu_alpha", default=0.2))
      op => raise @tf.TfError::Unsupported("Unknown fused operation \{op}")
    }
  }
  x
}

///|
fn select(c : OpCall) -> @tf.Tensor raise {
  let (condition, a) = (c.input(0), c.input(1))
  // A vector selects whole rows, but not in the second version.
  let condition = if c.op == "Select" && condition.rank() == 1 && a.rank() > 1 {
    condition.reshape(condition.shape + Array::make(a.rank() - 1, 1))
  } else {
    condition
  }
  condition.where_(a, c.input(2))
}

///|
fn fill(c : OpCall) -> @tf.Tensor raise {
  let shape = c.ints_at(0)
  let value = c.host_input(1)
  if value.dtype == Str {
    let size = shape.fold(init=1, (a, b) => a * b)
    @tf.string_tensor(Array::make(size, value.strings()[0]), shape~)
  } else {
    @tf.fill(shape, c.number_at(1), dtype=value.dtype)
  }
}

///|
fn one_hot(c : OpCall) -> @tf.Tensor raise {
  let (depth, on, off) = (c.int_at(1), c.number_at(2), c.number_at(3))
  let r = c.input(0).one_hot(depth, on~, off~, dtype=c.input(2).dtype)
  let last = r.rank() - 1
  let axis = c.int("axis", default=-1)
  if axis < 0 || axis == last {
    return r
  }
  // Move the last axis.
  let perm = Array::makei(last, i => i)
  perm.insert(axis, last)
  r.transpose(perm~)
}

///|
fn pack(c : OpCall) -> @tf.Tensor raise {
  let xs = c.inputs()
  let shape = c.input(0).shape
  let squeezed = shape.filter(d => d != 1)
  let xs = xs.map(x => {
    if x.shape == shape {
      x
    } else if x.shape.filter(d => d != 1) == squeezed {
      x.reshape(shape)
    } else {
      raise @tf.TfError::ShapeMismatch("the input tensors shape does not match")
    }
  })
  @tf.stack(xs, axis=c.int("axis"))
}

///|
fn split_sizes(c : OpCall) -> Array[Item] raise {
  let x = c.input(0)
  let sizes = c.ints_at(1)
  let axis = c.int_at(2)
  let axis = if axis < 0 { axis + x.rank() } else { axis }
  // One of them can be -1 for the rest.
  let known = sizes.fold(init=0, (sum, n) => if n < 0 { sum } else { sum + n })
  let sizes = sizes.map(n => if n < 0 { x.shape[axis] - known } else { n })
  tensors(x.split_sizes(sizes, axis~))
}

///|
fn broadcast_args(c : OpCall) -> @tf.Tensor raise {
  let (a, b) = (c.ints_at(0), c.ints_at(1))
  let n = if a.length() > b.length() { a.length() } else { b.length() }
  let dimension = (s : Array[Int32], i : Int32) => {
    let i = i - (n - s.length())
    if i < 0 {
      1
    } else {
      s[i]
    }
  }
  let r = Array::makei(n, i => {
    let (x, y) = (dimension(a, i), dimension(b, i))
    guard x == y || x == 1 || y == 1 else {
      raise @tf.TfError::ShapeMismatch(
        "Shapes \{show(Some(a))} and \{show(Some(b))} cannot be broadcast",
      )
    }
    if x == 1 {
      y
    } else {
      x
    }
  })
  ints_tensor(r)
}

///|
fn print(c : OpCall) -> @tf.Tensor raise {
  let data = Array::makei(c.length() - 1, i => c.host_input(i + 1))
  println(c.text("message"))
  let summarize = c.int("summarize", default=3)
  for x in data {
    let values = if x.dtype == Str {
      x.strings()
    } else {
      x.data().map(x => x.to_string())
    }
    println(values.iter().take(summarize).collect().join(", "))
  }
  c.input(0)
}

///|
fn transform(c : OpCall) -> @tf.Tensor raise {
  let fill_mode : @tf.FillMode = match c.text("fill_mode").to_lower() {
    "reflect" => Reflect
    "wrap" => Wrap
    "nearest" => Nearest
    _ => Constant
  }
  c
  .input(0)
  .transform(
    c.input(1),
    interpolation=c.interpolation("interpolation"),
    fill_mode~,
    fill_value=if c.length() > 3 { c.number_at(3) } else { 0 },
    size=c.size_at(2),
  )
}

///|
fn non_max_suppression(c : OpCall) -> Array[Item] raise {
  let (boxes, scores) = (c.host_input(0), c.host_input(1))
  let limit = c.int_at(2)
  let iou_threshold = c.number_at(3)
  let score_threshold = if c.length() > 4 { c.number_at(4) } else { -1.0 / 0.0 }
  match c.op {
    "NonMaxSuppressionV4" if c.flag("pad_to_max_output_size") => {
      let (indices, count) = @tf.non_max_suppression_padded(
        boxes,
        scores,
        limit,
        iou_threshold~,
        score_threshold~,
      )
      [Tensor(indices), Tensor(count)]
    }
    "NonMaxSuppressionV5" => {
      let (indices, scores) = @tf.non_max_suppression_with_score(
        boxes,
        scores,
        limit,
        iou_threshold~,
        score_threshold~,
        soft_nms_sigma=c.number_at(5),
      )
      tensors([indices, scores, @tf.tensor(indices.size())])
    }
    _ => {
      let indices = @tf.non_max_suppression(
        boxes,
        scores,
        limit,
        iou_threshold~,
        score_threshold~,
      )
      tensors([indices, @tf.tensor(indices.size())])
    }
  }
}

///|
fn ragged_to_dense(c : OpCall) -> @tf.Tensor raise {
  let xs = c.host_inputs()
  let types = c.texts("row_partition_types")
  guard types.length() == xs.length() - 3 else {
    raise @tf.TfError::InvalidArgument(
      "there must be a type for every partition",
    )
  }
  let partitions = types.mapi((i, name) => {
    let partition : @tf.Partition = match name {
      "FIRST_DIM_SIZE" => FirstDimSize
      "VALUE_ROWIDS" => ValueRowIds
      "ROW_SPLITS" => RowSplits
      _ =>
        raise @tf.TfError::Unsupported("Cannot handle partition type \{name}")
    }
    (partition, xs[3 + i])
  })
  match c.shape_at(0) {
    Some(shape) =>
      @tf.ragged_to_dense(xs[1], partitions, shape~, default_value=xs[2])
    None => @tf.ragged_to_dense(xs[1], partitions, default_value=xs[2])
  }
}
