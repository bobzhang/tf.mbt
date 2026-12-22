// Convolutions, pooling, normalization and other neural network building blocks.

///|
/// Repeats a single number for every spatial dimension.
fn per_dim(xs : Array[Int32], n : Int32) -> Array[Int32] {
  if xs is [x] {
    Array::make(n, x)
  } else {
    xs
  }
}

///|
/// Runs `f` on a batch, adding and removing the batch dimension if `x` lacks it.
fn batched(
  x : Tensor,
  rank : Int32,
  what : String,
  f : (Tensor) -> Tensor raise TfError,
) -> Tensor raise TfError {
  if x.rank() == rank {
    f(x)
  } else if x.rank() == rank - 1 {
    f(x.expand_dims()).squeeze(axis=[0])
  } else {
    raise ShapeMismatch(
      "Error in \{what}: input must be rank \{rank - 1} or \{rank}, but got rank \{x.rank()}.",
    )
  }
}

///|
fn conv_nd(
  x : Tensor,
  filter : Tensor,
  n : Int32,
  strides : Array[Int32],
  pad : Pad,
  dilations : Array[Int32],
  format : DataFormat,
  rounding : Rounding?,
) -> Tensor raise TfError {
  let what = "conv\{n}d"
  let filter = filter.to_float()
  batched(x.to_float(), n + 2, what, x => {
    guard filter.rank() == n + 2 else {
      raise ShapeMismatch(
        "Error in \{what}: filter must be rank \{n + 2}, but got rank \{filter.rank()}.",
      )
    }
    let c = x.shape[if format == ChannelsLast { n + 1 } else { 1 }]
    guard c == filter.shape[n] else {
      raise ShapeMismatch(
        "Error in \{what}: depth of input (\{c}) must match input depth for filter \{filter.shape[n]}.",
      )
    }
    let info = ConvInfo::new(
      x.shape,
      filter.shape,
      strides=per_dim(strides, n),
      dilations=per_dim(dilations, n),
      pad~,
      rounding?,
      format~,
    )
    run1(Conv(info), [x, filter])
  })
}

///|
/// Convolves sequences `[batch, width, in_channels]` (or a single one) with a filter
/// `[width, in_channels, out_channels]`.
pub fn Tensor::conv1d(
  self : Tensor,
  filter : Tensor,
  stride~ : Int32 = 1,
  pad~ : Pad = Valid,
  dilation~ : Int32 = 1,
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    guard filter.rank() == 3 else {
      raise TfError::ShapeMismatch(
        "Error in conv1d: filter must be rank 3, but got rank \{filter.rank()}.",
      )
    }
    batched(self, 3, "conv1d", x => {
      // A convolution over images of height 1.
      let at = if format == ChannelsLast { 1 } else { 2 }
      let pad : Pad = match pad {
        Num(p) => Explicit([(0, 0), (p, p)])
        Explicit(ps) => Explicit([(0, 0)] + ps)
        p => p
      }
      conv_nd(
        x.expand_dims(axis=at),
        filter.expand_dims(),
        2,
        [1, stride],
        pad,
        [1, dilation],
        format,
        rounding,
      ).squeeze(axis=[at])
    })
  })
}

///|
/// Convolves images `[batch, height, width, in_channels]` (or a single one) with a
/// filter `[height, width, in_channels, out_channels]`.
pub fn Tensor::conv2d(
  self : Tensor,
  filter : Tensor,
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => conv_nd(self, filter, 2, strides, pad, dilations, format, rounding))
}

///|
/// Convolves volumes `[batch, depth, height, width, in_channels]` (or a single one)
/// with a filter `[depth, height, width, in_channels, out_channels]`.
pub fn Tensor::conv3d(
  self : Tensor,
  filter : Tensor,
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
) -> Tensor raise TfError {
  tidy(() => conv_nd(self, filter, 3, strides, pad, dilations, format, None))
}

///|
fn conv_transpose_nd(
  x : Tensor,
  filter : Tensor,
  out_shape : Array[Int32],
  n : Int32,
  strides : Array[Int32],
  pad : Pad,
  dilations : Array[Int32],
  format : DataFormat,
) -> Tensor raise TfError {
  let filter = filter.to_float()
  let out_shape = if out_shape.length() == n + 1 {
    [1] + out_shape
  } else {
    out_shape
  }
  batched(x.to_float(), n + 2, "conv\{n}d_transpose", x => {
    let info = ConvInfo::new(
      out_shape,
      filter.shape,
      strides=per_dim(strides, n),
      dilations=per_dim(dilations, n),
      pad~,
      format~,
    )
    let c = out_shape[if format == ChannelsLast { n + 1 } else { 1 }]
    guard info.out_shape == x.shape && c == filter.shape[n] else {
      raise ShapeMismatch(
        "Error in conv\{n}d_transpose: a filter \{show_shape(filter.shape)} can not produce \{show_shape(out_shape)} from input \{show_shape(x.shape)}",
      )
    }
    run1(ConvBackpropInput(info), [x, filter])
  })
}

///|
/// The transpose ("deconvolution") of `conv2d`, with a filter
/// `[height, width, out_channels, in_channels]`. `out_shape` is needed since several
/// sizes are possible.
pub fn Tensor::conv2d_transpose(
  self : Tensor,
  filter : Tensor,
  out_shape : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
) -> Tensor raise TfError {
  tidy(() => {
    conv_transpose_nd(
      self, filter, out_shape, 2, strides, pad, dilations, format,
    )
  })
}

///|
/// The transpose of `conv3d`, with a filter
/// `[depth, height, width, out_channels, in_channels]`.
pub fn Tensor::conv3d_transpose(
  self : Tensor,
  filter : Tensor,
  out_shape : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
) -> Tensor raise TfError {
  tidy(() => {
    conv_transpose_nd(
      self,
      filter,
      out_shape,
      3,
      strides,
      pad,
      [1],
      ChannelsLast,
    )
  })
}

///|
/// Convolves every channel separately, with a filter
/// `[height, width, in_channels, multiplier]`. The result has
/// `in_channels * multiplier` channels.
pub fn Tensor::depthwise_conv2d(
  self : Tensor,
  filter : Tensor,
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    let filter = filter.to_float()
    batched(self.to_float(), 4, "depthwise_conv2d", x => {
      let c = x.shape[if format == ChannelsLast { 3 } else { 1 }]
      guard filter.rank() == 4 && filter.shape[2] == c else {
        raise TfError::ShapeMismatch(
          "Error in depthwise_conv2d: number of input channels (\{c}) must match the in_channels dimension in filter \{show_shape(filter.shape)}.",
        )
      }
      let info = ConvInfo::new(
        x.shape,
        filter.shape,
        strides=per_dim(strides, 2),
        dilations=per_dim(dilations, 2),
        pad~,
        rounding?,
        depthwise=true,
        format~,
      )
      run1(DepthwiseConv(info), [x, filter])
    })
  })
}

///|
/// A depthwise convolution followed by a 1x1 convolution mixing the channels.
pub fn Tensor::separable_conv2d(
  self : Tensor,
  depthwise_filter : Tensor,
  pointwise_filter : Tensor,
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
) -> Tensor raise TfError {
  tidy(() => {
    self
    .depthwise_conv2d(depthwise_filter, strides~, pad~, dilations~, format~)
    .conv2d(pointwise_filter, format~)
  })
}

///|
fn pool_nd(
  x : Tensor,
  n : Int32,
  window : Array[Int32],
  strides : Array[Int32]?,
  pad : Pad,
  dilations : Array[Int32],
  format : DataFormat,
  rounding : Rounding?,
  kernel : (ConvInfo) -> Kernel,
) -> Tensor raise TfError {
  batched(x, n + 2, "pool", x => {
    let window = per_dim(window, n)
    let info = ConvInfo::pool(
      x.shape,
      window,
      strides=per_dim(strides.unwrap_or(window), n),
      dilations=per_dim(dilations, n),
      pad~,
      rounding?,
      format~,
    )
    run1(kernel(info), [x])
  })
}

///|
/// The largest element of every window. Windows do not overlap unless `strides` says
/// otherwise.
pub fn Tensor::max_pool(
  self : Tensor,
  window : Array[Int32],
  strides? : Array[Int32],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    pool_nd(self, 2, window, strides, pad, dilations, format, rounding, i => {
      MaxPool(i)
    })
  })
}

///|
/// The mean of every window; padding is not counted.
pub fn Tensor::avg_pool(
  self : Tensor,
  window : Array[Int32],
  strides? : Array[Int32],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    pool_nd(
      self.to_float(),
      2,
      window,
      strides,
      pad,
      dilations,
      format,
      rounding,
      i => AvgPool(i),
    )
  })
}

///|
pub fn Tensor::max_pool3d(
  self : Tensor,
  window : Array[Int32],
  strides? : Array[Int32],
  pad~ : Pad = Valid,
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    pool_nd(self, 3, window, strides, pad, [1], format, rounding, i => {
      MaxPool(i)
    })
  })
}

///|
pub fn Tensor::avg_pool3d(
  self : Tensor,
  window : Array[Int32],
  strides? : Array[Int32],
  pad~ : Pad = Valid,
  format~ : DataFormat = ChannelsLast,
  rounding? : Rounding,
) -> Tensor raise TfError {
  tidy(() => {
    pool_nd(self.to_float(), 3, window, strides, pad, [1], format, rounding, i => {
      AvgPool(i)
    })
  })
}

///|
/// Like `max_pool`, but also returns the flat position of every maximum.
pub fn Tensor::max_pool_with_argmax(
  self : Tensor,
  window : Array[Int32],
  strides? : Array[Int32],
  pad~ : Pad = Valid,
  include_batch_in_index~ : Bool = false,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let window = per_dim(window, 2)
    let info = ConvInfo::pool(
      self.shape,
      window,
      strides=per_dim(strides.unwrap_or(window), 2),
      dilations=[1, 1],
      pad~,
    )
    let r = run(MaxPoolWithArgmax(info, include_batch=include_batch_in_index), [
      self,
    ])
    (r[0], r[1])
  })
}

///|
/// Grayscale dilation: the largest sum of a window and the filter
/// `[height, width, channels]`.
pub fn Tensor::dilation2d(
  self : Tensor,
  filter : Tensor,
  strides~ : Array[Int32] = [1],
  pad~ : Pad = Valid,
  dilations~ : Array[Int32] = [1],
) -> Tensor raise TfError {
  tidy(() => {
    batched(self, 4, "dilation2d", x => {
      guard filter.rank() == 3 && filter.shape[2] == x.shape[3] else {
        raise TfError::ShapeMismatch(
          "Error in dilation2d: input and filter must have the same depth: \{show_shape(x.shape)} vs \{show_shape(filter.shape)}",
        )
      }
      let info = ConvInfo::pool(
        x.shape,
        [filter.shape[0], filter.shape[1]],
        strides=per_dim(strides, 2),
        dilations=per_dim(dilations, 2),
        pad~,
      )
      run1(Dilation2D(info), [x, filter])
    })
  })
}

///|
/// Normalizes with the given statistics: `(x - mean) / sqrt(variance) * scale +
/// offset`. They have one value per channel (the last dimension), or the shape of
/// the input.
pub fn Tensor::batch_norm(
  self : Tensor,
  mean : Tensor,
  variance : Tensor,
  offset? : Tensor,
  scale? : Tensor,
  epsilon~ : Double = 0.001,
) -> Tensor raise TfError {
  tidy(() => {
    let x = self.to_float()
    let offset = match offset {
      Some(o) => o
      None => zeros(mean.shape)
    }
    let scale = match scale {
      Some(s) => s
      None => ones(mean.shape)
    }
    for t in [mean, variance, offset, scale] {
      // The kernel cycles through the statistics, which is only right for suffixes.
      let r = t.rank()
      guard r <= x.rank() && t.shape == x.shape[x.rank() - r:].to_owned() else {
        raise TfError::ShapeMismatch(
          "Error in batch_norm: statistics of shape \{show_shape(t.shape)} do not match input \{show_shape(x.shape)}",
        )
      }
    }
    run1(BatchNorm(epsilon~), [x, mean, variance, offset, scale])
  })
}

///|
/// Divides every element by a function of its neighbors across channels.
pub fn Tensor::local_response_normalization(
  self : Tensor,
  depth_radius~ : Int32 = 5,
  bias~ : Double = 1,
  alpha~ : Double = 1,
  beta~ : Double = 0.5,
) -> Tensor raise TfError {
  tidy(() => {
    batched(self.to_float(), 4, "local_response_normalization", x => {
      run1(LRN(depth_radius~, bias~, alpha~, beta~), [x])
    })
  })
}

///|
/// Applies `f`, which works on the last axis, to another one.
fn on_last_axis(
  x : Tensor,
  axis : Int32,
  f : (Tensor) -> Tensor raise TfError,
) -> Tensor raise TfError {
  if x.rank() == 0 {
    return f(x.reshape([1])).reshape([])
  }
  let axis = normalize_axis(axis, x.rank())
  if axis == x.rank() - 1 {
    return f(x)
  }
  let perm = Array::makei(x.rank(), i => i)
  perm.swap(axis, x.rank() - 1)
  f(x.transpose(perm~)).transpose(perm~)
}

///|
/// Exponentials scaled to sum up to 1 along `axis`.
pub fn Tensor::softmax(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TfError {
  tidy(() => on_last_axis(self.to_float(), axis, x => run1(Softmax, [x])))
}

///|
/// The logarithm of `softmax`, computed accurately.
pub fn Tensor::log_softmax(
  self : Tensor,
  axis~ : Int32 = -1,
) -> Tensor raise TfError {
  tidy(() => on_last_axis(self.to_float(), axis, x => run1(LogSoftmax, [x])))
}

///|
/// Sets random elements to 0 with probability `rate`, scaling the others up to keep
/// the expected sum. Dimensions of size 1 in `noise_shape` are dropped as a whole.
pub fn Tensor::dropout(
  self : Tensor,
  rate : Double,
  noise_shape~ : Array[Int32] = self.shape,
  seed? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    guard rate >= 0 && rate < 1 else {
      raise TfError::InvalidArgument(
        "rate must be a float in the range [0, 1), but got \{rate}.",
      )
    }
    if rate == 0 {
      return self.clone()
    }
    let keep = 1.0 - rate
    self.mul(random_uniform(noise_shape, seed?).add(keep).floor().div(keep))
  })
}

///|
/// One step of a basic LSTM cell. Returns the new cell state and output.
pub fn basic_lstm_cell(
  forget_bias : Double,
  kernel : Tensor,
  bias : Tensor,
  data : Tensor,
  c : Tensor,
  h : Tensor,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let gates = concat([data, h], axis=1)
      .mat_mul(kernel)
      .add(bias)
      .split(4, axis=1)
    let next_c = gates[0]
      .sigmoid()
      .mul(gates[1].tanh())
      .add(c.mul(gates[2].add(forget_bias).sigmoid()))
    (next_c, next_c.tanh().mul(gates[3].sigmoid()))
  })
}

///|
/// One step of several cells, such as `basic_lstm_cell` with its weights. Each of them
/// gets the output of the previous one, and the first one gets `data`. Returns the new
/// cell states and outputs.
pub fn multi_rnn_cell(
  cells : Array[(Tensor, Tensor, Tensor) -> (Tensor, Tensor) raise TfError],
  data : Tensor,
  c : Array[Tensor],
  h : Array[Tensor],
) -> (Array[Tensor], Array[Tensor]) raise TfError {
  guard c.length() == cells.length() && h.length() == cells.length() else {
    raise TfError::InvalidArgument(
      "multi_rnn_cell needs a state and an output for each of the \{cells.length()} cells",
    )
  }
  tidy(() => {
    let states = []
    let outputs = []
    let mut input = data
    for i, cell in cells {
      let (state, output) = cell(input, c[i], h[i])
      states.push(state)
      outputs.push(output)
      input = output
    }
    (states, outputs)
  })
}

///|
/// Exponential moving average of `v` and `x`. Passing the `step` number corrects the
/// bias of an average that started at 0.
pub fn moving_average(
  v : Tensor,
  x : Tensor,
  decay : Double,
  step? : Int32,
) -> Tensor raise TfError {
  tidy(() => {
    let update = x.sub(v).mul(1.0 - decay)
    match step {
      Some(step) => v.add(update.div(1.0 - @math.pow(decay, step.to_double())))
      None => v.add(update)
    }
  })
}
