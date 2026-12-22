// Convolution and pooling. Images are `[batch, height, width, channels]`.

///|
fn repeated(xs : Array[Int32], n : Int32) -> Array[Int32] {
  if xs is [x] {
    Array::make(n, x)
  } else {
    xs
  }
}

///|
/// The output size of a convolution or pooling along one dimension.
fn window_size(
  n : Int32,
  window : Int32,
  stride : Int32,
  dilation : Int32,
  pad : @tf.Pad,
) -> Int32 raise @tf.TfError {
  if n < 0 {
    return n
  }
  let window = (window - 1) * dilation + 1
  let size = match pad {
    Same => (n + stride - 1) / stride
    Valid => (n - window + stride) / stride
    Num(p) => (n + 2 * p - window) / stride + 1
    Explicit(_) =>
      raise Unsupported(
        "layers do not support explicit padding, use zero_padding2d",
      )
  }
  guard size > 0 else {
    raise ShapeMismatch("a window of size \{window} does not fit into \{n}")
  }
  size
}

///|
fn spatial_shape(
  shape : Array[Int32],
  window : Array[Int32],
  strides : Array[Int32],
  dilations : Array[Int32],
  pad : @tf.Pad,
  channels : Int32,
) -> Array[Int32] raise @tf.TfError {
  let out = [shape[0]]
  for i in 0..<window.length() {
    out.push(
      window_size(shape[i + 1], window[i], strides[i], dilations[i], pad),
    )
  }
  out.push(channels)
  out
}

///|
/// Moves the channels of a shape with `n` spatial dimensions to the end.
fn channels_to_last(shape : Array[Int32], n : Int32) -> Array[Int32] {
  let axis = shape.length() - n - 1
  if axis < 1 {
    return shape
  }
  shape[:axis].to_owned() + shape[axis + 1:].to_owned() + [shape[axis]]
}

///|
fn channels_to_first(shape : Array[Int32], n : Int32) -> Array[Int32] {
  let axis = shape.length() - n - 1
  let last = shape.length() - 1
  if axis < 1 {
    return shape
  }
  shape[:axis].to_owned() + [shape[last]] + shape[axis:last].to_owned()
}

///|
/// Adapts a layer made for `ChannelsLast` and `n` spatial dimensions to other data.
fn Layer::in_format(self : Layer, format : DataFormat, n : Int32) -> Layer {
  if format is ChannelsLast {
    return self
  }
  let order = (rank : Int32) => Array::makei(rank, i => i)
  {
    ..self,
    infer: (layer, shapes) => {
      (self.infer)(layer, shapes.map(s => channels_to_last(s, n))).map(s => {
        channels_to_first(s, n)
      })
    },
    run: (layer, xs, context) => {
      let xs = xs.map(x => {
        x.transpose(perm=channels_to_last(order(x.rank()), n))
      })
      (self.run)(layer, xs, context).map(y => {
        y.transpose(perm=channels_to_first(order(y.rank()), n))
      })
    },
  }
}

///|
/// Adds a bias and applies the activation.
fn finish(
  layer : Layer,
  y : @tf.Tensor,
  use_bias : Bool,
  activation : Activation,
) -> @tf.Tensor raise @tf.TfError {
  activation.apply(if use_bias { y.add(layer.weight("bias")) } else { y })
}

///|
fn conv_nd(
  n : Int32,
  filters : Int32,
  kernel_size : Array[Int32],
  strides : Array[Int32],
  pad : @tf.Pad,
  dilations : Array[Int32],
  data_format : DataFormat,
  activation : Activation,
  use_bias : Bool,
  kernel_initializer : Initializer,
  bias_initializer : Initializer,
  kernel_regularizer : Regularizer?,
  bias_regularizer : Regularizer?,
  kernel_constraint : Constraint?,
  bias_constraint : Constraint?,
) -> Layer {
  let kernel_size = repeated(kernel_size, n)
  let strides = repeated(strides, n)
  let dilations = repeated(dilations, n)
  Layer::new(
    "conv\{n}d",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, n + 2)
      layer.add_weight(
        "kernel",
        kernel_size + [shape[n + 1], filters],
        kernel_initializer,
        regularizer?=kernel_regularizer,
        constraint?=kernel_constraint,
      )
      if use_bias {
        layer.add_weight(
          "bias",
          [filters],
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      spatial_shape(shape, kernel_size, strides, dilations, pad, filters)
    },
    (layer, xs, _) => {
      let w = layer.weight("kernel")
      let y = match n {
        1 => xs[0].conv1d(w, stride=strides[0], pad~, dilation=dilations[0])
        2 => xs[0].conv2d(w, strides~, pad~, dilations~)
        _ => xs[0].conv3d(w, strides~, pad~, dilations~)
      }
      finish(layer, y, use_bias, activation)
    },
  )
  .in_format(data_format, n)
  .saved_as("Conv\{n}D", () => {
    "filters": filters,
    "kernel_size": kernel_size,
    "strides": strides,
    "padding": pad_json(pad),
    "data_format": data_format.json(),
    "dilation_rate": dilations,
    "activation": activation.json(),
    "use_bias": use_bias,
    "kernel_initializer": kernel_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "kernel_regularizer": optional(kernel_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "kernel_constraint": optional(kernel_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}

///|
/// Convolution of sequences `[batch, steps, channels]`.
pub fn conv1d(
  filters : Int32,
  kernel_size : Int32,
  stride~ : Int32 = 1,
  pad~ : @tf.Pad = Valid,
  dilation~ : Int32 = 1,
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  conv_nd(
    1,
    filters,
    [kernel_size],
    [stride],
    pad,
    [dilation],
    data_format,
    activation,
    use_bias,
    kernel_initializer,
    bias_initializer,
    kernel_regularizer,
    bias_regularizer,
    kernel_constraint,
    bias_constraint,
  )
}

///|
/// Convolution of images. A single kernel size or stride counts for both dimensions.
pub fn conv2d(
  filters : Int32,
  kernel_size : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  dilations~ : Array[Int32] = [1],
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  conv_nd(
    2, filters, kernel_size, strides, pad, dilations, data_format, activation, use_bias,
    kernel_initializer, bias_initializer, kernel_regularizer, bias_regularizer, kernel_constraint,
    bias_constraint,
  )
}

///|
/// Convolution of volumes `[batch, depth, height, width, channels]`.
pub fn conv3d(
  filters : Int32,
  kernel_size : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  dilations~ : Array[Int32] = [1],
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  conv_nd(
    3, filters, kernel_size, strides, pad, dilations, data_format, activation, use_bias,
    kernel_initializer, bias_initializer, kernel_regularizer, bias_regularizer, kernel_constraint,
    bias_constraint,
  )
}

///|
fn conv_transpose_nd(
  n : Int32,
  filters : Int32,
  kernel_size : Array[Int32],
  strides : Array[Int32],
  pad : @tf.Pad,
  data_format : DataFormat,
  activation : Activation,
  use_bias : Bool,
  kernel_initializer : Initializer,
  bias_initializer : Initializer,
  kernel_regularizer : Regularizer?,
  bias_regularizer : Regularizer?,
  kernel_constraint : Constraint?,
  bias_constraint : Constraint?,
) -> Layer {
  let kernel_size = repeated(kernel_size, n)
  let strides = repeated(strides, n)
  fn out_shape(shape : Array[Int32]) -> Array[Int32] raise @tf.TfError {
    let out = [shape[0]]
    for i in 0..<n {
      let size = shape[i + 1]
      let size = match pad {
        _ if size < 0 => size
        Same => size * strides[i]
        Valid => size * strides[i] + Int32::max(0, kernel_size[i] - strides[i])
        _ =>
          raise @tf.TfError::Unsupported(
            "transposed convolutions support the paddings Same and Valid",
          )
      }
      out.push(size)
    }
    out.push(filters)
    out
  }

  Layer::new(
    "conv\{n}d_transpose",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, n + 2)
      layer.add_weight(
        "kernel",
        kernel_size + [filters, shape[n + 1]],
        kernel_initializer,
        regularizer?=kernel_regularizer,
        constraint?=kernel_constraint,
      )
      if use_bias {
        layer.add_weight(
          "bias",
          [filters],
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      out_shape(shape)
    },
    (layer, xs, _) => {
      let w = layer.weight("kernel")
      let shape = out_shape(xs[0].shape)
      let y = if n == 2 {
        xs[0].conv2d_transpose(w, shape, strides~, pad~)
      } else {
        xs[0].conv3d_transpose(w, shape, strides~, pad~)
      }
      finish(layer, y, use_bias, activation)
    },
  )
  .in_format(data_format, n)
  .saved_as("Conv\{n}DTranspose", () => {
    "filters": filters,
    "kernel_size": kernel_size,
    "strides": strides,
    "padding": pad_json(pad),
    "data_format": data_format.json(),
    "activation": activation.json(),
    "use_bias": use_bias,
    "kernel_initializer": kernel_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "kernel_regularizer": optional(kernel_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "kernel_constraint": optional(kernel_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}

///|
/// Transposed convolution of images, which makes them larger by the strides.
pub fn conv2d_transpose(
  filters : Int32,
  kernel_size : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  conv_transpose_nd(
    2, filters, kernel_size, strides, pad, data_format, activation, use_bias, kernel_initializer,
    bias_initializer, kernel_regularizer, bias_regularizer, kernel_constraint, bias_constraint,
  )
}

///|
/// Transposed convolution of volumes, which makes them larger by the strides.
pub fn conv3d_transpose(
  filters : Int32,
  kernel_size : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  conv_transpose_nd(
    3, filters, kernel_size, strides, pad, data_format, activation, use_bias, kernel_initializer,
    bias_initializer, kernel_regularizer, bias_regularizer, kernel_constraint, bias_constraint,
  )
}

///|
/// Convolves every channel separately, giving `depth_multiplier` channels for each.
pub fn depthwise_conv2d(
  kernel_size : Array[Int32],
  depth_multiplier~ : Int32 = 1,
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  dilations~ : Array[Int32] = [1],
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  depthwise_initializer~ : Initializer = glorot_normal(),
  bias_initializer~ : Initializer = zeros(),
  depthwise_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  depthwise_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let kernel_size = repeated(kernel_size, 2)
  let strides = repeated(strides, 2)
  let dilations = repeated(dilations, 2)
  Layer::new(
    "depthwise_conv2d",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, 4)
      layer.add_weight(
        "depthwise_kernel",
        kernel_size + [shape[3], depth_multiplier],
        depthwise_initializer,
        regularizer?=depthwise_regularizer,
        constraint?=depthwise_constraint,
      )
      let channels = shape[3] * depth_multiplier
      if use_bias {
        layer.add_weight(
          "bias",
          [channels],
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      spatial_shape(shape, kernel_size, strides, dilations, pad, channels)
    },
    (layer, xs, _) => {
      let y = xs[0].depthwise_conv2d(
        layer.weight("depthwise_kernel"),
        strides~,
        pad~,
        dilations~,
      )
      finish(layer, y, use_bias, activation)
    },
  )
  .in_format(data_format, 2)
  .saved_as("DepthwiseConv2D", () => {
    "kernel_size": kernel_size,
    "strides": strides,
    "padding": pad_json(pad),
    "data_format": data_format.json(),
    "dilation_rate": dilations,
    "depth_multiplier": depth_multiplier,
    "activation": activation.json(),
    "use_bias": use_bias,
    "depthwise_initializer": depthwise_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "depthwise_regularizer": optional(depthwise_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "depthwise_constraint": optional(depthwise_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}

///|
/// A depthwise convolution followed by one that mixes the channels of each pixel.
pub fn separable_conv2d(
  filters : Int32,
  kernel_size : Array[Int32],
  depth_multiplier~ : Int32 = 1,
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  dilations~ : Array[Int32] = [1],
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Linear,
  use_bias~ : Bool = true,
  depthwise_initializer~ : Initializer = glorot_uniform(),
  pointwise_initializer~ : Initializer = glorot_uniform(),
  bias_initializer~ : Initializer = zeros(),
  depthwise_regularizer? : Regularizer,
  pointwise_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  depthwise_constraint? : Constraint,
  pointwise_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let kernel_size = repeated(kernel_size, 2)
  let strides = repeated(strides, 2)
  let dilations = repeated(dilations, 2)
  Layer::new(
    "separable_conv2d",
    (layer, shapes) => {
      let shape = ranked(layer, shapes, 4)
      layer.add_weight(
        "depthwise_kernel",
        kernel_size + [shape[3], depth_multiplier],
        depthwise_initializer,
        regularizer?=depthwise_regularizer,
        constraint?=depthwise_constraint,
      )
      layer.add_weight(
        "pointwise_kernel",
        [1, 1, shape[3] * depth_multiplier, filters],
        pointwise_initializer,
        regularizer?=pointwise_regularizer,
        constraint?=pointwise_constraint,
      )
      if use_bias {
        layer.add_weight(
          "bias",
          [filters],
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      spatial_shape(shape, kernel_size, strides, dilations, pad, filters)
    },
    (layer, xs, _) => {
      let y = xs[0].separable_conv2d(
        layer.weight("depthwise_kernel"),
        layer.weight("pointwise_kernel"),
        strides~,
        pad~,
        dilations~,
      )
      finish(layer, y, use_bias, activation)
    },
  )
  .in_format(data_format, 2)
  .saved_as("SeparableConv2D", () => {
    "filters": filters,
    "kernel_size": kernel_size,
    "strides": strides,
    "padding": pad_json(pad),
    "data_format": data_format.json(),
    "dilation_rate": dilations,
    "depth_multiplier": depth_multiplier,
    "activation": activation.json(),
    "use_bias": use_bias,
    "depthwise_initializer": depthwise_initializer.json(),
    "pointwise_initializer": pointwise_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "depthwise_regularizer": optional(depthwise_regularizer, r => r.json()),
    "pointwise_regularizer": optional(pointwise_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "depthwise_constraint": optional(depthwise_constraint, c => c.json()),
    "pointwise_constraint": optional(pointwise_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}

///|
fn pooling(
  kind : String,
  n : Int32,
  pool_size : Array[Int32],
  strides : Array[Int32]?,
  pad : @tf.Pad,
  data_format : DataFormat,
  max : Bool,
) -> Layer {
  let window = repeated(pool_size, n)
  let strides = repeated(strides.unwrap_or(window), n)
  Layer::new(
    kind,
    (layer, shapes) => {
      let shape = ranked(layer, shapes, n + 2)
      let dilations = Array::make(n, 1)
      spatial_shape(shape, window, strides, dilations, pad, shape[n + 1])
    },
    (_, xs, _) => {
      match (n, max) {
        (1, _) => {
          // Pool images of width 1.
          let x = xs[0].expand_dims(axis=2)
          let (window, strides) = (window + [1], strides + [1])
          let y = if max {
            x.max_pool(window, strides~, pad~)
          } else {
            x.avg_pool(window, strides~, pad~)
          }
          y.squeeze(axis=[2])
        }
        (2, true) => xs[0].max_pool(window, strides~, pad~)
        (2, false) => xs[0].avg_pool(window, strides~, pad~)
        (_, true) => xs[0].max_pool3d(window, strides~, pad~)
        (_, false) => xs[0].avg_pool3d(window, strides~, pad~)
      }
    },
  )
  .in_format(data_format, n)
  .saved_as("\{if max { "Max" } else { "Average" }}Pooling\{n}D", () => {
    "pool_size": window,
    "strides": strides,
    "padding": pad_json(pad),
    "data_format": data_format.json(),
  })
}

///|
pub fn max_pooling1d(
  pool_size~ : Int32 = 2,
  stride~ : Int32 = pool_size,
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling(
    "max_pooling1d",
    1,
    [pool_size],
    Some([stride]),
    pad,
    data_format,
    true,
  )
}

///|
pub fn average_pooling1d(
  pool_size~ : Int32 = 2,
  stride~ : Int32 = pool_size,
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling(
    "average_pooling1d",
    1,
    [pool_size],
    Some([stride]),
    pad,
    data_format,
    false,
  )
}

///|
pub fn max_pooling2d(
  pool_size~ : Array[Int32] = [2],
  strides? : Array[Int32],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling("max_pooling2d", 2, pool_size, strides, pad, data_format, true)
}

///|
pub fn average_pooling2d(
  pool_size~ : Array[Int32] = [2],
  strides? : Array[Int32],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling("average_pooling2d", 2, pool_size, strides, pad, data_format, false)
}

///|
pub fn max_pooling3d(
  pool_size~ : Array[Int32] = [2],
  strides? : Array[Int32],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling("max_pooling3d", 3, pool_size, strides, pad, data_format, true)
}

///|
pub fn average_pooling3d(
  pool_size~ : Array[Int32] = [2],
  strides? : Array[Int32],
  pad~ : @tf.Pad = Valid,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  pooling("average_pooling3d", 3, pool_size, strides, pad, data_format, false)
}

///|
fn global_pooling(
  kind : String,
  rank : Int32,
  max : Bool,
  data_format : DataFormat,
) -> Layer {
  let axis = Array::makei(rank - 2, i => i + 1)
  Layer::new(
    kind,
    (layer, shapes) => {
      let shape = ranked(layer, shapes, rank)
      [shape[0], shape[rank - 1]]
    },
    (_, xs, _) => if max { xs[0].max(axis~) } else { xs[0].mean(axis~) },
  )
  .in_format(data_format, rank - 2)
  .saved_as("Global\{if max { "Max" } else { "Average" }}Pooling\{rank - 2}D", () => {
    "data_format": data_format.json(),
  })
}

///|
pub fn global_max_pooling1d(data_format~ : DataFormat = ChannelsLast) -> Layer {
  global_pooling("global_max_pooling1d", 3, true, data_format)
}

///|
pub fn global_average_pooling1d(
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  global_pooling("global_average_pooling1d", 3, false, data_format)
}

///|
pub fn global_max_pooling2d(data_format~ : DataFormat = ChannelsLast) -> Layer {
  global_pooling("global_max_pooling2d", 4, true, data_format)
}

///|
pub fn global_average_pooling2d(
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  global_pooling("global_average_pooling2d", 4, false, data_format)
}

///|
fn resized(n : Int32, f : (Int32) -> Int32) -> Int32 {
  if n < 0 {
    n
  } else {
    f(n)
  }
}

///|
/// Makes images `(rows, columns)` times larger.
pub fn up_sampling2d(
  size~ : (Int32, Int32) = (2, 2),
  interpolation~ : @tf.Interpolation = Nearest,
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  Layer::new(
    "up_sampling2d",
    (layer, shapes) => {
      let s = ranked(layer, shapes, 4)
      [
        s[0],
        resized(s[1], n => n * size.0),
        resized(s[2], n => n * size.1),
        s[3],
      ]
    },
    (_, xs, _) => {
      let x = xs[0]
      let size = (x.shape[1] * size.0, x.shape[2] * size.1)
      match interpolation {
        Nearest => x.resize_nearest_neighbor(size)
        Bilinear => x.resize_bilinear(size)
      }
    },
  )
  .in_format(data_format, 2)
  .saved_as("UpSampling2D", () => {
    "size": [size.0, size.1],
    "data_format": data_format.json(),
    "interpolation": interpolation_json(interpolation),
  })
}

///|
/// Adds rows (top, bottom) and columns (left, right) of zeros.
pub fn zero_padding2d(
  rows~ : (Int32, Int32) = (1, 1),
  columns~ : (Int32, Int32) = (1, 1),
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  Layer::new(
    "zero_padding2d",
    (layer, shapes) => {
      let s = ranked(layer, shapes, 4)
      [
        s[0],
        resized(s[1], n => n + rows.0 + rows.1),
        resized(s[2], n => n + columns.0 + columns.1),
        s[3],
      ]
    },
    (_, xs, _) => xs[0].pad([(0, 0), rows, columns, (0, 0)]),
  )
  .in_format(data_format, 2)
  .saved_as("ZeroPadding2D", () => {
    "padding": [[rows.0, rows.1], [columns.0, columns.1]],
    "data_format": data_format.json(),
  })
}

///|
/// Removes rows (top, bottom) and columns (left, right).
pub fn cropping2d(
  rows~ : (Int32, Int32) = (0, 0),
  columns~ : (Int32, Int32) = (0, 0),
  data_format~ : DataFormat = ChannelsLast,
) -> Layer {
  Layer::new(
    "cropping2d",
    (layer, shapes) => {
      let s = ranked(layer, shapes, 4)
      [
        s[0],
        resized(s[1], n => n - rows.0 - rows.1),
        resized(s[2], n => n - columns.0 - columns.1),
        s[3],
      ]
    },
    (_, xs, _) => {
      let s = xs[0].shape
      xs[0].slice([0, rows.0, columns.0, 0], [
        s[0],
        s[1] - rows.0 - rows.1,
        s[2] - columns.0 - columns.1,
        s[3],
      ])
    },
  )
  .in_format(data_format, 2)
  .saved_as("Cropping2D", () => {
    "cropping": [[rows.0, rows.1], [columns.0, columns.1]],
    "data_format": data_format.json(),
  })
}
