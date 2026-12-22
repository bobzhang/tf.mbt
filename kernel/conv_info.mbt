///|
/// Padding of a convolution or pooling window.
#derive(Eq, Debug)
pub(all) enum Pad {
  /// Pad so that a stride of 1 keeps the spatial size.
  Same
  Valid
  /// The same amount on every side.
  Num(Int32)
  /// `(before, after)` for each spatial dimension.
  Explicit(Array[(Int32, Int32)])
}

///|
/// How to turn a fractional output size into an integer.
#derive(Eq, Debug)
pub(all) enum Rounding {
  Floor
  Round
  Ceil
}

///|
#derive(Eq, Debug)
pub(all) enum DataFormat {
  ChannelsLast
  ChannelsFirst
}

///|
/// Fully resolved geometry of a convolution or pooling.
///
/// Spatial fields always have three entries (depth, height, width); 2D operations
/// use a depth of 1, so that 2D and 3D share their kernels.
#derive(Eq, Debug)
pub(all) struct ConvInfo {
  batch : Int32
  in_channels : Int32
  out_channels : Int32
  in_size : Array[Int32]
  out_size : Array[Int32]
  filter_size : Array[Int32]
  /// `filter_size` with the holes introduced by dilation.
  effective_filter_size : Array[Int32]
  strides : Array[Int32]
  dilations : Array[Int32]
  pad_before : Array[Int32]
  pad_after : Array[Int32]
  format : DataFormat
  in_shape : Array[Int32]
  out_shape : Array[Int32]
  filter_shape : Array[Int32]
}

///|
/// `filter` is the full filter shape: `[...spatial, in_channels, out_channels]`, or
/// `[...spatial, in_channels, multiplier]` if `depthwise`.
pub fn ConvInfo::new(
  in_shape : Array[Int32],
  filter : Array[Int32],
  strides~ : Array[Int32],
  dilations~ : Array[Int32],
  pad~ : Pad,
  rounding? : Rounding,
  depthwise~ : Bool = false,
  format~ : DataFormat = ChannelsLast,
) -> ConvInfo raise TfError {
  let n = in_shape.length() - 2
  guard (n == 2 || n == 3) && filter.length() == n + 2 else {
    raise ShapeMismatch(
      "Expected a rank 4 or 5 input and a filter of the same rank, but got \{show_shape(in_shape)} and \{show_shape(filter)}",
    )
  }
  guard strides.length() == n && dilations.length() == n else {
    raise InvalidArgument(
      "Expected \{n} strides and dilations, but got \{show_shape(strides)} and \{show_shape(dilations)}",
    )
  }
  guard strides.iter().all(s => s > 0) && dilations.iter().all(s => s > 0) else {
    raise InvalidArgument("Strides and dilations should be larger than 0.")
  }
  if rounding is Some(_) && pad is (Same | Valid) {
    raise InvalidArgument(
      "pad must be an integer when using dim_rounding, but got 'same' or 'valid'",
    )
  }
  let first = if format == ChannelsLast { 1 } else { 2 }
  let in_channels = in_shape[if format == ChannelsLast { n + 1 } else { 1 }]
  let out_channels = if depthwise {
    in_channels * filter[n + 1]
  } else {
    filter[n + 1]
  }
  let info : ConvInfo = {
    batch: in_shape[0],
    in_channels,
    out_channels,
    in_size: [],
    out_size: [],
    filter_size: [],
    effective_filter_size: [],
    strides: [],
    dilations: [],
    pad_before: [],
    pad_after: [],
    format,
    in_shape,
    out_shape: [],
    filter_shape: filter,
  }
  if n == 2 {
    info.push_dim(1, 1, 1, 1, 0, 0, 1)
  }
  for i in 0..<n {
    let size = in_shape[first + i]
    let stride = strides[i]
    let eff = filter[i] + (filter[i] - 1) * (dilations[i] - 1)
    let (out, before, after) = match pad {
      Same => {
        let out = ceil_div(size, stride)
        let along = Int32::max(0, (out - 1) * stride + eff - size)
        (out, along / 2, along - along / 2)
      }
      Valid => (ceil_div(size - eff + 1, stride), 0, 0)
      Num(p) => (rounded_out(size - eff + 2 * p, stride, rounding), p, p)
      Explicit(ps) => {
        guard ps.length() == n else {
          raise InvalidArgument("Expected \{n} explicit paddings")
        }
        let (b, a) = ps[i]
        (rounded_out(size - eff + b + a, stride, rounding), b, a)
      }
    }
    guard out > 0 || size == 0 else {
      raise InvalidArgument(
        "a window of size \{eff} does not fit into a dimension of size \{size}",
      )
    }
    info.push_dim(
      size,
      filter[i],
      stride,
      dilations[i],
      before,
      after,
      Int32::max(out, 0),
    )
  }
  let spatial = info.out_size[3 - n:].to_owned()
  info.out_shape.push(info.batch)
  if format == ChannelsFirst {
    info.out_shape.push(out_channels)
  }
  info.out_shape.append(spatial)
  if format == ChannelsLast {
    info.out_shape.push(out_channels)
  }
  info
}

///|
/// Geometry of a pooling window of size `window`.
pub fn ConvInfo::pool(
  in_shape : Array[Int32],
  window : Array[Int32],
  strides~ : Array[Int32],
  dilations~ : Array[Int32],
  pad~ : Pad,
  rounding? : Rounding,
  format~ : DataFormat = ChannelsLast,
) -> ConvInfo raise TfError {
  guard in_shape.length() == window.length() + 2 else {
    raise ShapeMismatch(
      "Pooling window \{show_shape(window)} does not fit an input of shape \{show_shape(in_shape)}",
    )
  }
  let c = in_shape[if format == ChannelsLast { window.length() + 1 } else { 1 }]
  ConvInfo::new(
    in_shape,
    window + [c, 1],
    strides~,
    dilations~,
    pad~,
    rounding?,
    depthwise=true,
    format~,
  )
}

///|
fn ConvInfo::push_dim(
  self : ConvInfo,
  size : Int32,
  filter : Int32,
  stride : Int32,
  dilation : Int32,
  before : Int32,
  after : Int32,
  out : Int32,
) -> Unit {
  self.in_size.push(size)
  self.filter_size.push(filter)
  self.effective_filter_size.push(filter + (filter - 1) * (dilation - 1))
  self.strides.push(stride)
  self.dilations.push(dilation)
  self.pad_before.push(before)
  self.pad_after.push(after)
  self.out_size.push(out)
}

///|
fn ceil_div(a : Int32, b : Int32) -> Int32 {
  if a <= 0 {
    0
  } else {
    (a + b - 1) / b
  }
}

///|
fn rounded_out(span : Int32, stride : Int32, rounding : Rounding?) -> Int32 {
  let v = span.to_double() / stride.to_double() + 1.0
  match rounding {
    None => v.trunc().to_int()
    Some(Floor) => v.floor().to_int()
    Some(Round) => v.round().to_int()
    Some(Ceil) => v.ceil().to_int()
  }
}

///|
/// Strides of (batch, depth, height, width, channel) in the input or output.
pub fn ConvInfo::layout(
  self : ConvInfo,
  output~ : Bool,
) -> (Int32, Array[Int32], Int32) {
  let size = if output { self.out_size } else { self.in_size }
  let c = if output { self.out_channels } else { self.in_channels }
  let spatial = size[0] * size[1] * size[2]
  match self.format {
    ChannelsLast => (spatial * c, [size[1] * size[2] * c, size[2] * c, c], 1)
    ChannelsFirst => (spatial * c, [size[1] * size[2], size[2], 1], spatial)
  }
}
