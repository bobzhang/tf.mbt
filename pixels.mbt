// Pictures as bytes, like the pixels of a canvas: red, green, blue and alpha for each pixel.
// See the package `browser` for reading and drawing elements of a page.

///|
/// Turns pixels into a tensor of shape `[height, width, channels]` with integers from 0
/// to 255. `rgba` has 4 bytes for each pixel, row by row.
pub fn from_pixel_data(
  rgba : BytesView,
  width~ : Int32,
  height~ : Int32,
  channels~ : Int32 = 3,
) -> Tensor raise TfError {
  guard channels is (1..<=4) else {
    raise InvalidArgument(
      "Cannot construct Tensor with \{channels} channels from pixels.",
    )
  }
  let n = width * height
  guard width >= 0 && height >= 0 && rgba.length() == 4 * n else {
    raise ShapeMismatch(
      "\{width}x\{height} pixels need \{4 * n} bytes, but got \{rgba.length()}",
    )
  }
  let r = FixedArray::make(n * channels, 0)
  for i in 0..<n {
    for c in 0..<channels {
      r[i * channels + c] = rgba[4 * i + c].to_int()
    }
  }
  Tensor::from_buffer(I32(r), [height, width, channels])
}

///|
fn Tensor::check_picture(self : Tensor) -> Int32 raise TfError {
  let depth = match self.shape {
    [_, _] => 1
    [_, _, depth] => depth
    _ =>
      raise ShapeMismatch(
        "toPixels only supports rank 2 or 3 tensors, got rank \{self.rank()}.",
      )
  }
  guard depth is (1 | 3 | 4) else {
    raise ShapeMismatch(
      "toPixels only supports depth of size 1, 3 or 4 but got \{depth}",
    )
  }
  guard self.dtype is (F32 | I32) else {
    raise InvalidArgument(
      "Unsupported type for toPixels: \{self.dtype.name()}. Please use float32 or int32 tensors.",
    )
  }
  depth
}

///|
fn to_rgba(
  data : Array[Double],
  depth : Int32,
  floats : Bool,
  alpha : Double,
) -> Bytes raise TfError {
  let max = if floats { 1.0 } else { 255 }
  let scale = if floats { 255.0 } else { 1 }
  for x in data {
    guard x >= 0 && x <= max else {
      raise InvalidArgument(
        "Tensor values for a \{if floats { "float32" } else { "int32" }} Tensor must be in the range [0 - \{max}] but encountered \{x}.",
      )
    }
  }
  let n = data.length() / depth
  let byte = (x : Double) => (x + 0.5).floor().to_int().to_byte()
  Bytes::makei(4 * n, i => {
    let (pixel, c) = (i / 4 * depth, i % 4)
    if c == 3 {
      let own = if depth == 4 { data[pixel + 3] * scale } else { 255 }
      byte(own * alpha)
    } else {
      byte(data[pixel + (if depth == 1 { 0 } else { c })] * scale)
    }
  })
}

///|
/// Turns a picture into 4 bytes for each pixel. Its shape is `[height, width]` or
/// `[height, width, channels]` with 1, 3 or 4 channels, and its values are between 0 and 1
/// for floats, or 255 for integers. `alpha` makes it transparent.
pub fn Tensor::to_pixel_data(
  self : Tensor,
  alpha~ : Double = 1,
) -> Bytes raise TfError {
  let depth = self.check_picture()
  to_rgba(self.data(), depth, self.dtype == F32, alpha)
}

///|
/// Like `to_pixel_data`, but without blocking while the device is busy.
pub async fn Tensor::to_pixel_data_async(
  self : Tensor,
  alpha~ : Double = 1,
) -> Bytes {
  let depth = self.check_picture()
  to_rgba(self.read_data(), depth, self.dtype == F32, alpha)
}

///|
/// Draws a picture without copying it to the host, if the backend can do this. Otherwise
/// the result is `false`, and `to_pixel_data_async` has what to draw. Values that are out
/// of range are not an error here, but become the nearest color.
pub async fn Tensor::draw_directly(
  self : Tensor,
  canvas : @kernel.Canvas,
  alpha~ : Double = 1,
) -> Bool {
  let depth = self.check_picture()
  let value = { ..self.value(), shape: [self.shape[0], self.shape[1], depth], }
  find_backend(engine.backend).draw(value, canvas, alpha~)
}
