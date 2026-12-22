///|
/// Anything with pixels: an `<img>`, `<canvas>`, `<video>`, `OffscreenCanvas`,
/// `ImageBitmap`, `VideoFrame` or `ImageData`.
#external
pub type Pixels

///|
/// A `<canvas>` or `OffscreenCanvas`.
#external
pub type Canvas

///|
extern "js" fn js_canvas(width : Int32, height : Int32) -> Canvas =
  #|(width, height) => {
  #|  if (typeof document === 'undefined') return new OffscreenCanvas(width, height);
  #|  const canvas = document.createElement('canvas');
  #|  canvas.width = width;
  #|  canvas.height = height;
  #|  return canvas;
  #|}

///|
/// A canvas that is not part of the page.
pub fn Canvas::new(width : Int32, height : Int32) -> Canvas {
  js_canvas(width, height)
}

///|
extern "js" fn Canvas::to_pixels(self : Canvas) -> Pixels =
  #|(canvas) => canvas

///|
/// The canvas as something to read.
pub fn Canvas::pixels(self : Canvas) -> Pixels {
  self.to_pixels()
}

///|
/// The name of the element, or an empty string if there is none.
extern "js" fn element_name(id : String) -> String =
  #|(id) => globalThis.document?.getElementById(id)?.localName ?? ''

///|
extern "js" fn pixels_by_id(id : String) -> Pixels =
  #|(id) => document.getElementById(id)

///|
extern "js" fn canvas_by_id(id : String) -> Canvas =
  #|(id) => document.getElementById(id)

///|
fn check_element(id : String, kinds : Array[String]) -> Unit raise @tf.TfError {
  let name = element_name(id)
  guard kinds.contains(name) else {
    let what = if name == "" { "no element" } else { "a <\{name}>" }
    raise InvalidArgument(
      "expected a <\{kinds.join("> or <")}> with the id \{id}, but there is \{what}",
    )
  }
}

///|
/// The `<img>`, `<canvas>` or `<video>` of the page with this id.
pub fn Pixels::by_id(id : String) -> Pixels raise @tf.TfError {
  check_element(id, ["img", "canvas", "video"])
  pixels_by_id(id)
}

///|
/// The `<canvas>` of the page with this id.
pub fn Canvas::by_id(id : String) -> Canvas raise @tf.TfError {
  check_element(id, ["canvas"])
  canvas_by_id(id)
}

///|
#external
priv type Picture

///|
extern "js" fn read_pixels(pixels : Pixels) -> Picture =
  #|(pixels) => {
  #|  try {
  #|    if (pixels.data && !pixels.getContext) return pixels;
  #|    const width = pixels.videoWidth ?? pixels.displayWidth ?? pixels.width;
  #|    const height = pixels.videoHeight ?? pixels.displayHeight ?? pixels.height;
  #|    if (!(width > 0 && height > 0)) return { width: 0, height: 0, data: [] };
  #|    let canvas = pixels, context = pixels.getContext?.('2d');
  #|    if (!context) {
  #|      // Also for a canvas that WebGL or WebGPU draws to.
  #|      canvas = typeof document === 'undefined' ? new OffscreenCanvas(width, height)
  #|        : document.createElement('canvas');
  #|      canvas.width = width;
  #|      canvas.height = height;
  #|      context = canvas.getContext('2d', { willReadFrequently: true });
  #|      context.drawImage(pixels, 0, 0, width, height);
  #|    }
  #|    return context.getImageData(0, 0, width, height);
  #|  } catch (e) {
  #|    return { width: 0, height: 0, data: [], error: String(e.message ?? e) };
  #|  }
  #|}

///|
extern "js" fn Picture::width(self : Picture) -> Int32 =
  #|(p) => p.width

///|
extern "js" fn Picture::height(self : Picture) -> Int32 =
  #|(p) => p.height

///|
extern "js" fn Picture::error(self : Picture) -> String =
  #|(p) => p.error ?? ''

///|
extern "js" fn Picture::bytes(self : Picture) -> Bytes =
  #|(p) => new Uint8Array(p.data.buffer ?? 0, p.data.byteOffset, p.data.length)

///|
/// Turns a picture into a tensor of shape `[height, width, channels]` with integers from 0
/// to 255. With 4 channels, the last one is the opacity.
///
/// ```mbt nocheck
/// let photo = @browser.from_pixels(@browser.Pixels::by_id("photo"))
/// ```
pub fn from_pixels(
  pixels : Pixels,
  channels~ : Int32 = 3,
) -> @tf.Tensor raise @tf.TfError {
  let picture = read_pixels(pixels)
  guard picture.error() == "" else {
    raise InvalidArgument("cannot read the pixels: \{picture.error()}")
  }
  let (width, height) = (picture.width(), picture.height())
  guard width > 0 && height > 0 else {
    raise InvalidArgument(
      "the picture is empty; images and videos have to be loaded first",
    )
  }
  @tf.from_pixel_data(picture.bytes(), width~, height~, channels~)
}

///|
extern "js" fn put_pixels(
  canvas : Canvas,
  bytes : Bytes,
  width : Int32,
  height : Int32,
) -> Bool =
  #|(canvas, bytes, width, height) => {
  #|  const context = canvas.getContext('2d');
  #|  if (!context) return false;
  #|  canvas.width = width;
  #|  canvas.height = height;
  #|  const data = new Uint8ClampedArray(bytes.buffer, bytes.byteOffset, bytes.length);
  #|  context.putImageData(new ImageData(data, width, height), 0, 0);
  #|  return true;
  #|}

///|
extern "js" fn Canvas::to_kernel(self : Canvas) -> @kernel.Canvas =
  #|(canvas) => canvas

///|
/// Draws a tensor of shape `[height, width]` or `[height, width, channels]`, and gives the
/// canvas its size. The values are between 0 and 1 for floats, or 255 for integers.
/// `alpha` makes the picture transparent.
///
/// With WebGPU, pictures stay on the GPU. This is fast enough for every frame of an
/// animation, but values out of range are clipped instead of being reported.
pub async fn draw(x : @tf.Tensor, canvas : Canvas, alpha~ : Double = 1) -> Unit {
  guard alpha >= 0 && alpha <= 1 else {
    raise @tf.TfError::InvalidArgument(
      "Alpha value \{alpha} is supposed to be in range [0 - 1].",
    )
  }
  if x.draw_directly(canvas.to_kernel(), alpha~) {
    return
  }
  let bytes = x.to_pixel_data_async(alpha~)
  guard put_pixels(canvas, bytes, x.shape[1], x.shape[0]) else {
    raise @tf.TfError::InvalidArgument(
      "cannot draw: something else than a 2D context uses the canvas",
    )
  }
}
