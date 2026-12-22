// Drawing pictures that never leave the GPU.

///|
/// Rows of pixels in a buffer have to start at multiples of this many, to be copied to a
/// texture.
const ROW_PIXELS : Int32 = 64

///|
pub impl Backend for WebGpuBackend with fn draw(self, x, canvas, alpha~) {
  guard x.dtype is (F32 | I32) && x.shape is [height, width, channels] else {
    return false
  }
  guard size_of(x.shape) > 0 else { return false }
  let stride = (width + ROW_PIXELS - 1) / ROW_PIXELS * ROW_PIXELS
  let order = if self.gpu.blue_first() { "bgr" } else { "rgb" }
  let fused = self.inline(x)
  let j = {
    ..job(
      "draw\{channels}.\{order}.\{x.dtype.name()}",
      if fused is None {
        [("x", x)]
      } else {
        []
      },
      [("width", Int(width)), ("stride", Int(stride)), ("alpha", Num(alpha))],
    ),
    fused,
  }
  let pixels = self.each(j, I32, [height, stride], () => {
    let read = match fused {
      Some(f) => "compute(at); return f32(v\{f.terms.length() - 1})"
      None => "return f32(x[at])"
    }
    let scale = if x.dtype == F32 { "255.0" } else { "1.0" }
    let color = if channels >= 3 {
      "vec3<f32>(level(at), level(at + 1), level(at + 2))"
    } else {
      "vec3<f32>(level(at))"
    }
    let opacity = if channels == 4 {
      "floor(clamp(number(at + 3) * \{scale}, 0.0, 255.0) * u.alpha + 0.5) / 255.0"
    } else {
      "floor(u.alpha * 255.0 + 0.5) / 255.0"
    }
    (
      $|fn number(at: i32) -> f32 { \{read}; }
      $|fn level(at: i32) -> f32 {
      $|  return floor(clamp(number(at) * \{scale}, 0.0, 255.0) + 0.5);
      $|}
      $|fn element(i: i32) {
      $|  let column = i % u.stride;
      $|  if (column >= u.width) { return; }
      $|  let at = (i / u.stride * u.width + column) * \{channels};
      $|  let opacity = \{opacity};
      $|  // Canvases want colors that are already multiplied.
      $|  let color = \{color} * opacity;
      $|  r[i] = bitcast<i32>(pack4x8unorm(vec4<f32>(color.\{order} / 255.0, opacity)));
      $|}
    )
  })
  defer self.drop(pixels)
  self.gpu.draw(self.on_gpu(pixels), canvas, width~, height~, stride~)
}
