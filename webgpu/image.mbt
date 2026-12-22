///|
/// For every output row (or column): the two input rows to interpolate between, and
/// the weight of the second one as bits.
///
/// Positions are computed on the CPU, in double precision: with 32 bits, positions that
/// should be whole numbers end up on either side of them, and select the wrong pixel.
fn WebGpuBackend::resize_table(
  self : WebGpuBackend,
  from : Int32,
  to : Int32,
  mode : Interpolation,
  align_corners : Bool,
  half_pixel : Bool,
) -> Value {
  let scale = @kernel.resize_scale(from, to, align_corners)
  let table = @kernel.alloc_i32(to * 3)
  for i in 0..<to {
    let (lo, hi, weight) = match mode {
      Nearest => {
        let n = @kernel.nearest_source(
          i, from, scale, align_corners, half_pixel,
        )
        (n, n, 0.0)
      }
      Bilinear => @kernel.bilinear_source(i, from, scale, half_pixel)
    }
    table[i * 3] = lo
    table[i * 3 + 1] = hi
    table[i * 3 + 2] = Float::from_double(weight).reinterpret_as_int()
  }
  { dtype: I32, shape: [to, 3], data: self.add_host(I32(table)), }
}

///|
fn WebGpuBackend::resize(
  self : WebGpuBackend,
  images : Value,
  mode : Interpolation,
  size : (Int32, Int32),
  align_corners : Bool,
  half_pixel : Bool,
) -> Value? raise TfError {
  guard images.shape is [batch, h, w, c] && size.0 > 0 && size.1 > 0 else {
    return None
  }
  let rows = self.resize_table(h, size.0, mode, align_corners, half_pixel)
  let cols = self.resize_table(w, size.1, mode, align_corners, half_pixel)
  let nearest = mode is Nearest
  let j = job(
    if nearest {
      "resize.nearest"
    } else {
      "resize.bilinear"
    },
    [("x", images), ("rows", rows), ("cols", cols)],
    [
      ("h", Int(h)),
      ("w", Int(w)),
      ("c", Int(c)),
      ("rows_out", Int(size.0)),
      ("cols_out", Int(size.1)),
    ],
  )
  let out = if nearest { images.dtype } else { F32 }
  let result = self.each(j, out, [batch, size.0, size.1, c], () => {
    let value = if nearest {
      "x[index(b, rows[i0], cols[j0], k)]"
    } else {
      "mix(mix(at(b, rows[i0], cols[j0], k), at(b, rows[i0], cols[j0 + 1], k), fc), mix(at(b, rows[i0 + 1], cols[j0], k), at(b, rows[i0 + 1], cols[j0 + 1], k), fc), fr)"
    }
    (
      $|fn index(b: i32, row: i32, col: i32, k: i32) -> i32 {
      $|  return ((b * u.h + row) * u.w + col) * u.c + k;
      $|}
      $|fn at(b: i32, row: i32, col: i32, k: i32) -> f32 {
      $|  return f32(x[index(b, row, col, k)]);
      $|}
      $|fn element(i: i32) {
      $|  let k = i % u.c;
      $|  let j0 = (i / u.c) % u.cols_out * 3;
      $|  let i0 = (i / u.c / u.cols_out) % u.rows_out * 3;
      $|  let b = i / u.c / u.cols_out / u.rows_out;
      $|  let fr = bitcast<f32>(rows[i0 + 2]);
      $|  let fc = bitcast<f32>(cols[j0 + 2]);
      $|  r[i] = \{value};
      $|}
    )
  })
  self.drop(rows)
  self.drop(cols)
  Some(result)
}

///|
/// Sends every element of `dy` back to the pixels it was computed from.
fn WebGpuBackend::resize_grad(
  self : WebGpuBackend,
  dy : Value,
  images : Value,
  mode : Interpolation,
  align_corners : Bool,
  half_pixel : Bool,
) -> Value? raise TfError {
  guard images.shape is [_, h, w, c] && dy.dtype == F32 else { return None }
  let (oh, ow) = (dy.shape[1], dy.shape[2])
  let rows = self.resize_table(h, oh, mode, align_corners, half_pixel)
  let cols = self.resize_table(w, ow, mode, align_corners, half_pixel)
  let nearest = mode is Nearest
  let j = job(
    if nearest {
      "resize_grad.nearest"
    } else {
      "resize_grad.bilinear"
    },
    [("dy", dy), ("rows", rows), ("cols", cols)],
    [
      ("h", Int(h)),
      ("w", Int(w)),
      ("c", Int(c)),
      ("rows_out", Int(oh)),
      ("cols_out", Int(ow)),
    ],
    atomics=true,
  )
  let result = self.each(
    j,
    F32,
    images.shape,
    () => {
      let updates = if nearest {
        "add_to(index(b, rows[i0], cols[j0], k), dy[i]);"
      } else {
        (
          #|let fr = bitcast<f32>(rows[i0 + 2]);
          #|  let fc = bitcast<f32>(cols[j0 + 2]);
          #|  add_to(index(b, rows[i0], cols[j0], k), dy[i] * (1.0 - fr) * (1.0 - fc));
          #|  add_to(index(b, rows[i0], cols[j0 + 1], k), dy[i] * (1.0 - fr) * fc);
          #|  add_to(index(b, rows[i0 + 1], cols[j0], k), dy[i] * fr * (1.0 - fc));
          #|  add_to(index(b, rows[i0 + 1], cols[j0 + 1], k), dy[i] * fr * fc);
        )
      }
      (
        $|\{atomic_add(F32)}fn index(b: i32, row: i32, col: i32, k: i32) -> i32 {
        $|  return ((b * u.h + row) * u.w + col) * u.c + k;
        $|}
        $|fn element(i: i32) {
        $|  let k = i % u.c;
        $|  let j0 = (i / u.c) % u.cols_out * 3;
        $|  let i0 = (i / u.c / u.cols_out) % u.rows_out * 3;
        $|  let b = i / u.c / u.cols_out / u.rows_out;
        $|  \{updates}
        $|}
      )
    },
    count=size_of(dy.shape),
    into=self.zeros(F32, images.shape),
  )
  self.drop(rows)
  self.drop(cols)
  Some(result)
}

///|
fn WebGpuBackend::crop_and_resize(
  self : WebGpuBackend,
  xs : Array[Value],
  mode : Interpolation,
  size : (Int32, Int32),
  extrapolation_value : Double,
) -> Value? raise TfError {
  let (image, boxes, box_indices) = (xs[0], xs[1], xs[2])
  guard image.shape is [batch, h, w, c] &&
    boxes.dtype == F32 &&
    size.0 > 0 &&
    size.1 > 0 else {
    return None
  }
  let nearest = mode is Nearest
  let j = job(
    if nearest {
      "crop.nearest"
    } else {
      "crop.bilinear"
    },
    [("x", image), ("boxes", boxes), ("ids", box_indices)],
    [
      ("batch", Int(batch)),
      ("h", Int(h)),
      ("w", Int(w)),
      ("c", Int(c)),
      ("rows_out", Int(size.0)),
      ("cols_out", Int(size.1)),
      ("outside", Num(extrapolation_value)),
    ],
  )
  Some(
    self.each(j, F32, [boxes.shape[0], size.0, size.1, c], () => {
      let value = if nearest {
        "at(b, floor(y + 0.5), floor(z + 0.5), k)"
      } else {
        "mix(mix(at(b, floor(y), floor(z), k), at(b, floor(y), ceil(z), k), fract(z)), mix(at(b, ceil(y), floor(z), k), at(b, ceil(y), ceil(z), k), fract(z)), fract(y))"
      }
      (
        $|fn at(b: i32, row: f32, col: f32, k: i32) -> f32 {
        $|  return f32(x[((b * u.h + i32(row)) * u.w + i32(col)) * u.c + k]);
        $|}
        $|// Where output coordinate `i` falls between the edges of the box.
        $|fn source(i: i32, n: i32, low: f32, high: f32, size: i32) -> f32 {
        $|  let last = f32(size - 1);
        $|  if (n > 1) { return low * last + f32(i) * ((high - low) * last / f32(n - 1)); }
        $|  return 0.5 * (low + high) * last;
        $|}
        $|fn element(i: i32) {
        $|  let k = i % u.c;
        $|  let col = (i / u.c) % u.cols_out;
        $|  let row = (i / u.c / u.cols_out) % u.rows_out;
        $|  let n = i / u.c / u.cols_out / u.rows_out;
        $|  let b = i32(ids[n]);
        $|  if (b >= u.batch) { r[i] = 0.0; return; }
        $|  let y = source(row, u.rows_out, boxes[n * 4], boxes[n * 4 + 2], u.h);
        $|  let z = source(col, u.cols_out, boxes[n * 4 + 1], boxes[n * 4 + 3], u.w);
        $|  if (y >= 0.0 && y <= f32(u.h - 1) && z >= 0.0 && z <= f32(u.w - 1)) {
        $|    r[i] = \{value};
        $|  } else {
        $|    r[i] = u.outside;
        $|  }
        $|}
      )
    }),
  )
}

///|
fn WebGpuBackend::rotate_with_offset(
  self : WebGpuBackend,
  image : Value,
  radians : Double,
  fill : Array[Double],
  center : (Double, Double),
) -> Value? raise TfError {
  guard image.shape is [_, h, w, c] else { return None }
  let colors = @kernel.alloc_f32(c)
  for k in 0..<c {
    colors[k] = Float::from_double(fill[k])
  }
  let colors : Value = {
    dtype: F32,
    shape: [c],
    data: self.add_host(F32(colors)),
  }
  let j = job("rotate", [("x", image), ("fill", colors)], [
    ("h", Int(h)),
    ("w", Int(w)),
    ("c", Int(c)),
    ("sine", Num(@math.sin(radians))),
    ("cosine", Num(@math.cos(radians))),
    ("center_x", Num(center.0 * w.to_double())),
    ("center_y", Num(center.1 * h.to_double())),
  ])
  let result = self.each(j, image.dtype, image.shape, () => {
    (
      $|fn element(i: i32) {
      $|  let k = i % u.c;
      $|  let dx = f32((i / u.c) % u.w) - u.center_x;
      $|  let dy = f32((i / u.c / u.w) % u.h) - u.center_y;
      $|  let b = i / u.c / u.w / u.h;
      $|  let col = i32(floor(dx * u.cosine - dy * u.sine + u.center_x + 0.5));
      $|  let row = i32(floor(dx * u.sine + dy * u.cosine + u.center_y + 0.5));
      $|  if (col >= 0 && col < u.w && row >= 0 && row < u.h) {
      $|    r[i] = x[((b * u.h + row) * u.w + col) * u.c + k];
      $|  } else {
      $|    r[i] = \{wgsl_type(image.dtype)}(fill[k]);
      $|  }
      $|}
    )
  })
  self.drop(colors)
  Some(result)
}

///|
/// How often `b` fits into `a`, both positive. Division may round up to the next whole
/// number, or miss it.
const WHOLE_DIVISION : String =
  #|fn times(a: f32, b: f32) -> f32 {
  #|  let n = round(a / b);
  #|  return select(n, n - 1.0, n * b > a);
  #|}
  #|

///|
/// Code for `fn map_coord(x: f32, size: f32) -> f32`: what to read for coordinates
/// outside of the image.
fn fill_mode_code(mode : FillMode) -> String {
  let body = match mode {
    Constant => "return x;"
    Nearest => "return clamp(x, 0.0, size - 1.0);"
    Reflect =>
      (
        #|if (x >= 0.0 && x <= size - 1.0) { return x; }
        #|  if (size <= 1.0) { return 0.0; }
        #|  let period = 2.0 * size;
        #|  if (x < 0.0) {
        #|    let v = period * times(-x, period) + x;
        #|    return clamp(select(-v - 1.0, v + period, v < -size), 0.0, size - 1.0);
        #|  }
        #|  let v = x - period * times(x, period);
        #|  return clamp(select(v, period - v - 1.0, v >= size), 0.0, size - 1.0);
      )
    Wrap =>
      (
        #|if (x >= 0.0 && x <= size - 1.0) { return x; }
        #|  if (size <= 1.0) { return 0.0; }
        #|  if (x < 0.0) {
        #|    return clamp(x + size * (times(-x, size - 1.0) + 1.0), 0.0, size - 1.0);
        #|  }
        #|  return clamp(x - size * times(x, size - 1.0), 0.0, size - 1.0);
      )
  }
  WHOLE_DIVISION + "fn map_coord(x: f32, size: f32) -> f32 {\n  \{body}\n}\n"
}

///|
fn WebGpuBackend::transform(
  self : WebGpuBackend,
  image : Value,
  transforms : Value,
  mode : Interpolation,
  fill_mode : FillMode,
  fill_value : Double,
  size : (Int32, Int32),
) -> Value? raise TfError {
  guard image.shape is [batch, h, w, c] &&
    transforms.dtype == F32 &&
    size.0 > 0 &&
    size.1 > 0 else {
    return None
  }
  let nearest = mode is Nearest
  let name = "transform.\{if nearest { "nearest" } else { "bilinear" }}.\{Repr(fill_mode).to_string()}"
  let j = job(name, [("x", image), ("t", transforms)], [
    ("h", Int(h)),
    ("w", Int(w)),
    ("c", Int(c)),
    ("rows_out", Int(size.0)),
    ("cols_out", Int(size.1)),
    ("outside", Num(fill_value)),
    // A single transform applies to all images.
    ("step", Int(if transforms.shape[0] == 1 { 0 } else { 8 })),
  ])
  Some(
    self.each(j, image.dtype, [batch, size.0, size.1, c], () => {
      let value = if nearest {
        "at(b, floor(y + 0.5), floor(z + 0.5), k)"
      } else {
        "mix(mix(at(b, floor(y), floor(z), k), at(b, floor(y), floor(z) + 1.0, k), fract(z)), mix(at(b, floor(y) + 1.0, floor(z), k), at(b, floor(y) + 1.0, floor(z) + 1.0, k), fract(z)), fract(y))"
      }
      let t = wgsl_type(image.dtype)
      (
        $|\{fill_mode_code(fill_mode)}fn at(b: i32, row: f32, col: f32, k: i32) -> f32 {
        $|  if (row < 0.0 || row >= f32(u.h) || col < 0.0 || col >= f32(u.w)) {
        $|    return u.outside;
        $|  }
        $|  return f32(x[((b * u.h + i32(row)) * u.w + i32(col)) * u.c + k]);
        $|}
        $|fn element(i: i32) {
        $|  let k = i % u.c;
        $|  let col = f32((i / u.c) % u.cols_out);
        $|  let row = f32((i / u.c / u.cols_out) % u.rows_out);
        $|  let b = i / u.c / u.cols_out / u.rows_out;
        $|  let p = b * u.step;
        $|  let projection = t[p + 6] * col + t[p + 7] * row + 1.0;
        $|  if (projection == 0.0) { r[i] = \{t}(u.outside); return; }
        $|  let z = map_coord((t[p] * col + t[p + 1] * row + t[p + 2]) / projection, f32(u.w));
        $|  let y = map_coord((t[p + 3] * col + t[p + 4] * row + t[p + 5]) / projection, f32(u.h));
        $|  r[i] = \{t}(\{value});
        $|}
      )
    }),
  )
}
