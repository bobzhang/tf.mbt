// Convolutions as matrix multiplications.
//
// The inputs seen by one output pixel form a row of `window * in_channels` values,
// with zeros for padding. A convolution multiplies the matrix of these rows with the
// filter, and both gradients are products with one of the factors transposed. The
// rows are built for a limited number of pixels at a time.

///|
/// Elements one output pixel depends on.
fn ConvInfo::patch_size(self : ConvInfo) -> Int32 {
  size_of(self.filter_size) * self.in_channels
}

///|
fn ConvInfo::pixels(self : ConvInfo) -> Int32 {
  self.batch * size_of(self.out_size)
}

///|
/// Number of pixels to process at a time.
fn ConvInfo::chunk(self : ConvInfo) -> Int32 {
  let n = 16384 / Int32::max(1, self.patch_size())
  Int32::max(4, Int32::min(256, n)) & -4
}

///|
/// Whether the rows are just the pixels of the input.
fn ConvInfo::is_pointwise(self : ConvInfo) -> Bool {
  size_of(self.filter_size) == 1 &&
  self.strides.iter().all(s => s == 1) &&
  self.pad_before.iter().all(p => p == 0) &&
  self.in_size == self.out_size
}

///|
/// Calls `visit(input offset, offset in the row, length)` for all contiguous parts of
/// the row of output pixel `pixel`. Only for the channels-last format.
fn ConvInfo::patch_runs(
  self : ConvInfo,
  pixel : Int32,
  visit : (Int32, Int32, Int32) -> Unit,
) -> Unit {
  let (od, oh, ow) = (self.out_size[0], self.out_size[1], self.out_size[2])
  let (id, ih, iw) = (self.in_size[0], self.in_size[1], self.in_size[2])
  let (fd, fh, fw) = (
    self.filter_size[0],
    self.filter_size[1],
    self.filter_size[2],
  )
  let ci = self.in_channels
  let step = self.dilations[2]
  let b = pixel / (od * oh * ow)
  let d0 = pixel / (oh * ow) % od * self.strides[0] - self.pad_before[0]
  let r0 = pixel / ow % oh * self.strides[1] - self.pad_before[1]
  let c0 = pixel % ow * self.strides[2] - self.pad_before[2]
  // Window columns inside of the input: first <= wc < last.
  let mut first = 0
  while first < fw && c0 + first * step < 0 {
    first += 1
  }
  let mut last = fw
  while last > first && c0 + (last - 1) * step >= iw {
    last -= 1
  }
  if first == last {
    return
  }
  for wd in 0..<fd {
    let d = d0 + wd * self.dilations[0]
    if d < 0 || d >= id {
      continue
    }
    for wr in 0..<fh {
      let r = r0 + wr * self.dilations[1]
      if r < 0 || r >= ih {
        continue
      }
      let row = (((b * id + d) * ih + r) * iw + c0) * ci
      let to = (wd * fh + wr) * fw * ci
      if step == 1 {
        visit(row + first * ci, to + first * ci, (last - first) * ci)
      } else {
        for wc in first..<last {
          visit(row + wc * step * ci, to + wc * ci, ci)
        }
      }
    }
  }
}

///|
/// `r[to + k] = a[from + k]`
fn copy_floats(
  a : FixedArray[Float],
  from : Int32,
  r : FixedArray[Float],
  to : Int32,
  n : Int32,
) -> Unit {
  map_floats(a, from, r, to, n, v => v)
}

///|
/// `r[to + k] += a[from + k]`
fn add_floats(
  a : FixedArray[Float],
  from : Int32,
  r : FixedArray[Float],
  to : Int32,
  n : Int32,
) -> Unit {
  zip_floats(r, to, 1, a, from, 1, r, to, n, (u, v) => @simd.f32x4_add(u, v))
}

///|
/// Writes the rows of the pixels `from..<from + n` to `patches`.
fn ConvInfo::gather_patches(
  self : ConvInfo,
  a : FixedArray[Float],
  from : Int32,
  n : Int32,
  patches : FixedArray[Float],
) -> Unit {
  let k = self.patch_size()
  // Padding is zero.
  patches.fill(0)
  for i in 0..<n {
    self.patch_runs(from + i, (x, w, len) => {
      copy_floats(a, x, patches, i * k + w, len)
    })
  }
}

///|
/// The vector kernels only know tensors with the channels in the last dimension.
fn ConvInfo::fits_simd(self : ConvInfo) -> Bool {
  self.format is ChannelsLast &&
  size_of(self.in_shape) < 0x1fffffff &&
  size_of(self.out_shape) < 0x1fffffff
}

///|
fn simd_conv(
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(x) is Some(a) && floats(filter) is Some(w) else { return None }
  let k = info.patch_size()
  let co = info.out_channels
  let panels = alloc_f32(panels_size(k, co))
  pack_panels(w, 0, co, 1, k, co, panels)
  let r = alloc_f32(size_of(info.out_shape))
  let pixels = info.pixels()
  if info.is_pointwise() {
    multiply_add(a, 0, pixels, k, panels, co, r, 0)
  } else {
    let chunk = info.chunk()
    let patches = alloc_f32(Int32::min(chunk, pixels) * k)
    for p = 0; p < pixels; p = p + chunk {
      let n = Int32::min(chunk, pixels - p)
      info.gather_patches(a, p, n, patches)
      multiply_add(patches, 0, n, k, panels, co, r, p * co)
    }
  }
  Some(Value::host(info.out_shape, F32(r)))
}

///|
fn simd_conv_backprop_input(
  dy : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(dy) is Some(d) && floats(filter) is Some(w) else { return None }
  let k = info.patch_size()
  let co = info.out_channels
  let panels = alloc_f32(panels_size(co, k))
  pack_panels(w, 0, 1, co, co, k, panels)
  let r = alloc_f32(size_of(info.in_shape))
  let pixels = info.pixels()
  if info.is_pointwise() {
    multiply_add(d, 0, pixels, co, panels, k, r, 0)
  } else {
    let chunk = info.chunk()
    let patches = alloc_f32(Int32::min(chunk, pixels) * k)
    for p = 0; p < pixels; p = p + chunk {
      let n = Int32::min(chunk, pixels - p)
      patches.fill(0)
      multiply_add(d, p * co, n, co, panels, k, patches, 0)
      for i in 0..<n {
        info.patch_runs(p + i, (x, w, len) => {
          add_floats(patches, i * k + w, r, x, len)
        })
      }
    }
  }
  Some(Value::host(info.in_shape, F32(r)))
}

///|
fn simd_conv_backprop_filter(
  x : Value,
  dy : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(x) is Some(a) && floats(dy) is Some(d) else { return None }
  let k = info.patch_size()
  let co = info.out_channels
  let pixels = info.pixels()
  let chunk = Int32::min(info.chunk(), pixels)
  let patches = alloc_f32(chunk * k)
  let transposed = alloc_f32(chunk * k)
  let panels = alloc_f32(panels_size(chunk, co))
  let r = alloc_f32(size_of(info.filter_shape))
  for p = 0; p < pixels; p = p + chunk {
    let n = Int32::min(chunk, pixels - p)
    info.gather_patches(a, p, n, patches)
    transpose_floats(patches, 0, n, k, transposed, 0)
    pack_panels(d, p * co, co, 1, n, co, panels)
    multiply_add(transposed, 0, k, n, panels, co, r, 0)
  }
  Some(Value::host(info.filter_shape, F32(r)))
}

///|
/// `r[ro + k] += a[ao + k] * b[bo + k]`
fn multiply_add_rows(
  a : FixedArray[Float],
  ao : Int32,
  b : FixedArray[Float],
  bo : Int32,
  r : FixedArray[Float],
  ro : Int32,
  n : Int32,
) -> Unit {
  check_floats(a, ao, n)
  check_floats(b, bo, n)
  check_floats(r, ro, n)
  let (x, y, z) = (as_bytes(a), as_bytes(b), as_bytes(r))
  let whole = n & -4
  for k = 0; k < whole; k = k + 4 {
    let v = @simd.f32x4_mul(load(x, ao + k), load(y, bo + k))
    store(z, ro + k, @simd.f32x4_add(load(z, ro + k), v))
  }
  for k in whole..<n {
    r[ro + k] = r[ro + k] + a[ao + k] * b[bo + k]
  }
}

///|
/// The tensor a depthwise kernel computes from the other two.
priv enum DepthwiseTarget {
  Output
  Input
  Filter
}

///|
/// Depthwise convolutions with one output per input channel, and their gradients.
/// The arguments are those of the kernel.
fn simd_depthwise(
  a : Value,
  b : Value,
  info : ConvInfo,
  target : DepthwiseTarget,
) -> Value? raise TfError {
  let c = info.in_channels
  guard info.fits_simd() && info.out_channels == c else { return None }
  guard floats(a) is Some(x) && floats(b) is Some(y) else { return None }
  let shape = match target {
    Output => info.out_shape
    Input => info.in_shape
    Filter => info.filter_shape
  }
  let r = alloc_f32(size_of(shape))
  match target {
    Output =>
      info.windows((xo, yo, w) => multiply_add_rows(x, xo, y, w * c, r, yo, c))
    Input =>
      info.windows((xo, yo, w) => multiply_add_rows(x, yo, y, w * c, r, xo, c))
    Filter =>
      info.windows((xo, yo, w) => multiply_add_rows(x, xo, y, yo, r, w * c, c))
  }
  Some(Value::host(shape, F32(r)))
}

///|
fn simd_max_pool(x : Value, info : ConvInfo) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(x) is Some(a) else { return None }
  let c = info.in_channels
  let r = alloc_f32(size_of(info.out_shape))
  // All elements of a window are visited in a row; start from the first one.
  let mut current = -1
  info.windows((xo, yo, _) => {
    if yo != current {
      current = yo
      copy_floats(a, xo, r, yo, c)
    } else {
      zip_floats(r, yo, 1, a, xo, 1, r, yo, c, (u, v) => @simd.f32x4_pmax(u, v))
    }
  })
  Some(Value::host(info.out_shape, F32(r)))
}

///|
fn simd_avg_pool(x : Value, info : ConvInfo) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(x) is Some(a) else { return None }
  let c = info.in_channels
  let r = alloc_f32(size_of(info.out_shape))
  let counts = window_counts(info)
  info.windows((xo, yo, _) => add_floats(a, xo, r, yo, c))
  for yo = 0; yo < r.length(); yo = yo + c {
    if counts[yo] > 0 {
      let n = splat(counts[yo].to_double())
      map_floats(r, yo, r, yo, c, v => @simd.f32x4_div(v, n))
    }
  }
  Some(Value::host(info.out_shape, F32(r)))
}

///|
fn simd_avg_pool_grad(dy : Value, info : ConvInfo) -> Value? raise TfError {
  guard info.fits_simd() else { return None }
  guard floats(dy) is Some(d) else { return None }
  let c = info.in_channels
  let counts = window_counts(info)
  // Divide first, so that the walk only has to add.
  let shares = alloc_f32(d.length())
  for yo = 0; yo < d.length(); yo = yo + c {
    let n = splat(Int32::max(1, counts[yo]).to_double())
    map_floats(d, yo, shares, yo, c, v => @simd.f32x4_div(v, n))
  }
  let r = alloc_f32(size_of(info.in_shape))
  info.windows((xo, yo, _) => add_floats(shares, yo, r, xo, c))
  Some(Value::host(info.in_shape, F32(r)))
}
