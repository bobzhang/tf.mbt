///|
/// Copies a stack of matrices so that every row (or column) becomes contiguous.
fn pack(
  a : FixedArray[Double],
  batches : Int32,
  rows : Int32,
  cols : Int32,
) -> FixedArray[Double] {
  let r = alloc_f64(a.length())
  for b in 0..<batches {
    let base = b * rows * cols
    for i in 0..<rows {
      for j in 0..<cols {
        r[base + j * rows + i] = a[base + i * cols + j]
      }
    }
  }
  r
}

///|
fn mat_mul(
  a : Value,
  b : Value,
  transpose_a : Bool,
  transpose_b : Bool,
) -> Value raise TfError {
  let ba = a.shape[0]
  let bb = b.shape[0]
  let batches = Int32::max(ba, bb)
  let (rows, inner) = if transpose_a {
    (a.shape[2], a.shape[1])
  } else {
    (a.shape[1], a.shape[2])
  }
  let cols = if transpose_b { b.shape[1] } else { b.shape[2] }
  let x = host(a).view()
  let y = host(b).view()
  // Every element is the dot product of a row of `x` and a column of `y`, so lay
  // both out contiguously.
  let x = if transpose_a { pack(x, ba, a.shape[1], a.shape[2]) } else { x }
  let y = if transpose_b { y } else { pack(y, bb, b.shape[1], b.shape[2]) }
  let dtype = if a.dtype == Bool { DType::I32 } else { a.dtype }
  let r = out(dtype, batches * rows * cols)
  // Checked once here instead of for each element: in the innermost loop, the checks
  // take most of the time with some versions of V8.
  guard x.length() == ba * rows * inner &&
    y.length() == bb * cols * inner &&
    (ba == 1 || ba == batches) &&
    (bb == 1 || bb == batches) else {
    raise InvalidArgument("mat_mul: the shapes do not fit the data")
  }
  for n in 0..<batches {
    let xb = if ba == 1 { 0 } else { n * rows * inner }
    let yb = if bb == 1 { 0 } else { n * cols * inner }
    let rb = n * rows * cols
    for i in 0..<rows {
      let xo = xb + i * inner
      let ro = rb + i * cols
      let mut j = 0
      // Four columns at a time, to load each element of the row once for all.
      while j + 4 <= cols {
        let y0 = yb + j * inner
        let y1 = y0 + inner
        let y2 = y1 + inner
        let y3 = y2 + inner
        let mut s0 = 0.0
        let mut s1 = 0.0
        let mut s2 = 0.0
        let mut s3 = 0.0
        for k in 0..<inner {
          let v = x.unsafe_get(xo + k)
          s0 += v * y.unsafe_get(y0 + k)
          s1 += v * y.unsafe_get(y1 + k)
          s2 += v * y.unsafe_get(y2 + k)
          s3 += v * y.unsafe_get(y3 + k)
        }
        r[ro + j] = s0
        r[ro + j + 1] = s1
        r[ro + j + 2] = s2
        r[ro + j + 3] = s3
        j += 4
      }
      while j < cols {
        let yo = yb + j * inner
        let mut s = 0.0
        for k in 0..<inner {
          s += x.unsafe_get(xo + k) * y.unsafe_get(yo + k)
        }
        r[ro + j] = s
        j += 1
      }
    }
  }
  Value::host([batches, rows, cols], Buffer::seal(dtype, r))
}

///|
/// Visits every (output position, window element) pair that falls inside the input.
///
/// `visit(x, y, w)` receives the offset of the first input channel, the offset of
/// the first output channel and the index of the element within the window. All
/// convolutions, poolings and their gradients are built on this walk.
fn ConvInfo::windows(
  self : ConvInfo,
  visit : (Int32, Int32, Int32) -> Unit,
) -> Unit {
  let (xb, xs, _) = self.layout(output=false)
  let (yb, ys, _) = self.layout(output=true)
  let f = self.filter_size
  let s = self.strides
  let dl = self.dilations
  let p = self.pad_before
  for b in 0..<self.batch {
    for yd in 0..<self.out_size[0] {
      for yr in 0..<self.out_size[1] {
        for yc in 0..<self.out_size[2] {
          let y = b * yb + yd * ys[0] + yr * ys[1] + yc * ys[2]
          let c0 = yc * s[2] - p[2]
          for wd in 0..<f[0] {
            let d = yd * s[0] - p[0] + wd * dl[0]
            if d < 0 || d >= self.in_size[0] {
              continue
            }
            for wr in 0..<f[1] {
              let r = yr * s[1] - p[1] + wr * dl[1]
              if r < 0 || r >= self.in_size[1] {
                continue
              }
              let x = b * xb + d * xs[0] + r * xs[1]
              let w = (wd * f[1] + wr) * f[2]
              for wc in 0..<f[2] {
                let c = c0 + wc * dl[2]
                if c >= 0 && c < self.in_size[2] {
                  visit(x + c * xs[2], y, w + wc)
                }
              }
            }
          }
        }
      }
    }
  }
}

///|
/// Checks all indices `at + k * step` with `k < n` at once, so that the loops below
/// can do without checks.
fn check_range(
  a : FixedArray[Double],
  at : Int32,
  step : Int32,
  n : Int32,
) -> Unit {
  guard n <= 0 || (at >= 0 && step >= 0 && at + (n - 1) * step < a.length()) else {
    abort("index out of bounds")
  }
}

///|
/// `r[at + k * step] += v * w[from + k * by]` for all `k < n`.
///
/// The innermost loops of convolutions are functions of their own because JS engines
/// are several times slower when the loop uses variables captured by a closure.
fn add_scaled(
  r : FixedArray[Double],
  at : Int32,
  step : Int32,
  w : FixedArray[Double],
  from : Int32,
  by : Int32,
  v : Double,
  n : Int32,
) -> Unit {
  check_range(r, at, step, n)
  check_range(w, from, by, n)
  let mut i = at
  let mut j = from
  for _ in 0..<n {
    r.unsafe_set(i, r.unsafe_get(i) + v * w.unsafe_get(j))
    i += step
    j += by
  }
}

///|
/// The sum of `d[at + k * step] * w[from + k]` for all `k < n`.
fn dot_strided(
  d : FixedArray[Double],
  at : Int32,
  step : Int32,
  w : FixedArray[Double],
  from : Int32,
  n : Int32,
) -> Double {
  check_range(d, at, step, n)
  check_range(w, from, 1, n)
  let mut s = 0.0
  let mut i = at
  for j in from..<(from + n) {
    s += d.unsafe_get(i) * w.unsafe_get(j)
    i += step
  }
  s
}

///|
fn conv(x : Value, filter : Value, info : ConvInfo) -> Value raise TfError {
  let a = host(x).view()
  let w = host(filter).view()
  let r = out(F32, size_of(info.out_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let co = info.out_channels
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let v = a[xo + i * xc]
      let wo = (wi * ci + i) * co
      add_scaled(r, yo, yc, w, wo, 1, v, co)
    }
  })
  Value::host(info.out_shape, Buffer::seal(F32, r))
}

///|
fn conv_backprop_input(
  dy : Value,
  filter : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let d = host(dy).view()
  let w = host(filter).view()
  let r = out(F32, size_of(info.in_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let co = info.out_channels
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let wo = (wi * ci + i) * co
      let s = dot_strided(d, yo, yc, w, wo, co)
      r[xo + i * xc] = r[xo + i * xc] + s
    }
  })
  Value::host(info.in_shape, Buffer::seal(F32, r))
}

///|
fn conv_backprop_filter(
  x : Value,
  dy : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let a = host(x).view()
  let d = host(dy).view()
  // Accumulate in double precision: a filter weight sums over the whole image.
  let r = alloc_f64(size_of(info.filter_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let co = info.out_channels
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let v = a[xo + i * xc]
      let wo = (wi * ci + i) * co
      add_scaled(r, wo, 1, d, yo, yc, v, co)
    }
  })
  Value::host(info.filter_shape, Buffer::seal(F32, r))
}

///|
fn depthwise_conv(
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let a = host(x).view()
  let w = host(filter).view()
  let r = out(F32, size_of(info.out_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let mult = info.out_channels / ci
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let v = a[xo + i * xc]
      let base = i * mult
      let wo = wi * ci * mult + base
      add_scaled(r, yo + base * yc, yc, w, wo, 1, v, mult)
    }
  })
  Value::host(info.out_shape, Buffer::seal(F32, r))
}

///|
fn depthwise_backprop_input(
  dy : Value,
  filter : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let d = host(dy).view()
  let w = host(filter).view()
  let r = out(F32, size_of(info.in_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let mult = info.out_channels / ci
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let base = i * mult
      let wo = wi * ci * mult + base
      let s = dot_strided(d, yo + base * yc, yc, w, wo, mult)
      r[xo + i * xc] = r[xo + i * xc] + s
    }
  })
  Value::host(info.in_shape, Buffer::seal(F32, r))
}

///|
fn depthwise_backprop_filter(
  x : Value,
  dy : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let a = host(x).view()
  let d = host(dy).view()
  let r = alloc_f64(size_of(info.filter_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  let ci = info.in_channels
  let mult = info.out_channels / ci
  info.windows((xo, yo, wi) => {
    for i in 0..<ci {
      let v = a[xo + i * xc]
      let base = i * mult
      let wo = wi * ci * mult + base
      add_scaled(r, wo, 1, d, yo + base * yc, yc, v, mult)
    }
  })
  Value::host(info.filter_shape, Buffer::seal(F32, r))
}

///|
/// For every output element, the flat index of the input element it was taken from
/// (-1 for windows that do not touch the input).
fn max_positions(a : FixedArray[Double], info : ConvInfo) -> FixedArray[Int32] {
  let r = alloc_i32(size_of(info.out_shape))
  for i in 0..<r.length() {
    r[i] = -1
  }
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  info.windows((xo, yo, _) => {
    for c in 0..<info.in_channels {
      let x = xo + c * xc
      let y = yo + c * yc
      if r[y] < 0 || a[x] > a[r[y]] {
        r[y] = x
      }
    }
  })
  r
}

///|
fn max_pool(x : Value, info : ConvInfo) -> Value raise TfError {
  let src = host(x)
  Value::host(info.out_shape, src.take(max_positions(src.view(), info)))
}

///|
fn max_pool_grad(dy : Value, x : Value, info : ConvInfo) -> Value raise TfError {
  let d = host(dy).view()
  let positions = max_positions(host(x).view(), info)
  let r = out(F32, size_of(info.in_shape))
  for i in 0..<positions.length() {
    let p = positions[i]
    if p >= 0 {
      r[p] = r[p] + d[i]
    }
  }
  Value::host(info.in_shape, Buffer::seal(F32, r))
}

///|
fn max_pool_with_argmax(
  x : Value,
  info : ConvInfo,
  include_batch : Bool,
) -> Array[Value] raise TfError {
  let src = host(x)
  let positions = max_positions(src.view(), info)
  let values = src.take(positions)
  if !include_batch {
    let per_batch = size_of(info.in_shape) / info.batch
    for i in 0..<positions.length() {
      positions[i] = positions[i] % per_batch
    }
  }
  [
    Value::host(info.out_shape, values),
    Value::host(info.out_shape, I32(positions)),
  ]
}

///|
/// Number of input elements each output position averages over: padding does not
/// count. Indexed like the output, but only valid for the first channel.
fn window_counts(info : ConvInfo) -> FixedArray[Int32] {
  let counts = alloc_i32(size_of(info.out_shape))
  info.windows((_, yo, _) => counts[yo] = counts[yo] + 1)
  counts
}

///|
fn avg_pool(x : Value, info : ConvInfo) -> Value raise TfError {
  let a = host(x).view()
  let sums = alloc_f64(size_of(info.out_shape))
  let counts = window_counts(info)
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  info.windows((xo, yo, _) => {
    for c in 0..<info.in_channels {
      sums[yo + c * yc] = sums[yo + c * yc] + a[xo + c * xc]
    }
  })
  for yo in 0..<counts.length() {
    if counts[yo] > 0 {
      for c in 0..<info.in_channels {
        sums[yo + c * yc] = sums[yo + c * yc] / counts[yo].to_double()
      }
    }
  }
  Value::host(info.out_shape, Buffer::seal(F32, sums))
}

///|
fn avg_pool_grad(dy : Value, info : ConvInfo) -> Value raise TfError {
  let d = host(dy).view()
  let counts = window_counts(info)
  let r = out(F32, size_of(info.in_shape))
  let (_, _, xc) = info.layout(output=false)
  let (_, _, yc) = info.layout(output=true)
  info.windows((xo, yo, _) => {
    let scale = 1.0 / counts[yo].to_double()
    for c in 0..<info.in_channels {
      r[xo + c * xc] = r[xo + c * xc] + d[yo + c * yc] * scale
    }
  })
  Value::host(info.in_shape, Buffer::seal(F32, r))
}

///|
/// Largest `x + filter` for every output element, with the input and filter
/// positions it was found at.
fn dilation_argmax(
  a : FixedArray[Double],
  w : FixedArray[Double],
  info : ConvInfo,
) -> (FixedArray[Double], FixedArray[Int32], FixedArray[Int32]) {
  let n = size_of(info.out_shape)
  let best = alloc_f64(n)
  let xs = alloc_i32(n)
  let ws = alloc_i32(n)
  for i in 0..<n {
    best[i] = -9007199254740991.0
    xs[i] = -1
  }
  info.windows((xo, yo, wi) => {
    for c in 0..<info.in_channels {
      let v = a[xo + c] + w[wi * info.in_channels + c]
      if v > best[yo + c] {
        best[yo + c] = v
        xs[yo + c] = xo + c
        ws[yo + c] = wi * info.in_channels + c
      }
    }
  })
  (best, xs, ws)
}

///|
fn dilation2d(
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value raise TfError {
  let (best, _, _) = dilation_argmax(host(x).view(), host(filter).view(), info)
  Value::host(info.out_shape, Buffer::seal(x.dtype, best))
}

///|
fn dilation2d_grad(
  x : Value,
  filter : Value,
  dy : Value,
  info : ConvInfo,
  wrt_filter~ : Bool,
) -> Value raise TfError {
  let (_, xs, ws) = dilation_argmax(host(x).view(), host(filter).view(), info)
  let d = host(dy).view()
  let shape = if wrt_filter { filter.shape } else { x.shape }
  let r = out(F32, size_of(shape))
  for i in 0..<xs.length() {
    if xs[i] >= 0 {
      let p = if wrt_filter { ws[i] } else { xs[i] }
      r[p] = r[p] + d[i]
    }
  }
  Value::host(shape, Buffer::seal(F32, r))
}

///|
fn batch_norm(
  x : Value,
  mean : Value,
  variance : Value,
  offset : Value,
  scale : Value,
  epsilon : Double,
) -> Value raise TfError {
  let a = host(x).view()
  let m = host(mean).view()
  let v = host(variance).view()
  let o = host(offset).view()
  let s = host(scale).view()
  let r = out(F32, a.length())
  let (nm, nv, no, ns) = (m.length(), v.length(), o.length(), s.length())
  for i in 0..<a.length() {
    r[i] = o[i % no] +
      (a[i] - m[i % nm]) * s[i % ns] / (v[i % nv] + epsilon).sqrt()
  }
  Value::host(x.shape, Buffer::seal(F32, r))
}

///|
fn lrn(
  x : Value,
  radius : Int32,
  bias : Double,
  alpha : Double,
  beta : Double,
) -> Value raise TfError {
  let a = host(x).view()
  let r = out(F32, a.length())
  let channels = last_dim(x.shape)
  for i in 0..<a.length() {
    let c = i % channels
    let mut sum = 0.0
    for k in Int32::max(0, c - radius)..<Int32::min(channels, c + radius + 1) {
      let z = a[i - c + k]
      sum += z * z
    }
    r[i] = a[i] * @math.pow(bias + alpha * sum, -beta)
  }
  Value::host(x.shape, Buffer::seal(F32, r))
}

///|
fn lrn_grad(
  x : Value,
  y : Value,
  dy : Value,
  radius : Int32,
  bias : Double,
  alpha : Double,
  beta : Double,
) -> Value raise TfError {
  let a = host(x).view()
  let b = host(y).view()
  let d = host(dy).view()
  let r = out(F32, a.length())
  let channels = last_dim(x.shape)
  for i in 0..<a.length() {
    let c = i % channels
    let from = i - c + Int32::max(0, c - radius)
    let to = i - c + Int32::min(channels, c + radius + 1)
    let mut norm = 0.0
    for k in from..<to {
      norm += a[k] * a[k]
    }
    norm = alpha * norm + bias
    for k in from..<to {
      let mut g = -2.0 * alpha * beta * a[k] * b[i] / norm
      if k == i {
        g += @math.pow(norm, -beta)
      }
      r[k] = r[k] + g * d[i]
    }
  }
  Value::host(x.shape, Buffer::seal(F32, r))
}
