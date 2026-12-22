///|
/// Ratio between input and output coordinates when resizing.
pub fn resize_scale(from : Int32, to : Int32, align_corners : Bool) -> Double {
  if align_corners && to > 1 {
    (from - 1).to_double() / (to - 1).to_double()
  } else {
    from.to_double() / to.to_double()
  }
}

///|
/// The two input coordinates to interpolate between, and the weight of the second.
pub fn bilinear_source(
  i : Int32,
  size : Int32,
  scale : Double,
  half_pixel : Bool,
) -> (Int32, Int32, Double) {
  let at = if half_pixel {
    scale * (i.to_double() + 0.5) - 0.5
  } else {
    scale * i.to_double()
  }
  let lo = Int32::max(0, at.floor().to_int())
  let hi = Int32::max(0, Int32::min(size - 1, at.ceil().to_int()))
  (lo, hi, at - lo.to_double())
}

///|
pub fn nearest_source(
  i : Int32,
  size : Int32,
  scale : Double,
  align_corners : Bool,
  half_pixel : Bool,
) -> Int32 {
  let at = scale * (i.to_double() + (if half_pixel { 0.5 } else { 0.0 }))
  let at = if align_corners { (at + 0.5).floor() } else { at.floor() }
  Int32::max(0, Int32::min(size - 1, at.to_int()))
}

///|
fn resize(
  images : Value,
  mode : Interpolation,
  size : (Int32, Int32),
  align_corners : Bool,
  half_pixel : Bool,
) -> Value raise TfError {
  guard images.shape is [batch, h, w, c] else {
    raise ShapeMismatch("Expected images of rank 4")
  }
  let shape = [batch, size.0, size.1, c]
  let row_scale = resize_scale(h, size.0, align_corners)
  let col_scale = resize_scale(w, size.1, align_corners)
  match mode {
    Nearest => {
      let rows = Array::makei(size.0, i => {
        nearest_source(i, h, row_scale, align_corners, half_pixel)
      })
      let cols = Array::makei(size.1, i => {
        nearest_source(i, w, col_scale, align_corners, half_pixel)
      })
      let index = mapped_index(images.shape, [
        Array::makei(batch, i => i),
        rows,
        cols,
        Array::makei(c, i => i),
      ])
      Value::host(shape, host(images).take(index))
    }
    Bilinear => {
      let a = host(images).view()
      let r = out(F32, size_of(shape))
      let cols = Array::makei(size.1, i => {
        bilinear_source(i, w, col_scale, half_pixel)
      })
      let mut o = 0
      for b in 0..<batch {
        for i in 0..<size.0 {
          let (top, bottom, fr) = bilinear_source(i, h, row_scale, half_pixel)
          let top = (b * h + top) * w
          let bottom = (b * h + bottom) * w
          for col in cols {
            let (left, right, fc) = col
            for k in 0..<c {
              let tl = a[(top + left) * c + k]
              let tr = a[(top + right) * c + k]
              let bl = a[(bottom + left) * c + k]
              let br = a[(bottom + right) * c + k]
              let t = tl + (tr - tl) * fc
              let u = bl + (br - bl) * fc
              r[o] = t + (u - t) * fr
              o += 1
            }
          }
        }
      }
      Value::host(shape, Buffer::seal(F32, r))
    }
  }
}

///|
/// Sends every element of `dy` back to the pixels it was computed from.
fn resize_grad(
  dy : Value,
  images : Value,
  mode : Interpolation,
  align_corners : Bool,
  half_pixel : Bool,
) -> Value raise TfError {
  guard images.shape is [batch, h, w, c] else {
    raise ShapeMismatch("Expected images of rank 4")
  }
  let (oh, ow) = (dy.shape[1], dy.shape[2])
  let row_scale = resize_scale(h, oh, align_corners)
  let col_scale = resize_scale(w, ow, align_corners)
  let d = host(dy).view()
  let r = out(F32, size_of(images.shape))
  let source = (i, size, scale) => {
    match mode {
      Nearest => {
        let n = nearest_source(i, size, scale, align_corners, half_pixel)
        (n, n, 0.0)
      }
      Bilinear => bilinear_source(i, size, scale, half_pixel)
    }
  }
  let mut o = 0
  for b in 0..<batch {
    for i in 0..<oh {
      let (top, bottom, fr) = source(i, h, row_scale)
      for j in 0..<ow {
        let (left, right, fc) = source(j, w, col_scale)
        for k in 0..<c {
          let v = d[o]
          o += 1
          let add = (row : Int32, col : Int32, weight : Double) => {
            let p = ((b * h + row) * w + col) * c + k
            r[p] = r[p] + v * weight
          }
          add(top, left, (1.0 - fr) * (1.0 - fc))
          add(top, right, (1.0 - fr) * fc)
          add(bottom, left, fr * (1.0 - fc))
          add(bottom, right, fr * fc)
        }
      }
    }
  }
  Value::host(images.shape, Buffer::seal(F32, r))
}

///|
fn crop_and_resize(
  image : Value,
  boxes : Value,
  box_indices : Value,
  mode : Interpolation,
  size : (Int32, Int32),
  extrapolation_value : Double,
) -> Value raise TfError {
  guard image.shape is [batch, h, w, c] else {
    raise ShapeMismatch("Expected images of rank 4")
  }
  let a = host(image).view()
  let box = host(boxes).view()
  let ids = host(box_indices).ints()
  let shape = [boxes.shape[0], size.0, size.1, c]
  let r = out(F32, size_of(shape))
  // Where output coordinate `i` falls between `from` and `to`.
  let source = (i : Int32, n : Int32, from : Double, to : Double, len : Int32) => {
    let last = (len - 1).to_double()
    if n > 1 {
      from * last + i.to_double() * ((to - from) * last / (n - 1).to_double())
    } else {
      0.5 * (from + to) * last
    }
  }
  for n in 0..<boxes.shape[0] {
    if ids[n] >= batch {
      continue
    }
    let base = ids[n] * h
    for i in 0..<size.0 {
      let y = source(i, size.0, box[n * 4], box[n * 4 + 2], h)
      for j in 0..<size.1 {
        let x = source(j, size.1, box[n * 4 + 1], box[n * 4 + 3], w)
        let o = ((n * size.0 + i) * size.1 + j) * c
        let inside = y >= 0 &&
          y <= (h - 1).to_double() &&
          x >= 0 &&
          x <= (w - 1).to_double()
        for k in 0..<c {
          let at = (row : Double, col : Double) => {
            a[((base + row.to_int()) * w + col.to_int()) * c + k]
          }
          r[o + k] = if !inside {
            extrapolation_value
          } else {
            match mode {
              Nearest => at((y + 0.5).floor(), (x + 0.5).floor())
              Bilinear => {
                let fx = x - x.floor()
                let tl = at(y.floor(), x.floor())
                let tr = at(y.floor(), x.ceil())
                let bl = at(y.ceil(), x.floor())
                let br = at(y.ceil(), x.ceil())
                let top = tl + (tr - tl) * fx
                let bottom = bl + (br - bl) * fx
                top + (bottom - top) * (y - y.floor())
              }
            }
          }
        }
      }
    }
  }
  Value::host(shape, Buffer::seal(F32, r))
}

///|
fn rotate_with_offset(
  image : Value,
  radians : Double,
  fill : Array[Double],
  center : (Double, Double),
) -> Value raise TfError {
  guard image.shape is [batch, h, w, c] else {
    raise ShapeMismatch("Expected images of rank 4")
  }
  let a = host(image).view()
  let r = out(image.dtype, a.length())
  let cx = center.0 * w.to_double()
  let cy = center.1 * h.to_double()
  let sin = @math.sin(radians)
  let cos = @math.cos(radians)
  let mut o = 0
  for b in 0..<batch {
    for row in 0..<h {
      for col in 0..<w {
        let dx = col.to_double() - cx
        let dy = row.to_double() - cy
        let x = (dx * cos - dy * sin + cx + 0.5).floor()
        let y = (dx * sin + dy * cos + cy + 0.5).floor()
        let inside = x >= 0 && x < w.to_double() && y >= 0 && y < h.to_double()
        for k in 0..<c {
          r[o] = if inside {
            a[((b * h + y.to_int()) * w + x.to_int()) * c + k]
          } else {
            fill[k]
          }
          o += 1
        }
      }
    }
  }
  Value::host(image.shape, Buffer::seal(image.dtype, r))
}

///|
fn FillMode::map(self : FillMode, x : Double, size : Int32) -> Double {
  let len = size.to_double()
  let clamp = (v : Double) => {
    if v < 0 {
      0.0
    } else if v > len - 1 {
      len - 1
    } else {
      v
    }
  }
  match self {
    Constant => x
    Nearest => clamp(x)
    _ if size <= 1 && (x < 0 || x > len - 1) => 0
    Reflect => {
      let period = 2.0 * len
      if x < 0 {
        let v = period * (-x / period).trunc() + x
        clamp(if v < -len { v + period } else { -v - 1 })
      } else if x > len - 1 {
        let v = x - period * (x / period).trunc()
        clamp(if v >= len { period - v - 1 } else { v })
      } else {
        x
      }
    }
    Wrap =>
      if x < 0 {
        clamp(x + len * ((-x / (len - 1)).trunc() + 1))
      } else if x > len - 1 {
        clamp(x - len * (x / (len - 1)).trunc())
      } else {
        x
      }
  }
}

///|
fn transform(
  image : Value,
  transforms : Value,
  mode : Interpolation,
  fill_mode : FillMode,
  fill_value : Double,
  size : (Int32, Int32),
) -> Value raise TfError {
  guard image.shape is [batch, h, w, c] else {
    raise ShapeMismatch("Expected images of rank 4")
  }
  let a = host(image).view()
  let t = host(transforms).view()
  let shape = [batch, size.0, size.1, c]
  let r = out(image.dtype, size_of(shape))
  for b in 0..<batch {
    let p = if transforms.shape[0] == 1 { 0 } else { b * 8 }
    for i in 0..<size.0 {
      for j in 0..<size.1 {
        let u = j.to_double()
        let v = i.to_double()
        let projection = t[p + 6] * u + t[p + 7] * v + 1
        let o = ((b * size.0 + i) * size.1 + j) * c
        if projection == 0 {
          for k in 0..<c {
            r[o + k] = fill_value
          }
          continue
        }
        let x = fill_mode.map(
          (t[p] * u + t[p + 1] * v + t[p + 2]) / projection,
          w,
        )
        let y = fill_mode.map(
          (t[p + 3] * u + t[p + 4] * v + t[p + 5]) / projection,
          h,
        )
        for k in 0..<c {
          let at = (row : Double, col : Double) => {
            if row >= 0 &&
              row < h.to_double() &&
              col >= 0 &&
              col < w.to_double() {
              a[((b * h + row.to_int()) * w + col.to_int()) * c + k]
            } else {
              fill_value
            }
          }
          r[o + k] = match mode {
            Nearest => at((y + 0.5).floor(), (x + 0.5).floor())
            Bilinear => {
              let y0 = y.floor()
              let x0 = x.floor()
              let y1 = y0 + 1
              let x1 = x0 + 1
              let top = (x1 - x) * at(y0, x0) + (x - x0) * at(y0, x1)
              let bottom = (x1 - x) * at(y1, x0) + (x - x0) * at(y1, x1)
              (y1 - y) * top + (y - y0) * bottom
            }
          }
        }
      }
    }
  }
  Value::host(shape, Buffer::seal(image.dtype, r))
}

///|
fn intersection_over_union(
  box : FixedArray[Double],
  i : Int32,
  j : Int32,
) -> Double {
  let lo = (b : Int32, k : Int32) => {
    Double::min(box[b * 4 + k], box[b * 4 + k + 2])
  }
  let hi = (b : Int32, k : Int32) => {
    Double::max(box[b * 4 + k], box[b * 4 + k + 2])
  }
  let area = (b : Int32) => (hi(b, 0) - lo(b, 0)) * (hi(b, 1) - lo(b, 1))
  let area_i = area(i)
  let area_j = area(j)
  if area_i <= 0 || area_j <= 0 {
    return 0
  }
  let overlap = (k : Int32) => {
    Double::max(
      Double::min(hi(i, k), hi(j, k)) - Double::max(lo(i, k), lo(j, k)),
      0,
    )
  }
  let both = overlap(0) * overlap(1)
  both / (area_i + area_j - both)
}

///|
priv struct Candidate {
  mut score : Double
  box : Int32
  mut suppress_from : Int32
}

///|
fn non_max_suppression(
  boxes : Value,
  scores : Value,
  max_output_size : Int32,
  iou_threshold : Double,
  score_threshold : Double,
  soft_nms_sigma : Double,
  pad : Bool,
) -> Array[Value] raise TfError {
  let box = host(boxes).view()
  let s = host(scores).view()
  let queue : Array[Candidate] = []
  for i in 0..<s.length() {
    if s[i] > score_threshold {
      queue.push({ score: s[i], box: i, suppress_from: 0, })
    }
  }
  // The best candidate goes last, where it is cheap to pop; ties go to the first box.
  let order = (a : Candidate, b : Candidate) => {
    let c = a.score.compare(b.score)
    if c == 0 {
      b.box.compare(a.box)
    } else {
      c
    }
  }
  queue.sort_by(order)
  let scale = if soft_nms_sigma > 0 { -0.5 / soft_nms_sigma } else { 0.0 }
  let picked = []
  let picked_scores = []
  while picked.length() < max_output_size {
    guard queue.pop() is Some(candidate) else { break }
    let original = candidate.score
    if original < score_threshold {
      break
    }
    // Overlap with boxes selected before `suppress_from` was already accounted for.
    let mut ignored = false
    for j = picked.length() - 1; j >= candidate.suppress_from; j = j - 1 {
      let iou = intersection_over_union(box, candidate.box, picked[j])
      if iou >= iou_threshold {
        ignored = true
        break
      }
      candidate.score *= @math.exp(scale * iou * iou)
      if candidate.score <= score_threshold {
        break
      }
    }
    candidate.suppress_from = picked.length()
    if !ignored {
      if candidate.score == original {
        picked.push(candidate.box)
        picked_scores.push(candidate.score)
      } else if candidate.score > score_threshold {
        // Its score was lowered, so other candidates may come first now.
        let mut at = queue.length()
        while at > 0 && order(queue[at - 1], candidate) > 0 {
          at -= 1
        }
        queue.insert(at, candidate)
      }
    }
  }
  let valid = picked.length()
  let n = if pad { max_output_size } else { valid }
  let indices = alloc_i32(n)
  let out_scores = alloc_f32(n)
  for i in 0..<valid {
    indices[i] = picked[i]
    out_scores[i] = Float::from_double(picked_scores[i])
  }
  let count = alloc_i32(1)
  count[0] = valid
  [
    Value::host([n], I32(indices)),
    Value::host([n], F32(out_scores)),
    Value::host([], I32(count)),
  ]
}
