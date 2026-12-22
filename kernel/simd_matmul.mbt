// Matrix multiplication, which convolutions are built on as well.
//
// The right-hand side is first copied into panels: groups of `PANEL` columns, stored
// row by row. The innermost kernel then multiplies four rows of the left-hand side
// with one panel, and keeps all intermediate sums in registers.

///|
const PANEL : Int32 = 8

///|
/// Number of rows of a panel used at a time, so that they stay in the L1 cache.
const DEPTH : Int32 = 256

///|
/// Number of elements a packed matrix takes.
fn panels_size(rows : Int32, cols : Int32) -> Int32 {
  rows * ((cols + PANEL - 1) / PANEL * PANEL)
}

///|
/// Packs the matrix whose element `(k, j)` is `b[from + k * row + j * col]`. Missing
/// columns of the last panel are zero.
fn pack_panels(
  b : FixedArray[Float],
  from : Int32,
  row : Int32,
  col : Int32,
  rows : Int32,
  cols : Int32,
  r : FixedArray[Float],
) -> Unit {
  let mut o = 0
  for p = 0; p < cols; p = p + PANEL {
    let width = Int32::min(PANEL, cols - p)
    let mut at = from + p * col
    if width == PANEL && col == 1 && rows > 0 {
      check_floats(r, o, rows * PANEL)
      check_floats(b, at, (rows - 1) * row + PANEL)
      let src = as_bytes(b)
      let dst = as_bytes(r)
      for _ in 0..<rows {
        store(dst, o, load(src, at))
        store(dst, o + 4, load(src, at + 4))
        o += PANEL
        at += row
      }
    } else {
      for _ in 0..<rows {
        for j in 0..<width {
          r[o + j] = b[at + j * col]
        }
        for j in width..<PANEL {
          r[o + j] = 0
        }
        o += PANEL
        at += row
      }
    }
  }
}

///|
/// `r[i, j] += sum(a[i, k] * panel[k, j])` for 4 rows, 8 columns and `depth` values
/// of `k`.
fn kernel_4x8(
  a : FixedArray[Float],
  ao : Int32,
  a_row : Int32,
  depth : Int32,
  b : FixedArray[Float],
  bo : Int32,
  r : FixedArray[Float],
  ro : Int32,
  r_row : Int32,
) -> Unit {
  check_floats(a, ao, 3 * a_row + depth)
  check_floats(b, bo, depth * PANEL)
  check_floats(r, ro, 3 * r_row + PANEL)
  let (x, y, z) = (as_bytes(a), as_bytes(b), as_bytes(r))
  let (r0, r1, r2, r3) = (ro, ro + r_row, ro + 2 * r_row, ro + 3 * r_row)
  let mut s00 = load(z, r0)
  let mut s01 = load(z, r0 + 4)
  let mut s10 = load(z, r1)
  let mut s11 = load(z, r1 + 4)
  let mut s20 = load(z, r2)
  let mut s21 = load(z, r2 + 4)
  let mut s30 = load(z, r3)
  let mut s31 = load(z, r3 + 4)
  let mut p0 = ao * 4
  let mut p1 = p0 + a_row * 4
  let mut p2 = p1 + a_row * 4
  let mut p3 = p2 + a_row * 4
  let mut q = bo * 4
  for _ in 0..<depth {
    let b0 = @simd.v128_load(y, q)
    let b1 = @simd.v128_load(y, q + 16)
    let v = @simd.v128_load32_splat(x, p0)
    s00 = @simd.f32x4_add(s00, @simd.f32x4_mul(v, b0))
    s01 = @simd.f32x4_add(s01, @simd.f32x4_mul(v, b1))
    let v = @simd.v128_load32_splat(x, p1)
    s10 = @simd.f32x4_add(s10, @simd.f32x4_mul(v, b0))
    s11 = @simd.f32x4_add(s11, @simd.f32x4_mul(v, b1))
    let v = @simd.v128_load32_splat(x, p2)
    s20 = @simd.f32x4_add(s20, @simd.f32x4_mul(v, b0))
    s21 = @simd.f32x4_add(s21, @simd.f32x4_mul(v, b1))
    let v = @simd.v128_load32_splat(x, p3)
    s30 = @simd.f32x4_add(s30, @simd.f32x4_mul(v, b0))
    s31 = @simd.f32x4_add(s31, @simd.f32x4_mul(v, b1))
    p0 += 4
    p1 += 4
    p2 += 4
    p3 += 4
    q += 32
  }
  store(z, r0, s00)
  store(z, r0 + 4, s01)
  store(z, r1, s10)
  store(z, r1 + 4, s11)
  store(z, r2, s20)
  store(z, r2 + 4, s21)
  store(z, r3, s30)
  store(z, r3 + 4, s31)
}

///|
/// `kernel_4x8` for a single row.
fn kernel_1x8(
  a : FixedArray[Float],
  ao : Int32,
  depth : Int32,
  b : FixedArray[Float],
  bo : Int32,
  r : FixedArray[Float],
  ro : Int32,
) -> Unit {
  check_floats(a, ao, depth)
  check_floats(b, bo, depth * PANEL)
  check_floats(r, ro, PANEL)
  let (x, y, z) = (as_bytes(a), as_bytes(b), as_bytes(r))
  let mut s0 = load(z, ro)
  let mut s1 = load(z, ro + 4)
  for k in 0..<depth {
    let v = @simd.v128_load32_splat(x, (ao + k) * 4)
    let q = (bo + k * PANEL) * 4
    s0 = @simd.f32x4_add(s0, @simd.f32x4_mul(v, @simd.v128_load(y, q)))
    s1 = @simd.f32x4_add(s1, @simd.f32x4_mul(v, @simd.v128_load(y, q + 16)))
  }
  store(z, ro, s0)
  store(z, ro + 4, s1)
}

///|
/// `r += a * b` for a dense `[rows, inner]` matrix `a` starting at `ao`, a packed
/// `[inner, cols]` matrix `b`, and a dense `r` starting at `ro`.
fn multiply_add(
  a : FixedArray[Float],
  ao : Int32,
  rows : Int32,
  inner : Int32,
  b : FixedArray[Float],
  cols : Int32,
  r : FixedArray[Float],
  ro : Int32,
) -> Unit {
  let edge = alloc_f32(4 * PANEL)
  for k0 = 0; k0 < inner; k0 = k0 + DEPTH {
    let depth = Int32::min(DEPTH, inner - k0)
    for p = 0; p < cols; p = p + PANEL {
      let width = Int32::min(PANEL, cols - p)
      let bo = p * inner + k0 * PANEL
      let mut i = 0
      while i < rows {
        let height = if rows - i >= 4 { 4 } else { 1 }
        let at = ao + i * inner + k0
        let to = ro + i * cols + p
        // The kernels always write whole panels: go through `edge` for the others.
        let (target, start, step) = if width == PANEL {
          (r, to, cols)
        } else {
          edge.fill(0)
          (edge, 0, PANEL)
        }
        if height == 4 {
          kernel_4x8(a, at, inner, depth, b, bo, target, start, step)
        } else {
          kernel_1x8(a, at, depth, b, bo, target, start)
        }
        if width < PANEL {
          for y in 0..<height {
            for j in 0..<width {
              let o = to + y * cols + j
              r[o] = r[o] + edge[y * PANEL + j]
            }
          }
        }
        i += height
      }
    }
  }
}

///|
/// Writes the transpose of the `[rows, cols]` matrix at `ao` to `ro`.
fn transpose_floats(
  a : FixedArray[Float],
  ao : Int32,
  rows : Int32,
  cols : Int32,
  r : FixedArray[Float],
  ro : Int32,
) -> Unit {
  check_floats(a, ao, rows * cols)
  check_floats(r, ro, rows * cols)
  let src = as_bytes(a)
  let dst = as_bytes(r)
  let block = 32
  let whole_rows = rows & -4
  let whole_cols = cols & -4
  // Work on small tiles, to use every cache line completely while it is loaded.
  for i0 = 0; i0 < whole_rows; i0 = i0 + block {
    let i1 = Int32::min(i0 + block, whole_rows)
    for j0 = 0; j0 < whole_cols; j0 = j0 + block {
      let j1 = Int32::min(j0 + block, whole_cols)
      for i = i0; i < i1; i = i + 4 {
        for j = j0; j < j1; j = j + 4 {
          let s = ao + i * cols + j
          let a0 = load(src, s)
          let a1 = load(src, s + cols)
          let a2 = load(src, s + 2 * cols)
          let a3 = load(src, s + 3 * cols)
          let t0 = zip_low(a0, a1)
          let t1 = zip_high(a0, a1)
          let t2 = zip_low(a2, a3)
          let t3 = zip_high(a2, a3)
          let d = ro + j * rows + i
          store(dst, d, low_halves(t0, t2))
          store(dst, d + rows, high_halves(t0, t2))
          store(dst, d + 2 * rows, low_halves(t1, t3))
          store(dst, d + 3 * rows, high_halves(t1, t3))
        }
      }
    }
  }
  for i in 0..<rows {
    for j in (if i < whole_rows { whole_cols } else { 0 })..<cols {
      r[ro + j * rows + i] = a[ao + i * cols + j]
    }
  }
}

///|
/// `[a0, b0, a1, b1]`
#inline
fn zip_low(a : V128, b : V128) -> V128 {
  @simd.i8x16_shuffle(
    a, b, 0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23,
  )
}

///|
/// `[a2, b2, a3, b3]`
#inline
fn zip_high(a : V128, b : V128) -> V128 {
  @simd.i8x16_shuffle(
    a, b, 8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31,
  )
}

///|
/// `[a0, a1, b0, b1]`
#inline
fn low_halves(a : V128, b : V128) -> V128 {
  @simd.i8x16_shuffle(
    a, b, 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
  )
}

///|
/// `[a2, a3, b2, b3]`
#inline
fn high_halves(a : V128, b : V128) -> V128 {
  @simd.i8x16_shuffle(
    a, b, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31,
  )
}

///|
/// Handles permutations that swap two blocks of adjacent dimensions, optionally
/// within a batch.
fn simd_transpose(x : Value, perm : Array[Int32]) -> Value? raise TfError {
  guard floats(x) is Some(a) else { return None }
  // Dimensions that stay adjacent act as one, and those of size 1 do not matter.
  let kept = perm.filter(d => x.shape[d] != 1)
  let order = kept.copy()
  order.sort()
  let blocks : Array[(Int32, Int32)] = []
  let mut previous = -1
  for d in kept {
    let position = order.search(d).unwrap()
    if blocks.length() > 0 && position == previous + 1 {
      let (first, size) = blocks[blocks.length() - 1]
      blocks[blocks.length() - 1] = (first, size * x.shape[d])
    } else {
      blocks.push((position, x.shape[d]))
    }
    previous = position
  }
  let shape = perm.map(d => x.shape[d])
  if blocks.length() <= 1 {
    // The elements stay in order.
    let r = alloc_f32(a.length())
    copy_floats(a, 0, r, 0, a.length())
    return Some(Value::host(shape, F32(r)))
  }
  let (batch, rows, cols) = match blocks {
    // The second block comes first in the input.
    [(_, cols), (0, rows)] => (1, rows, cols)
    [(0, batch), (_, cols), (_, rows)] => (batch, rows, cols)
    _ => return None
  }
  let r = alloc_f32(a.length())
  let size = rows * cols
  for b in 0..<batch {
    transpose_floats(a, b * size, rows, cols, r, b * size)
  }
  Some(Value::host(shape, F32(r)))
}

///|
fn simd_mat_mul(
  a : Value,
  b : Value,
  transpose_a : Bool,
  transpose_b : Bool,
) -> Value? raise TfError {
  guard floats(a) is Some(x) && floats(b) is Some(y) else { return None }
  let ba = a.shape[0]
  let bb = b.shape[0]
  let batches = Int32::max(ba, bb)
  let (rows, inner) = if transpose_a {
    (a.shape[2], a.shape[1])
  } else {
    (a.shape[1], a.shape[2])
  }
  let cols = if transpose_b { b.shape[1] } else { b.shape[2] }
  guard batches * rows * cols < 0x1fffffff else { return None }
  let x = if transpose_a {
    let t = alloc_f32(x.length())
    for n in 0..<ba {
      transpose_floats(x, n * rows * inner, inner, rows, t, n * rows * inner)
    }
    t
  } else {
    x
  }
  let (row, col) = if transpose_b { (1, inner) } else { (cols, 1) }
  let panels = alloc_f32(panels_size(inner, cols))
  let r = alloc_f32(batches * rows * cols)
  for n in 0..<batches {
    if n < bb {
      pack_panels(y, n * inner * cols, row, col, inner, cols, panels)
    }
    let ao = if ba == 1 { 0 } else { n * rows * inner }
    multiply_add(x, ao, rows, inner, panels, cols, r, n * rows * cols)
  }
  Some(Value::host([batches, rows, cols], F32(r)))
}
