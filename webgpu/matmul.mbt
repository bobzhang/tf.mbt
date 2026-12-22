// One shader multiplies all matrices, including those that convolutions and their
// gradients are made of. The matrices are given as functions, see `conv.mbt`.
//
// Each workgroup computes a tile of 32 x 32 elements. For 32 rows of `b` at a time, it
// copies the parts of `a` and `b` it needs into its own memory, where its 64
// invocations use them repeatedly.

///|
/// Products are split until there are this many tiles, if that leaves
const PARALLEL_TILES : Int32 = 256

///|
/// at least this many products for each element.
const MIN_PART : Int32 = 128

///|
/// `r = a * b`, with `a` of shape `[batch, rows, inner]` and `b` of `[batch, inner,
/// cols]`.
///
/// `code` must define `fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32>` and `fn
/// read_b(batch: i32, k: i32, col: i32) -> vec4<f32>`, returning the elements of four
/// adjacent columns. Both get only called with a valid row, but the columns may be out of
/// range: those of `a` must be zero then, those of `b` do not matter.
///
/// With `blocks`, it defines `fn block_a(batch: i32, row: i32, k: i32) -> mat4x4<f32>` and
/// `block_b(batch, k, col)` instead, which return four such rows. If they are out of range,
/// those of `a` do not matter, and those of `b` must be zero.
///
/// It must also define `fn result_index(batch: i32, row: i32, col: i32) -> i32`.
fn WebGpuBackend::multiply(
  self : WebGpuBackend,
  j : Job,
  shape : Array[Int32],
  batch : Int32,
  rows : Int32,
  inner : Int32,
  cols : Int32,
  code : () -> String,
  blocks~ : Bool = false,
) -> Value? raise TfError {
  // The gradients of filters and dense layers are small sums over many pixels or
  // examples. A few tiles would keep only a part of the GPU busy, so different workgroups
  // sum up different parts.
  let tiles = (cols + 31) / 32 * ((rows + 31) / 32) * batch
  let parts = Int32::min(PARALLEL_TILES / tiles, inner / MIN_PART)
  let parts = Int32::max(parts, 1)
  let part = (inner + parts * 32 - 1) / (parts * 32) * 32
  let parts = (inner + part - 1) / part
  let groups = ((cols + 31) / 32, (rows + 31) / 32, batch * parts)
  guard groups.0 <= MAX_GROUPS &&
    groups.1 <= MAX_GROUPS &&
    groups.2 <= MAX_GROUPS else {
    return None
  }
  let j = {
    ..j,
    params: [
      ..j.params,
      ("rows", Int(rows)),
      ("inner", Int(inner)),
      ("cols", Int(cols)),
      ("parts", Int(parts)),
      ("part", Int(part)),
      ("size", Int(size_of(shape))),
    ],
  }
  let main =
    #|var<workgroup> tile_a: array<array<vec4<f32>, 8>, 32>;
    #|var<workgroup> tile_b: array<array<vec4<f32>, 8>, 32>;
    #|@compute @workgroup_size(8, 8)
    #|fn main(
    #|  @builtin(local_invocation_id) local: vec3<u32>,
    #|  @builtin(workgroup_id) group: vec3<u32>,
    #|) {
    #|  let batch = i32(group.z) / u.parts;
    #|  let index = i32(group.z) % u.parts;
    #|  let end = min((index + 1) * u.part, u.inner);
    #|  let x = i32(local.x);
    #|  let y = i32(local.y) * 4;
    #|  let row = i32(group.y) * 32 + y;
    #|  let col = i32(group.x) * 32 + x * 4;
    #|  var sums: array<vec4<f32>, 4>;
    #|  for (var start = index * u.part; start < end; start += 32) {
    #|    var a = mat4x4<f32>();
    #|    if (start + x * 4 < end) { a = block_a(batch, row, start + x * 4); }
    #|    var b = mat4x4<f32>();
    #|    if (start + y < end) { b = block_b(batch, start + y, col); }
    #|    for (var n = 0; n < 4; n++) {
    #|      tile_a[y + n][x] = a[n];
    #|      tile_b[y + n][x] = b[n];
    #|    }
    #|    workgroupBarrier();
    #|    for (var k = 0; k < 8; k++) {
    #|      let b0 = tile_b[k * 4][x];
    #|      let b1 = tile_b[k * 4 + 1][x];
    #|      let b2 = tile_b[k * 4 + 2][x];
    #|      let b3 = tile_b[k * 4 + 3][x];
    #|      for (var n = 0; n < 4; n++) {
    #|        let a = tile_a[y + n][k];
    #|        sums[n] += a.x * b0 + a.y * b1 + a.z * b2 + a.w * b3;
    #|      }
    #|    }
    #|    workgroupBarrier();
    #|  }
    #|  store(index * u.size, batch, row, col, sums);
    #|}
  let store = if j.wide.contains("r") {
    (
      #|fn store(from_: i32, batch: i32, row: i32, col: i32, sums: array<vec4<f32>, 4>) {
      #|  if (col >= u.cols) { return; }
      #|  for (var n = 0; n < 4; n++) {
      #|    if (row + n < u.rows) {
      #|      finish((from_ + result_index(batch, row + n, col)) / 4, sums[n]);
      #|    }
      #|  }
      #|}
      #|
    )
  } else {
    (
      #|fn store(from_: i32, batch: i32, row: i32, col: i32, sums: array<vec4<f32>, 4>) {
      #|  for (var n = 0; n < 4; n++) {
      #|    for (var c = 0; c < 4; c++) {
      #|      if (row + n < u.rows && col + c < u.cols) {
      #|        finish(from_ + result_index(batch, row + n, col + c), sums[n][c]);
      #|      }
      #|    }
      #|  }
      #|}
      #|
    )
  }
  let rows_to_blocks = if blocks {
    ""
  } else {
    (
      #|fn block_a(batch: i32, row: i32, k: i32) -> mat4x4<f32> {
      #|  var m = mat4x4<f32>();
      #|  for (var n = 0; n < 4; n++) {
      #|    if (row + n < u.rows) { m[n] = read_a(batch, row + n, k); }
      #|  }
      #|  return m;
      #|}
      #|fn block_b(batch: i32, k: i32, col: i32) -> mat4x4<f32> {
      #|  var m = mat4x4<f32>();
      #|  if (col >= u.cols) { return m; }
      #|  for (var n = 0; n < 4; n++) {
      #|    if (k + n < u.inner) { m[n] = read_b(batch, k + n, col); }
      #|  }
      #|  return m;
      #|}
      #|
    )
  }
  let products = self.hold(
    { ..j, name: "multiply.\{j.name}", },
    F32,
    if parts == 1 {
      shape
    } else {
      [parts, ..shape]
    },
    () => code() + rows_to_blocks + store + main,
    groups,
  )
  if parts == 1 {
    return Some(products)
  }
  let sum = self.reduce_block(Sum, products, 1, parts, size_of(shape), F32)
  self.drop(products)
  Some({ ..sum, shape, })
}

///|
/// `fn block_name(batch: i32, i: i32, j: i32) -> mat4x4<f32>` with the elements from row `i`
/// and column `j` of a matrix with `height` rows and `width` columns. What is outside is
/// zero, but with `aligned` columns, for which the matrix is bound as `vec4`, only the rows
/// may be.
fn block_code(
  name : String,
  height : String,
  width : String,
  aligned : Bool,
) -> String {
  if aligned {
    (
      $|fn block_\{name}(batch: i32, i: i32, j: i32) -> mat4x4<f32> {
      $|  let at = (batch * u.batch_\{name} + i * \{width} + j) / 4;
      $|  let row = \{width} / 4;
      $|  if (i + 4 <= \{height}) {
      $|    return mat4x4<f32>(\{name}[at], \{name}[at + row], \{name}[at + 2 * row], \{name}[at + 3 * row]);
      $|  }
      $|  var m = mat4x4<f32>();
      $|  for (var n = 0; n < 4 && i + n < \{height}; n++) { m[n] = \{name}[at + n * row]; }
      $|  return m;
      $|}
      $|
    )
  } else {
    (
      $|fn block_\{name}(batch: i32, i: i32, j: i32) -> mat4x4<f32> {
      $|  var m = mat4x4<f32>();
      $|  let at = batch * u.batch_\{name} + i * \{width} + j;
      $|  for (var n = 0; n < 4 && i + n < \{height}; n++) {
      $|    for (var c = 0; c < 4 && j + c < \{width}; c++) {
      $|      m[n][c] = \{name}[at + n * \{width} + c];
      $|    }
      $|  }
      $|  return m;
      $|}
      $|
    )
  }
}

///|
fn WebGpuBackend::mat_mul(
  self : WebGpuBackend,
  a : Value,
  b : Value,
  transpose_a : Bool,
  transpose_b : Bool,
) -> Value? raise TfError {
  guard a.dtype == F32 && b.dtype == F32 else { return None }
  let batch = Int32::max(a.shape[0], b.shape[0])
  let (rows, inner) = if transpose_a {
    (a.shape[2], a.shape[1])
  } else {
    (a.shape[1], a.shape[2])
  }
  let cols = if transpose_b { b.shape[1] } else { b.shape[2] }
  let name = "matrices" +
    (if transpose_a { ".ta" } else { "" }) +
    (if transpose_b { ".tb" } else { "" })
  let wide_a = a.shape[2] % 4 == 0
  let wide_b = b.shape[2] % 4 == 0
  let wide = []
  if wide_a {
    wide.push("a")
  }
  if wide_b {
    wide.push("b")
  }
  if cols % 4 == 0 {
    wide.push("r")
  }
  let j = {
    ..job(name, [("a", a), ("b", b)], [
      // Single matrices are repeated.
      ("batch_a", Int(if a.shape[0] == 1 { 0 } else { rows * inner })),
      ("batch_b", Int(if b.shape[0] == 1 { 0 } else { inner * cols })),
    ]),
    wide,
  }
  self.multiply(
    j,
    [batch, rows, cols],
    batch,
    rows,
    inner,
    cols,
    () => {
      let transposed = (name : String) => {
        (
          $|fn block_\{name}(batch: i32, i: i32, j: i32) -> mat4x4<f32> {
          $|  return transpose(block_\{name}t(batch, j, i));
          $|}
          $|
        )
      }
      let part_a = if transpose_a {
        block_code("a", "u.inner", "u.rows", wide_a).replace(
          old="fn block_a",
          new="fn block_at",
        ) +
        transposed("a")
      } else {
        block_code("a", "u.rows", "u.inner", wide_a)
      }
      let part_b = if transpose_b {
        block_code("b", "u.cols", "u.inner", wide_b).replace(
          old="fn block_b",
          new="fn block_bt",
        ) +
        transposed("b")
      } else {
        block_code("b", "u.inner", "u.cols", wide_b)
      }
      let index =
        #|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
        #|  return (batch * u.rows + row) * u.cols + col;
        #|}
        #|
      part_a + part_b + index
    },
    blocks=true,
  )
}
