// One shader multiplies all matrices, including those that convolutions and their
// gradients are made of. The matrices are given as functions, see `conv.mbt`.
//
// Each workgroup computes a tile of 32 x 32 elements. For 32 rows of `b` at a time, it
// copies the parts of `a` and `b` it needs into its own memory, where its 64
// invocations use them repeatedly.

///|
/// `r += a * b`, with `a` of shape `[batch, rows, inner]` and `b` of `[batch, inner,
/// cols]`.
///
/// `code` must define `fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32>` and `fn
/// read_b(batch: i32, k: i32, col: i32) -> vec4<f32>`, returning the elements of four
/// adjacent columns. Both get only called with a valid row, but the columns may be out of
/// range: those of `a` must be zero then, those of `b` do not matter. It must also define
/// `fn result_index(batch: i32, row: i32, col: i32) -> i32`.
fn WebGpuBackend::multiply(
  self : WebGpuBackend,
  j : Job,
  shape : Array[Int32],
  batch : Int32,
  rows : Int32,
  inner : Int32,
  cols : Int32,
  code : () -> String,
) -> Value? raise TfError {
  let groups = ((cols + 31) / 32, (rows + 31) / 32, batch)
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
    #|  let batch = i32(group.z);
    #|  let x = i32(local.x);
    #|  let y = i32(local.y) * 4;
    #|  let row = i32(group.y) * 32 + y;
    #|  let col = i32(group.x) * 32 + x * 4;
    #|  var sums: array<vec4<f32>, 4>;
    #|  for (var start = 0; start < u.inner; start += 32) {
    #|    for (var n = 0; n < 4; n++) {
    #|      var a = vec4<f32>(0);
    #|      if (row + n < u.rows && start + x * 4 < u.inner) {
    #|        a = read_a(batch, row + n, start + x * 4);
    #|      }
    #|      tile_a[y + n][x] = a;
    #|      var b = vec4<f32>(0);
    #|      if (start + y + n < u.inner && col < u.cols) {
    #|        b = read_b(batch, start + y + n, col);
    #|      }
    #|      tile_b[y + n][x] = b;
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
    #|  for (var n = 0; n < 4; n++) {
    #|    for (var c = 0; c < 4; c++) {
    #|      if (row + n < u.rows && col + c < u.cols) {
    #|        r[result_index(batch, row + n, col + c)] = sums[n][c];
    #|      }
    #|    }
    #|  }
    #|}
  Some(
    self.submit(
      { ..j, name: "multiply.\{j.name}", },
      F32,
      shape,
      () => code() + main,
      groups,
    ),
  )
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
  let j = job(name, [("a", a), ("b", b)], [
    // Single matrices are repeated.
    ("batch_a", Int(if a.shape[0] == 1 { 0 } else { rows * inner })),
    ("batch_b", Int(if b.shape[0] == 1 { 0 } else { inner * cols })),
  ])
  self.multiply(j, [batch, rows, cols], batch, rows, inner, cols, () => {
    let at_a = if transpose_a {
      "k * u.rows + row"
    } else {
      "row * u.inner + k"
    }
    let at_b = if transpose_b {
      "col * u.inner + k"
    } else {
      "k * u.cols + col"
    }
    (
      $|fn a_at(batch: i32, row: i32, k: i32) -> f32 {
      $|  if (k >= u.inner) { return 0.0; }
      $|  return a[batch * u.batch_a + \{at_a}];
      $|}
      $|fn b_at(batch: i32, k: i32, col: i32) -> f32 {
      $|  if (col >= u.cols) { return 0.0; }
      $|  return b[batch * u.batch_b + \{at_b}];
      $|}
      $|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
      $|  return vec4<f32>(a_at(batch, row, k), a_at(batch, row, k + 1),
      $|    a_at(batch, row, k + 2), a_at(batch, row, k + 3));
      $|}
      $|fn read_b(batch: i32, k: i32, col: i32) -> vec4<f32> {
      $|  return vec4<f32>(b_at(batch, k, col), b_at(batch, k, col + 1),
      $|    b_at(batch, k, col + 2), b_at(batch, k, col + 3));
      $|}
      $|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
      $|  return (batch * u.rows + row) * u.cols + col;
      $|}
      $|
    )
  })
}
