// Products with matrices that take 4 or 8 bits for each element, see `Packing` in the
// package `kernel`. The shaders unpack the integers right where they use them.

///|
type Packing = @kernel.Packing

///|
/// Whether all integers of a word belong to the same group.
fn Packing::has_whole_words(self : Packing) -> Bool {
  self.group % self.per_word() == 0
}

///|
/// Sizes that the functions below need.
fn Packing::params(self : Packing) -> Array[(String, Param)] {
  [
    ("words", Int(self.words())),
    ("groups", Int(self.groups())),
    ("group", Int(self.group)),
  ]
}

///|
/// `fn four(row: i32, j: i32) -> vec4<f32>` with the elements `j` to `j + 3` of a row, for `j`
/// divisible by four. What is after the end of the row is zero.
fn Packing::four_code(self : Packing) -> String {
  let integers = if self.bits == 4 {
    (
      #|  let word = bitcast<u32>(words[row * u.words + j / 8]);
      #|  let n = vec4<i32>(vec4<u32>(word >> u32(j % 8 * 4)) << vec4<u32>(28, 24, 20, 16)) >> vec4<u32>(28);
      #|
    )
  } else {
    (
      #|  let n = unpack4xI8(bitcast<u32>(words[row * u.words + j / 4]));
      #|
    )
  }
  // The unused integers are zero, so any scale does for them.
  let scaled = if self.group % 4 == 0 {
    (
      #|  return vec4<f32>(n) * scales[row * u.groups + j / u.group];
      #|
    )
  } else {
    (
      #|  let g = row * u.groups + min((vec4<i32>(j) + vec4<i32>(0, 1, 2, 3)) / u.group, vec4<i32>(u.groups - 1));
      #|  return vec4<f32>(n) * vec4<f32>(scales[g.x], scales[g.y], scales[g.z], scales[g.w]);
      #|
    )
  }
  "fn four(row: i32, j: i32) -> vec4<f32> {\n\{integers}\{scaled}}\n"
}

///|
fn Packing::name(self : Packing) -> String {
  let groups = if self.has_whole_words() {
    "words"
  } else if self.group % 4 == 0 {
    "fours"
  } else {
    "any"
  }
  "packed\{self.bits}.\{groups}"
}

///|
/// Up to this many rows, `packed_vectors` is at least as fast as sharing the unpacked
/// numbers: for one row and a matrix of 50257 x 768 with 4 bits, 0.3 instead of 1.1 ms.
const FEW_ROWS : Int32 = 2

///|
fn WebGpuBackend::packed_mat_mul(
  self : WebGpuBackend,
  x : Value,
  words : Value,
  scales : Value,
  packing : Packing,
) -> Value? raise TfError {
  let (batch, rows, inner) = (x.shape[0], x.shape[1], x.shape[2])
  let cols = words.shape[0]
  // The CPU kernel reports what is wrong.
  guard x.dtype == F32 &&
    inner == packing.columns &&
    words.shape == [cols, packing.words()] &&
    scales.shape == [cols, packing.groups()] else {
    return None
  }
  let wide = []
  if inner % 4 == 0 {
    wide.push("a")
  }
  if cols % 4 == 0 {
    wide.push("r")
  }
  let j = {
    ..job(
      packing.name(),
      [("a", x), ("words", words), ("scales", scales)],
      packing.params(),
    ),
    wide,
  }
  if batch * rows <= FEW_ROWS {
    return Some(self.packed_vectors(j, [batch, rows, cols], inner, packing))
  }
  let j = { ..j, params: [..j.params, ("batch_a", Int(rows * inner))], }
  self.multiply(
    j,
    [batch, rows, cols],
    batch,
    rows,
    inner,
    cols,
    () => {
      let rest =
        #|fn block_b(batch: i32, k: i32, col: i32) -> mat4x4<f32> {
        #|  var m = mat4x4<f32>();
        #|  for (var c = 0; c < 4 && col + c < u.cols; c++) { m[c] = four(col + c, k); }
        #|  return transpose(m);
        #|}
        #|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
        #|  return (batch * u.rows + row) * u.cols + col;
        #|}
        #|
      block_code("a", "u.rows", "u.inner", inner % 4 == 0) +
      packing.four_code() +
      rest
    },
    blocks=true,
  )
}

///|
/// Products with a few vectors, as when a text is written token by token. Nothing can be
/// shared then, so every invocation just walks along the rows of the matrix it needs.
fn WebGpuBackend::packed_vectors(
  self : WebGpuBackend,
  j : Job,
  shape : Array[Int32],
  inner : Int32,
  packing : Packing,
) -> Value raise TfError {
  let cols = shape[2]
  let lanes = if j.wide.contains("r") { 4 } else { 1 }
  let j = {
    ..j,
    name: "vectors.\{j.name}",
    params: [..j.params, ("inner", Int(inner)), ("cols", Int(cols))],
  }
  let (j, groups) = j.for_each(size_of(shape) / lanes)
  let code = () => {
    let a = if j.wide.contains("a") {
      "fn four_a(at: i32) -> vec4<f32> { return a[at / 4]; }\n"
    } else {
      (
        #|fn four_a(at: i32) -> vec4<f32> {
        #|  let left = u.inner - at % u.inner;
        #|  var v = vec4<f32>(a[at], 0, 0, 0);
        #|  if (left > 1) { v.y = a[at + 1]; }
        #|  if (left > 2) { v.z = a[at + 2]; }
        #|  if (left > 3) { v.w = a[at + 3]; }
        #|  return v;
        #|}
        #|
      )
    }
    let each_lane = (f : (Int32) -> String) => Array::makei(lanes, f).join("\n")
    let sums = each_lane(c => "  var sum\{c} = 0.0;")
    let result = if lanes == 4 {
      "vec4<f32>(sum0, sum1, sum2, sum3)"
    } else {
      "sum0"
    }
    let loop_ = if packing.has_whole_words() {
      // Integers are summed up first, and scaled once for each group.
      let per_word = packing.per_word()
      let add = if packing.bits == 4 {
        each_lane(c => {
          (
            $|      let w\{c} = bitcast<u32>(words[(col + \{c}) * u.words + k / 8]);
            $|      part\{c} += dot(x0, vec4<f32>(vec4<i32>(vec4<u32>(w\{c}) << LOW) >> TOP)) + dot(x1, vec4<f32>(vec4<i32>(vec4<u32>(w\{c}) << HIGH) >> TOP));
          )
        })
      } else {
        each_lane(c => {
          "      part\{c} += dot(x0, vec4<f32>(unpack4xI8(bitcast<u32>(words[(col + \{c}) * u.words + k / 4]))));"
        })
      }
      let second = if packing.bits == 4 {
        "\n      var x1 = vec4<f32>(); if (k + 4 < u.inner) { x1 = four_a(from_ + k + 4); }"
      } else {
        ""
      }
      (
        $|  for (var g = 0; g < u.groups; g++) {
        $|\{each_lane(c => "    var part\{c} = 0.0;")}
        $|    let end = min((g + 1) * u.group, u.inner);
        $|    for (var k = g * u.group; k < end; k += \{per_word}) {
        $|      let x0 = four_a(from_ + k);\{second}
        $|\{add}
        $|    }
        $|\{each_lane(c => "    sum\{c} += part\{c} * scales[(col + \{c}) * u.groups + g];")}
        $|  }
      )
    } else {
      (
        $|  for (var k = 0; k < u.inner; k += 4) {
        $|    let x0 = four_a(from_ + k);
        $|\{each_lane(c => "    sum\{c} += dot(x0, four(col + \{c}, k));")}
        $|  }
      )
    }
    (
      $|const LOW = vec4<u32>(28, 24, 20, 16);
      $|const HIGH = vec4<u32>(12, 8, 4, 0);
      $|const TOP = vec4<u32>(28);
      $|\{a}\{packing.four_code()}fn element(i: i32) {
      $|  let col = i * \{lanes} % u.cols;
      $|  let from_ = i * \{lanes} / u.cols * u.inner;
      $|\{sums}
      $|\{loop_}
      $|  finish(i, \{result});
      $|}
      $|\{EACH}
    )
  }
  self.hold(j, F32, shape, code, groups)
}

///|
fn WebGpuBackend::packed_gather(
  self : WebGpuBackend,
  words : Value,
  scales : Value,
  indices : Value,
  packing : Packing,
) -> Value? raise TfError {
  let rows = words.shape[0]
  guard indices.dtype == I32 &&
    words.shape == [rows, packing.words()] &&
    scales.shape == [rows, packing.groups()] &&
    !self.out_of_range(indices, [rows]) else {
    return None
  }
  let { columns, .. } = packing
  let shape = [..indices.shape, columns]
  let j = job(
    "gather.\{packing.name()}",
    [("words", words), ("scales", scales), ("ids", indices)],
    [..packing.params(), ("columns", Int(columns))],
  )
  Some(
    self.each(j, F32, shape, () => {
      packing.four_code() +
      (
        #|fn element(i: i32) {
        #|  let j = i % u.columns;
        #|  r[i] = four(ids[i / u.columns], j / 4 * 4)[j % 4];
        #|}
      )
    }),
  )
}

///|
pub impl Backend for WebGpuBackend with fn overwrite(self, x, begin~, part) {
  let entry = self.entry(x.data)
  // Plans may still want to read the old elements.
  guard entry.owners == 1 &&
    entry.plan is None &&
    x.dtype is (F32 | I32 | Bool) &&
    x.dtype == part.dtype else {
    return false
  }
  let rank = x.shape.length()
  let strides = @kernel.strides_of(x.shape)
  let part_strides = @kernel.strides_of(part.shape)
  let mut offset = 0
  for d, b in begin {
    offset += b * strides[d]
  }
  let j = job(
    "overwrite\{rank}",
    [("x", part)],
    [
      ("offset", Int(offset)),
      ..numbered("s", strides),
      ..numbered("o", part_strides),
    ],
  )
  self.on_gpu(part) |> ignore
  self.each(
    j,
    x.dtype,
    x.shape,
    () => {
      let steps = Array::makei(rank, d => {
        "  at += rest / u.o\{d} * u.s\{d}; rest %= u.o\{d};\n"
      }).join("")
      "fn element(i: i32) {\n  var rest = i;\n  var at = u.offset;\n\{steps}  r[at] = x[i];\n}"
    },
    count=size_of(part.shape),
    into=x,
  )
  |> ignore
  // A copy on the host is out of date, and so is one that is on its way.
  entry.host = None
  entry.changes += 1
  true
}
