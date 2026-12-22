// Convolutions are matrix multiplications (see `multiply`): the inputs seen by one
// output pixel form a row of `window * in_channels` values, with zeros for padding.
// Shaders compute the elements of this matrix from their position.

///|
/// Positions of pixels and window elements, common to convolutions and poolings.
fn geometry_params(info : ConvInfo) -> Array[(String, Param)] {
  let (xb, xs, xc) = info.layout(output=false)
  let (yb, ys, yc) = info.layout(output=true)
  [
    ..numbered("f", info.filter_size),
    ..numbered("s", info.strides),
    ..numbered("p", info.pad_before),
    ..numbered("dl", info.dilations),
    ..numbered("m", info.in_size),
    ..numbered("n", info.out_size),
    ("xb", Int(xb)),
    ..numbered("x", xs),
    ("xc", Int(xc)),
    ("yb", Int(yb)),
    ..numbered("y", ys),
    ("yc", Int(yc)),
    ("ci", Int(info.in_channels)),
    ("co", Int(info.out_channels)),
  ]
}

///|
fn geometry(info : ConvInfo) -> String {
  let split = if info.format is ChannelsLast {
    "return vec3<i32>(i / channels / pixels, (i / channels) % pixels, i % channels);"
  } else {
    "return vec3<i32>(i / pixels / channels, i % pixels, (i / pixels) % channels);"
  }
  (
    $|const NOWHERE = vec3<i32>(-1);
    $|fn window_size() -> vec3<i32> { return vec3<i32>(u.f0, u.f1, u.f2); }
    $|fn in_size() -> vec3<i32> { return vec3<i32>(u.m0, u.m1, u.m2); }
    $|fn out_size() -> vec3<i32> { return vec3<i32>(u.n0, u.n1, u.n2); }
    $|fn position(i: i32, size: vec3<i32>) -> vec3<i32> {
    $|  return vec3<i32>(i / size.z / size.y, (i / size.z) % size.y, i % size.z);
    $|}
    $|// Batch, pixel and channel of an element.
    $|fn split(i: i32, channels: i32, pixels: i32) -> vec3<i32> {
    $|  \{split}
    $|}
    $|fn in_index(b: i32, at: vec3<i32>, c: i32) -> i32 {
    $|  return b * u.xb + at.x * u.x0 + at.y * u.x1 + at.z * u.x2 + c * u.xc;
    $|}
    $|fn out_index(b: i32, at: vec3<i32>, c: i32) -> i32 {
    $|  return b * u.yb + at.x * u.y0 + at.y * u.y1 + at.z * u.y2 + c * u.yc;
    $|}
    $|// The input that element `w` of the window at output `at` covers.
    $|fn covered(at: vec3<i32>, w: vec3<i32>) -> vec3<i32> {
    $|  let q = at * vec3<i32>(u.s0, u.s1, u.s2) - vec3<i32>(u.p0, u.p1, u.p2)
    $|    + w * vec3<i32>(u.dl0, u.dl1, u.dl2);
    $|  if (any(q < vec3<i32>(0)) || any(q >= in_size())) { return NOWHERE; }
    $|  return q;
    $|}
    $|// The output whose window covers input `at` with its element `w`.
    $|fn covering(at: vec3<i32>, w: vec3<i32>) -> vec3<i32> {
    $|  let step = vec3<i32>(u.s0, u.s1, u.s2);
    $|  let q = at + vec3<i32>(u.p0, u.p1, u.p2) - w * vec3<i32>(u.dl0, u.dl1, u.dl2);
    $|  if (any(q < vec3<i32>(0)) || any(q % step != vec3<i32>(0))) { return NOWHERE; }
    $|  let o = q / step;
    $|  if (any(o >= out_size())) { return NOWHERE; }
    $|  return o;
    $|}
    $|
  )
}

///|
/// Names have to tell apart the variants of `geometry`.
fn geometry_name(name : String, info : ConvInfo) -> String {
  if info.format is ChannelsLast {
    name
  } else {
    name + ".channels_first"
  }
}

///|
fn all_floats(xs : Array[Value]) -> Bool {
  xs.iter().all(x => x.dtype == F32)
}

///|
/// Element `k` of the row of an output pixel.
const PATCH : String =
  #|fn patch_at(b: i32, pixel: i32, k: i32) -> f32 {
  #|  let at = covered(position(pixel, out_size()), position(k / u.ci, window_size()));
  #|  if (at.x < 0) { return 0.0; }
  #|  return x[in_index(b, at, k % u.ci)];
  #|}
  #|

///|
/// Whether every output pixel only depends on the input pixel at the same place. Then
/// convolutions are products of the matrix of pixels and channels, without detours.
fn is_pointwise(info : ConvInfo) -> Bool {
  info.format is ChannelsLast &&
  size_of(info.filter_size) == 1 &&
  info.strides.iter().all(s => s == 1) &&
  info.in_size == info.out_size
}

///|
/// The same numbers as a single matrix.
fn as_matrix(x : Value, cols : Int32) -> Value {
  { ..x, shape: [1, size_of(x.shape) / cols, cols], }
}

///|
/// Binds the inputs or outputs as `vec4` for which this is possible.
fn Job::widen(self : Job, names : Array[(String, Bool)]) -> Job {
  let wide = names.filter(n => n.1).map(n => n.0)
  { ..self, wide, }
}

///|
/// Code to read four adjacent values.
fn read_four(name : String, wide : Bool, step : String) -> String {
  if wide {
    "return \{name}[i / 4];"
  } else {
    "return vec4<f32>(\{name}[i], \{name}[i + \{step}], \{name}[i + 2 * \{step}], \{name}[i + 3 * \{step}]);"
  }
}

///|
fn WebGpuBackend::conv(
  self : WebGpuBackend,
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([x, filter]) && size_of(info.out_shape) > 0 else {
    return None
  }
  let (ci, co) = (info.in_channels, info.out_channels)
  if is_pointwise(info) {
    let y = self.mat_mul(as_matrix(x, ci), as_matrix(filter, co), false, false)
    return y.map(y => { ..y, shape: info.out_shape, })
  }
  // Four adjacent values usually belong to the same pixel.
  let aligned = ci % 4 == 0
  let last = info.format is ChannelsLast
  let wide_x = aligned && last
  let wide_w = co % 4 == 0
  let name = if aligned { "conv.aligned" } else { "conv" }
  let j = job(
    geometry_name(name, info),
    [("x", x), ("w", filter)],
    geometry_params(info),
  ).widen([("x", wide_x), ("w", wide_w), ("r", wide_w && last)])
  self.multiply(
    j,
    info.out_shape,
    info.batch,
    size_of(info.out_size),
    size_of(info.filter_size) * info.in_channels,
    info.out_channels,
    () => {
      let read = if aligned {
        (
          $|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
          $|  let at = covered(position(row, out_size()), position(k / u.ci, window_size()));
          $|  if (at.x < 0) { return vec4<f32>(0); }
          $|  let i = in_index(batch, at, k % u.ci);
          $|  \{read_four("x", wide_x, "u.xc")}
          $|}
          $|
        )
      } else {
        PATCH +
        (
          #|fn a_at(batch: i32, row: i32, k: i32) -> f32 {
          #|  if (k >= u.inner) { return 0.0; }
          #|  return patch_at(batch, row, k);
          #|}
          #|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
          #|  return vec4<f32>(a_at(batch, row, k), a_at(batch, row, k + 1),
          #|    a_at(batch, row, k + 2), a_at(batch, row, k + 3));
          #|}
          #|
        )
      }
      let rest =
        $|fn read_b(batch: i32, k: i32, col: i32) -> vec4<f32> {
        $|  let i = k * u.co + col;
        $|  \{read_four("w", wide_w, "1")}
        $|}
        $|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
        $|  return out_index(batch, position(row, out_size()), col);
        $|}
        $|
      geometry(info) + read + rest
    },
  )
}

///|
/// Multiplies the transposed matrix of patches by `dy`.
fn WebGpuBackend::conv_backprop_filter(
  self : WebGpuBackend,
  x : Value,
  dy : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([x, dy]) else { return None }
  let (ci, co) = (info.in_channels, info.out_channels)
  if is_pointwise(info) {
    let y = self.mat_mul(as_matrix(x, ci), as_matrix(dy, co), true, false)
    return y.map(y => { ..y, shape: info.filter_shape, })
  }
  let pixels = size_of(info.out_size)
  let wide_r = co % 4 == 0
  let wide_dy = wide_r && info.format is ChannelsLast
  let j = job(
    geometry_name("conv_backprop_filter", info),
    [("x", x), ("dy", dy)],
    [..geometry_params(info), ("pixels", Int(pixels))],
  ).widen([("dy", wide_dy), ("r", wide_r)])
  self.multiply(
    j,
    info.filter_shape,
    1,
    size_of(info.filter_size) * info.in_channels,
    info.batch * pixels,
    info.out_channels,
    () => {
      let code =
        $|fn a_at(row: i32, k: i32) -> f32 {
        $|  if (k >= u.inner) { return 0.0; }
        $|  return patch_at(k / u.pixels, k % u.pixels, row);
        $|}
        $|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
        $|  return vec4<f32>(a_at(row, k), a_at(row, k + 1), a_at(row, k + 2), a_at(row, k + 3));
        $|}
        $|fn read_b(batch: i32, k: i32, col: i32) -> vec4<f32> {
        $|  let i = out_index(k / u.pixels, position(k % u.pixels, out_size()), col);
        $|  \{read_four("dy", wide_dy, "u.yc")}
        $|}
        $|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
        $|  return row * u.co + col;
        $|}
        $|
      geometry(info) + PATCH + code
    },
  )
}

///|
/// Every input pixel collects the outputs it contributed to: a row consists of `dy` at
/// the outputs whose windows cover the pixel, for all window elements.
fn WebGpuBackend::conv_backprop_input(
  self : WebGpuBackend,
  dy : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([dy, filter]) else { return None }
  let (ci, co) = (info.in_channels, info.out_channels)
  if is_pointwise(info) {
    let y = self.mat_mul(as_matrix(dy, co), as_matrix(filter, co), false, true)
    return y.map(y => { ..y, shape: info.in_shape, })
  }
  // Four adjacent values usually belong to the same pixel.
  let aligned = co % 4 == 0
  let last = info.format is ChannelsLast
  let wide_dy = aligned && last
  let name = if aligned {
    "conv_backprop_input.aligned"
  } else {
    "conv_backprop_input"
  }
  let j = job(
    geometry_name(name, info),
    [("dy", dy), ("w", filter)],
    geometry_params(info),
  ).widen([("dy", wide_dy), ("r", ci % 4 == 0 && last)])
  self.multiply(
    j,
    info.in_shape,
    info.batch,
    size_of(info.in_size),
    size_of(info.filter_size) * info.out_channels,
    info.in_channels,
    () => {
      let read = if aligned {
        (
          $|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
          $|  let at = covering(position(row, in_size()), position(k / u.co, window_size()));
          $|  if (at.x < 0) { return vec4<f32>(0); }
          $|  let i = out_index(batch, at, k % u.co);
          $|  \{read_four("dy", wide_dy, "u.yc")}
          $|}
          $|
        )
      } else {
        (
          #|fn a_at(batch: i32, row: i32, k: i32) -> f32 {
          #|  if (k >= u.inner) { return 0.0; }
          #|  let at = covering(position(row, in_size()), position(k / u.co, window_size()));
          #|  if (at.x < 0) { return 0.0; }
          #|  return dy[out_index(batch, at, k % u.co)];
          #|}
          #|fn read_a(batch: i32, row: i32, k: i32) -> vec4<f32> {
          #|  return vec4<f32>(a_at(batch, row, k), a_at(batch, row, k + 1),
          #|    a_at(batch, row, k + 2), a_at(batch, row, k + 3));
          #|}
          #|
        )
      }
      let code =
        #|fn read_b(batch: i32, k: i32, col: i32) -> vec4<f32> {
        #|  let i = (k / u.co * u.ci + col) * u.co + k % u.co;
        #|  return vec4<f32>(w[i], w[i + u.co], w[i + 2 * u.co], w[i + 3 * u.co]);
        #|}
        #|fn result_index(batch: i32, row: i32, col: i32) -> i32 {
        #|  return in_index(batch, position(row, in_size()), col);
        #|}
        #|
      geometry(info) + read + code
    },
  )
}

///|
/// Runs `body` for every window element `w` (a position).
fn for_window(body : String) -> String {
  (
    $|  for (var w0 = 0; w0 < u.f0; w0++) {
    $|  for (var w1 = 0; w1 < u.f1; w1++) {
    $|  for (var w2 = 0; w2 < u.f2; w2++) {
    $|    let w = vec3<i32>(w0, w1, w2);
    $|\{body}
    $|  }}}
    $|
  )
}

///|
/// Shaders that visit the window of every output element, or all windows that cover an
/// input element.
fn WebGpuBackend::window_job(
  self : WebGpuBackend,
  name : String,
  inputs : Array[(String, Value)],
  info : ConvInfo,
  out : DType,
  shape : Array[Int32],
  code : () -> String,
) -> Value raise TfError {
  let j = job(geometry_name(name, info), inputs, geometry_params(info))
  self.each(j, out, shape, () => geometry(info) + code())
}

///|
fn WebGpuBackend::depthwise(
  self : WebGpuBackend,
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([x, filter]) && size_of(info.out_shape) > 0 else {
    return None
  }
  let inputs = [("x", x), ("weights", filter)]
  Some(
    self.window_job("depthwise", inputs, info, F32, info.out_shape, () => {
      let body =
        #|    let q = covered(at, w);
        #|    if (q.x >= 0) {
        #|      let k = (w0 * u.f1 + w1) * u.f2 + w2;
        #|      sum += x[in_index(p.x, q, p.z / (u.co / u.ci))] * weights[k * u.co + p.z];
        #|    }
      (
        $|fn element(i: i32) {
        $|  let p = split(i, u.co, u.n0 * u.n1 * u.n2);
        $|  let at = position(p.y, out_size());
        $|  var sum = 0.0;
        $|\{for_window(body)}
        $|  r[i] = sum;
        $|}
      )
    }),
  )
}

///|
fn WebGpuBackend::depthwise_backprop_input(
  self : WebGpuBackend,
  dy : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([dy, filter]) else { return None }
  let inputs = [("dy", dy), ("weights", filter)]
  Some(
    self.window_job(
      "depthwise_backprop_input",
      inputs,
      info,
      F32,
      info.in_shape,
      () => {
        let body =
          #|    let o = covering(at, w);
          #|    if (o.x >= 0) {
          #|      let k = (w0 * u.f1 + w1) * u.f2 + w2;
          #|      for (var c = p.z * multiplier; c < (p.z + 1) * multiplier; c++) {
          #|        sum += dy[out_index(p.x, o, c)] * weights[k * u.co + c];
          #|      }
          #|    }
        (
          $|fn element(i: i32) {
          $|  let multiplier = u.co / u.ci;
          $|  let p = split(i, u.ci, u.m0 * u.m1 * u.m2);
          $|  let at = position(p.y, in_size());
          $|  var sum = 0.0;
          $|\{for_window(body)}
          $|  r[i] = sum;
          $|}
        )
      },
    ),
  )
}

///|
fn WebGpuBackend::depthwise_backprop_filter(
  self : WebGpuBackend,
  x : Value,
  dy : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([x, dy]) else { return None }
  let j = job(
    geometry_name("depthwise_backprop_filter", info),
    [("x", x), ("dy", dy)],
    [..geometry_params(info), ("batch", Int(info.batch))],
  )
  Some(
    self.each(j, F32, info.filter_shape, () => {
      let code =
        #|fn element(i: i32) {
        #|  let c = i % u.co;
        #|  let w = position(i / u.co, window_size());
        #|  let pixels = u.n0 * u.n1 * u.n2;
        #|  var sum = 0.0;
        #|  for (var pixel = 0; pixel < pixels; pixel++) {
        #|    let at = position(pixel, out_size());
        #|    let q = covered(at, w);
        #|    if (q.x < 0) { continue; }
        #|    for (var b = 0; b < u.batch; b++) {
        #|      sum += x[in_index(b, q, c / (u.co / u.ci))] * dy[out_index(b, at, c)];
        #|    }
        #|  }
        #|  r[i] = sum;
        #|}
      geometry(info) + code
    }),
  )
}

///|
/// For every output element, the flat index of the largest input element in its window,
/// or -1 if there is none.
fn WebGpuBackend::max_positions(
  self : WebGpuBackend,
  x : Value,
  info : ConvInfo,
) -> Value raise TfError {
  self.window_job("max_positions", [("x", x)], info, I32, info.out_shape, () => {
    let body =
      #|    let q = covered(at, w);
      #|    if (q.x >= 0) {
      #|      let k = in_index(p.x, q, p.z);
      #|      if (best < 0 || x[k] > x[best]) { best = k; }
      #|    }
    (
      $|fn element(i: i32) {
      $|  let p = split(i, u.co, u.n0 * u.n1 * u.n2);
      $|  let at = position(p.y, out_size());
      $|  var best = -1;
      $|\{for_window(body)}
      $|  r[i] = best;
      $|}
    )
  })
}

///|
/// The elements at the given positions, or 0 where they are negative.
fn WebGpuBackend::take(
  self : WebGpuBackend,
  x : Value,
  positions : Value,
) -> Value raise TfError {
  self.each(
    job("take", [("x", x), ("at", positions)], []),
    x.dtype,
    positions.shape,
    () => {
      let zero = "\{wgsl_type(x.dtype)}(0)"
      "fn element(i: i32) { if (at[i] < 0) { r[i] = \{zero}; } else { r[i] = x[at[i]]; } }"
    },
  )
}

///|
fn WebGpuBackend::max_pool(
  self : WebGpuBackend,
  x : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard size_of(info.out_shape) > 0 else { return None }
  let positions = self.max_positions(x, info)
  let result = self.take(x, positions)
  self.drop(positions)
  Some(result)
}

///|
fn WebGpuBackend::max_pool_with_argmax(
  self : WebGpuBackend,
  x : Value,
  info : ConvInfo,
  include_batch : Bool,
) -> Array[Value]? raise TfError {
  guard size_of(info.out_shape) > 0 else { return None }
  let positions = self.max_positions(x, info)
  let values = self.take(x, positions)
  if include_batch {
    return Some([values, positions])
  }
  let j = job("within_batch", [("x", positions)], [
    ("size", Int(size_of(info.in_shape) / info.batch)),
  ])
  let within = self.each(j, I32, info.out_shape, () => {
    "fn element(i: i32) { r[i] = x[i] % u.size; }"
  })
  self.drop(positions)
  Some([values, within])
}

///|
fn WebGpuBackend::max_pool_grad(
  self : WebGpuBackend,
  dy : Value,
  x : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard dy.dtype == F32 else { return None }
  let positions = self.max_positions(x, info)
  let inputs = [("dy", dy), ("best", positions)]
  let result = self.window_job(
    "max_pool_grad",
    inputs,
    info,
    F32,
    info.in_shape,
    () => {
      let body =
        #|    let o = covering(at, w);
        #|    if (o.x >= 0) {
        #|      let k = out_index(p.x, o, p.z);
        #|      if (best[k] == i) { sum += dy[k]; }
        #|    }
      (
        $|fn element(i: i32) {
        $|  let p = split(i, u.ci, u.m0 * u.m1 * u.m2);
        $|  let at = position(p.y, in_size());
        $|  var sum = 0.0;
        $|\{for_window(body)}
        $|  r[i] = sum;
        $|}
      )
    },
  )
  self.drop(positions)
  Some(result)
}

///|
fn WebGpuBackend::avg_pool(
  self : WebGpuBackend,
  x : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard size_of(info.out_shape) > 0 else { return None }
  Some(
    self.window_job("avg_pool", [("x", x)], info, F32, info.out_shape, () => {
      let body =
        #|    let q = covered(at, w);
        #|    if (q.x >= 0) { sum += f32(x[in_index(p.x, q, p.z)]); count += 1.0; }
      (
        $|fn element(i: i32) {
        $|  let p = split(i, u.co, u.n0 * u.n1 * u.n2);
        $|  let at = position(p.y, out_size());
        $|  var sum = 0.0;
        $|  var count = 0.0;
        $|\{for_window(body)}
        $|  r[i] = sum / max(count, 1.0);
        $|}
      )
    }),
  )
}

///|
fn WebGpuBackend::avg_pool_grad(
  self : WebGpuBackend,
  dy : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard dy.dtype == F32 else { return None }
  Some(
    self.window_job("avg_pool_grad", [("dy", dy)], info, F32, info.in_shape, () => {
      let body =
        #|    let o = covering(at, w);
        #|    if (o.x >= 0) { sum += dy[out_index(p.x, o, p.z)] / f32(window_count(o)); }
      (
        $|// Number of input elements the output averages over: padding does not count.
        $|fn window_count(at: vec3<i32>) -> i32 {
        $|  var count = vec3<i32>(0);
        $|  let start = at * vec3<i32>(u.s0, u.s1, u.s2) - vec3<i32>(u.p0, u.p1, u.p2);
        $|  let dilation = vec3<i32>(u.dl0, u.dl1, u.dl2);
        $|  for (var k = 0; k < max(u.f0, max(u.f1, u.f2)); k++) {
        $|    let q = start + k * dilation;
        $|    let inside = (vec3<i32>(k) < window_size()) & (q >= vec3<i32>(0)) & (q < in_size());
        $|    count += select(vec3<i32>(0), vec3<i32>(1), inside);
        $|  }
        $|  return count.x * count.y * count.z;
        $|}
        $|fn element(i: i32) {
        $|  let p = split(i, u.ci, u.m0 * u.m1 * u.m2);
        $|  let at = position(p.y, in_size());
        $|  var sum = 0.0;
        $|\{for_window(body)}
        $|  r[i] = sum;
        $|}
      )
    }),
  )
}

///|
fn WebGpuBackend::dilation2d(
  self : WebGpuBackend,
  x : Value,
  filter : Value,
  info : ConvInfo,
) -> Value? raise TfError {
  guard all_floats([x, filter]) && size_of(info.out_shape) > 0 else {
    return None
  }
  let inputs = [("x", x), ("weights", filter)]
  Some(
    self.window_job("dilation2d", inputs, info, F32, info.out_shape, () => {
      let body =
        #|    let q = covered(at, w);
        #|    if (q.x >= 0) {
        #|      let k = (w0 * u.f1 + w1) * u.f2 + w2;
        #|      best = max(best, x[in_index(p.x, q, p.z)] + weights[k * u.ci + p.z]);
        #|    }
      (
        $|fn element(i: i32) {
        $|  let p = split(i, u.co, u.n0 * u.n1 * u.n2);
        $|  let at = position(p.y, out_size());
        $|  var best = -9007199254740991.0;
        $|\{for_window(body)}
        $|  r[i] = best;
        $|}
      )
    }),
  )
}

///|
fn lrn_params(
  x : Value,
  radius : Int32,
  bias : Double,
  alpha : Double,
  beta : Double,
) -> Array[(String, Param)] {
  [
    ("channels", Int(last_dim(x.shape))),
    ("radius", Int(radius)),
    ("bias", Num(bias)),
    ("alpha", Num(alpha)),
    ("beta", Num(beta)),
  ]
}

///|
/// The base of the normalization: `bias + alpha * (sum of squares nearby)`.
const LRN_NORM : String =
  #|fn norm(i: i32) -> f32 {
  #|  let c = i % u.channels;
  #|  var sum = 0.0;
  #|  for (var k = max(0, c - u.radius); k <= min(u.channels - 1, c + u.radius); k++) {
  #|    let z = x[i - c + k];
  #|    sum += z * z;
  #|  }
  #|  return u.bias + u.alpha * sum;
  #|}
  #|

///|
fn WebGpuBackend::lrn(
  self : WebGpuBackend,
  x : Value,
  radius : Int32,
  bias : Double,
  alpha : Double,
  beta : Double,
) -> Value? raise TfError {
  guard x.dtype == F32 else { return None }
  let j = job("lrn", [("x", x)], lrn_params(x, radius, bias, alpha, beta))
  Some(
    self.each(j, F32, x.shape, () => {
      LRN_NORM + "fn element(i: i32) { r[i] = x[i] * pow(norm(i), -u.beta); }"
    }),
  )
}

///|
fn WebGpuBackend::lrn_grad(
  self : WebGpuBackend,
  xs : Array[Value],
  radius : Int32,
  bias : Double,
  alpha : Double,
  beta : Double,
) -> Value? raise TfError {
  guard all_floats(xs) else { return None }
  let x = xs[0]
  let j = job(
    "lrn_grad",
    [("x", x), ("y", xs[1]), ("dy", xs[2])],
    lrn_params(x, radius, bias, alpha, beta),
  )
  Some(
    self.each(j, F32, x.shape, () => {
      let code =
        #|fn element(i: i32) {
        #|  let c = i % u.channels;
        #|  var sum = dy[i] * pow(norm(i), -u.beta);
        #|  for (var k = max(0, c - u.radius); k <= min(u.channels - 1, c + u.radius); k++) {
        #|    let j = i - c + k;
        #|    sum -= 2.0 * u.alpha * u.beta * x[i] * y[j] / norm(j) * dy[j];
        #|  }
        #|  r[i] = sum;
        #|}
      LRN_NORM + code
    }),
  )
}
