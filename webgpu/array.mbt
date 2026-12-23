///|
fn WebGpuBackend::transpose(
  self : WebGpuBackend,
  x : Value,
  perm : Array[Int32],
) -> Value raise TfError {
  let (from, view) = self.view_of(x)
  let shape = perm.map(p => x.shape[p])
  self.look(x.dtype, shape, from, {
    ..view,
    shape,
    strides: perm.map(p => view.strides[p]),
    bounds: perm.map(p => view.bounds[p]),
  })
}

///|
fn WebGpuBackend::broadcast(
  self : WebGpuBackend,
  x : Value,
  shape : Array[Int32],
) -> Value raise TfError {
  let (from, view) = self.view_of(x)
  let new = shape.length() - x.shape.length()
  let strides = []
  let bounds = []
  for d, n in shape {
    if d < new {
      strides.push(0)
      bounds.push((0, n))
    } else if x.shape[d - new] == n {
      strides.push(view.strides[d - new])
      bounds.push(view.bounds[d - new])
    } else {
      // All get the element at 0, which may be outside.
      strides.push(0)
      bounds.push((0, if view.is_inside(d - new) { n } else { 0 }))
    }
  }
  self.look(x.dtype, shape, from, { ..view, shape, strides, bounds, })
}

///|
fn WebGpuBackend::slice(
  self : WebGpuBackend,
  x : Value,
  begin : Array[Int32],
  size : Array[Int32],
) -> Value raise TfError {
  let (from, view) = self.view_of(x)
  let mut offset = view.offset
  for d, b in begin {
    offset += b * view.strides[d]
  }
  let bounds = view.bounds.mapi((d, b) => (b.0 - begin[d], b.1 - begin[d]))
  self.look(x.dtype, size, from, { ..view, shape: size, offset, bounds, })
}

///|
fn WebGpuBackend::reverse(
  self : WebGpuBackend,
  x : Value,
  axes : Array[Int32],
) -> Value raise TfError {
  let (from, view) = self.view_of(x)
  let strides = view.strides.copy()
  let bounds = view.bounds.copy()
  let mut offset = view.offset
  for a in axes {
    let n = x.shape[a]
    offset += (n - 1) * strides[a]
    strides[a] = -strides[a]
    bounds[a] = (n - bounds[a].1, n - bounds[a].0)
  }
  self.look(x.dtype, x.shape, from, { ..view, strides, offset, bounds, })
}

///|
fn WebGpuBackend::tile(
  self : WebGpuBackend,
  x : Value,
  reps : Array[Int32],
) -> Value raise TfError {
  // Repeating a dimension is broadcasting a new one in front of it.
  let (from, view) = self.view_of(x)
  let shape = []
  let strides = []
  let bounds = []
  for d, n in x.shape {
    shape.append([reps[d], n])
    strides.append([0, view.strides[d]])
    bounds.append([(0, reps[d]), view.bounds[d]])
  }
  let result = x.shape.mapi((d, n) => n * reps[d])
  self.look(x.dtype, result, from, { ..view, shape, strides, bounds, })
}

///|
fn WebGpuBackend::pad(
  self : WebGpuBackend,
  x : Value,
  paddings : Array[(Int32, Int32)],
  value : Double,
) -> Value raise TfError {
  let (from, view) = self.view_of(x)
  // There is only one value for what is outside.
  let view = if (0).until(x.shape.length()).all(d => view.is_inside(d)) ||
    view.outside == value {
    view
  } else {
    self.on_gpu(x) |> ignore
    return self.pad(x, paddings, value)
  }
  let shape = x.shape.mapi((d, n) => n + paddings[d].0 + paddings[d].1)
  let mut offset = view.offset
  for d, p in paddings {
    offset -= p.0 * view.strides[d]
  }
  self.look(x.dtype, shape, from, {
    shape,
    strides: view.strides,
    offset,
    bounds: view.bounds.mapi((d, b) => {
      // What was hidden before must not appear now.
      let (lo, hi) = (Int32::max(b.0, 0), Int32::min(b.1, x.shape[d]))
      (lo + paddings[d].0, hi + paddings[d].0)
    }),
    outside: value,
  })
}

///|
/// Copies the inputs one after another, so that any number of them fits.
fn WebGpuBackend::concat(
  self : WebGpuBackend,
  xs : Array[Value],
  axis : Int32,
) -> Value raise TfError {
  let shape = xs[0].shape.copy()
  shape[axis] = xs.fold(init=0, (n, x) => n + x.shape[axis])
  let inner = size_of(shape[axis + 1:].to_owned())
  let row = shape[axis] * inner
  let mut start = 0
  let mut result : Value? = None
  for x in xs {
    let run = x.shape[axis] * inner
    let j = job("concat", [("x", x)], [
      ("run", Int(run)),
      ("output_row", Int(row)),
      ("start", Int(start)),
    ])
    result = Some(
      self.each(
        j,
        x.dtype,
        shape,
        () => {
          "fn element(i: i32) { r[i / u.run * u.output_row + u.start + i % u.run] = x[i]; }"
        },
        count=size_of(x.shape),
        into?=result,
      ),
    )
    start += run
  }
  result.unwrap()
}

///|
/// Whether indices are known to be out of range. Shaders can not report errors, so this
/// is left to the CPU kernel. Indices computed by the GPU are not checked: reading them
/// would take longer than using them.
fn WebGpuBackend::out_of_range(
  self : WebGpuBackend,
  indices : Value,
  sizes : Array[Int32],
) -> Bool raise TfError {
  if self.entry(indices.data).host is Some(host) {
    let ids = host.ints()
    for i in 0..<ids.length() {
      if ids[i] < 0 || ids[i] >= sizes[i % sizes.length()] {
        return true
      }
    }
  }
  false
}

///|
fn WebGpuBackend::gather(
  self : WebGpuBackend,
  x : Value,
  indices : Value,
  axis : Int32,
  batch_dims : Int32,
) -> Value? raise TfError {
  if self.out_of_range(indices, [x.shape[axis]]) {
    return None
  }
  let batch = size_of(x.shape[:batch_dims].to_owned())
  let shape = x.shape[:axis].to_owned() +
    indices.shape[batch_dims:].to_owned() +
    x.shape[axis + 1:].to_owned()
  let j = job("gather", [("x", x), ("ids", indices)], [
    ("outer", Int(size_of(x.shape[batch_dims:axis].to_owned()))),
    ("inner", Int(size_of(x.shape[axis + 1:].to_owned()))),
    ("n", Int(x.shape[axis])),
    ("count", Int(size_of(indices.shape) / batch)),
  ])
  Some(
    self.each(j, x.dtype, shape, () => {
      (
        #|fn element(i: i32) {
        #|  let k = i % u.inner;
        #|  let c = (i / u.inner) % u.count;
        #|  let o = i / u.inner / u.count;
        #|  let id = i32(ids[o / u.outer * u.count + c]);
        #|  r[i] = x[(o * u.n + id) * u.inner + k];
        #|}
      )
    }),
  )
}

///|
/// How the rows of an index tensor address slices of `shape`: their length, the size
/// of a slice, and the strides of the indexed dimensions.
fn index_layout(
  indices : Value,
  shape : Array[Int32],
) -> (Int32, Int32, Array[Int32])? {
  guard indices.dtype == I32 else { return None }
  let depth = if indices.shape.length() <= 1 {
    if indices.shape.is_empty() || shape.length() > 1 {
      last_dim(indices.shape)
    } else {
      1
    }
  } else {
    last_dim(indices.shape)
  }
  // Bad arguments are reported by the CPU kernel.
  guard depth > 0 && depth <= shape.length() else { return None }
  let strides = @kernel.strides_of(shape)[:depth].to_owned()
  Some((depth, size_of(shape[depth:].to_owned()), strides))
}

///|
/// Code for `fn slice_start(row: i32) -> i32`, given `ids` and `u.t0`, `u.t1`, ...
fn slice_start(depth : Int32) -> String {
  let terms = Array::makei(depth, d => "ids[row * \{depth} + \{d}] * u.t\{d}").join(
    " + ",
  )
  "fn slice_start(row: i32) -> i32 { return \{terms}; }\n"
}

///|
fn WebGpuBackend::gather_nd(
  self : WebGpuBackend,
  x : Value,
  indices : Value,
) -> Value? raise TfError {
  let rows = if indices.shape.length() == 1 {
    { ..indices, shape: [1, indices.shape[0]], }
  } else {
    indices
  }
  guard index_layout(rows, x.shape) is Some((depth, slice, strides)) &&
    !self.out_of_range(indices, x.shape[:depth].to_owned()) else {
    return None
  }
  let rank = indices.shape.length()
  let shape = indices.shape[:rank - 1].to_owned() + x.shape[depth:].to_owned()
  let j = job(
    "gather_nd\{depth}",
    [("x", x), ("ids", indices)],
    [("slice", Int(slice)), ..numbered("t", strides)],
  )
  Some(
    self.each(j, x.dtype, shape, () => {
      (
        $|\{slice_start(depth)}fn element(i: i32) {
        $|  r[i] = x[slice_start(i / u.slice) + i % u.slice];
        $|}
      )
    }),
  )
}

///|
/// `fn add_to(at: i32, v)`, which many invocations may call for the same element.
fn atomic_add(dtype : DType) -> String {
  if dtype == F32 {
    (
      #|fn add_to(at: i32, v: f32) {
      #|  var old = atomicLoad(&r[at]);
      #|  loop {
      #|    let next = bitcast<u32>(bitcast<f32>(old) + v);
      #|    let attempt = atomicCompareExchangeWeak(&r[at], old, next);
      #|    if (attempt.exchanged) { break; }
      #|    old = attempt.old_value;
      #|  }
      #|}
      #|
    )
  } else {
    "fn add_to(at: i32, v: i32) { atomicAdd(&r[at], bitcast<u32>(v)); }\n"
  }
}

///|
/// A tensor to add to.
fn WebGpuBackend::zeros(
  self : WebGpuBackend,
  dtype : DType,
  shape : Array[Int32],
) -> Value raise TfError {
  self.each(job("zeros", [], [], vec4=true), dtype, shape, () => {
    "fn element(i: i32) { r[i] = vec4<\{wgsl_type(dtype)}>(0); }"
  })
}

///|
/// The elements of `x`, repeated to get the given shape, in memory of their own.
fn WebGpuBackend::duplicate(
  self : WebGpuBackend,
  x : Value,
  shape : Array[Int32],
) -> Value raise TfError {
  let entry = self.entry(x.data)
  self.realize(entry) |> ignore
  let view = {
    ..View::whole(shape),
    strides: @kernel.broadcast_strides(x.shape, shape),
  }
  self.plan(x.dtype, shape, Look, [{ entry, view: Some(view), }])
}

///|
/// Writes (or adds) `updates` into a copy of `into`, or into zeros.
fn WebGpuBackend::scatter(
  self : WebGpuBackend,
  into : Value?,
  shape : Array[Int32],
  indices : Value,
  updates : Value,
  accumulate~ : Bool,
) -> Value? raise TfError {
  guard index_layout(indices, shape) is Some((depth, slice, strides)) &&
    !self.out_of_range(indices, shape[:depth].to_owned()) else {
    return None
  }
  guard size_of(shape) > 0 && updates.dtype is (F32 | I32) else { return None }
  let result = match into {
    Some(v) => self.duplicate(v, shape)
    None => self.zeros(updates.dtype, shape)
  }
  let rows = size_of(indices.shape) / depth
  let mode = if accumulate { "add" } else { "set" }
  let j = job(
    "scatter\{depth}.\{mode}",
    [("ids", indices), ("x", updates)],
    [
      ("slice", Int(slice)),
      ("step", Int(if size_of(updates.shape) == 1 { 0 } else { 1 })),
      ..numbered("t", strides),
    ],
    atomics=true,
  )
  let dtype = result.dtype
  Some(
    self.each(
      j,
      dtype,
      shape,
      () => {
        let update = if accumulate {
          "add_to(at, x[i * u.step]);"
        } else {
          "atomicStore(&r[at], bitcast<u32>(x[i * u.step]));"
        }
        (
          $|\{atomic_add(dtype)}\{slice_start(depth)}fn element(i: i32) {
          $|  let at = slice_start(i / u.slice) + i % u.slice;
          $|  \{update}
          $|}
        )
      },
      count=rows * slice,
      into=result,
    ),
  )
}

///|
fn WebGpuBackend::one_hot(
  self : WebGpuBackend,
  indices : Value,
  depth : Int32,
  on : Double,
  off : Double,
  dtype : DType,
) -> Value? raise TfError {
  guard depth > 0 && dtype is (F32 | I32 | Bool) else { return None }
  let number = (v : Double) => {
    if dtype == F32 {
      Param::Num(v)
    } else {
      Int(v.to_int())
    }
  }
  let j = job("one_hot", [("ids", indices)], [
    ("depth", Int(depth)),
    ("on", number(on)),
    ("off", number(off)),
  ])
  Some(
    self.each(j, dtype, indices.shape + [depth], () => {
      (
        #|fn element(i: i32) {
        #|  if (i32(ids[i / u.depth]) == i % u.depth) { r[i] = u.on; } else { r[i] = u.off; }
        #|}
      )
    }),
  )
}

///|
fn WebGpuBackend::unsorted_segment_sum(
  self : WebGpuBackend,
  x : Value,
  segment_ids : Value,
  num_segments : Int32,
) -> Value? raise TfError {
  let shape = [num_segments] + x.shape[segment_ids.shape.length():].to_owned()
  guard size_of(shape) > 0 else { return None }
  let dtype = if x.dtype == Bool { DType::I32 } else { x.dtype }
  let j = job(
    "segment_sum",
    [("x", x), ("ids", segment_ids)],
    [
      ("slice", Int(size_of(x.shape) / size_of(segment_ids.shape))),
      ("segments", Int(num_segments)),
    ],
    atomics=true,
  )
  Some(
    self.each(
      j,
      dtype,
      shape,
      () => {
        (
          $|\{atomic_add(dtype)}fn element(i: i32) {
          $|  let id = i32(ids[i / u.slice]);
          $|  if (id >= 0 && id < u.segments) { add_to(id * u.slice + i % u.slice, x[i]); }
          $|}
        )
      },
      count=size_of(x.shape),
      into=self.zeros(dtype, shape),
    ),
  )
}

///|
fn WebGpuBackend::search_sorted(
  self : WebGpuBackend,
  sorted : Value,
  values : Value,
  right : Bool,
) -> Value raise TfError {
  let compare = if right { "<=" } else { "<" }
  let j = job("search_sorted\{compare}", [("x", sorted), ("v", values)], [
    ("n", Int(last_dim(sorted.shape))),
    ("m", Int(last_dim(values.shape))),
  ])
  self.each(j, I32, values.shape, () => {
    (
      $|fn element(i: i32) {
      $|  let base = i / u.m * u.n;
      $|  var lo = 0;
      $|  var hi = u.n;
      $|  while (lo < hi) {
      $|    let mid = (lo + hi) / 2;
      $|    if (x[base + mid] \{compare} v[i]) { lo = mid + 1; } else { hi = mid; }
      $|  }
      $|  r[i] = lo;
      $|}
    )
  })
}

///|
/// The number of elements up to which `top_k` compares all pairs.
const MAX_RANKED : Int32 = 8192

///|
/// Every element counts how many come before it in descending order, which is its place
/// in the result.
fn WebGpuBackend::top_k(
  self : WebGpuBackend,
  x : Value,
  k : Int32,
) -> Array[Value]? raise TfError {
  let m = last_dim(x.shape)
  guard k > 0 && k <= m && m <= MAX_RANKED && x.dtype is (F32 | I32) else {
    return None
  }
  let shape = x.shape.copy()
  shape[shape.length() - 1] = k
  let params : Array[(String, Param)] = [("m", Int(m)), ("k", Int(k))]
  let indices = self.each(
    job("top_k", [("x", x)], params),
    I32,
    shape,
    () => {
      (
        #|fn element(i: i32) {
        #|  let base = i / u.m * u.m;
        #|  let v = x[i];
        #|  var place = 0;
        #|  for (var j = base; j < base + u.m; j++) {
        #|    // Equal elements keep their order.
        #|    if (x[j] > v || (x[j] == v && j < i)) { place++; }
        #|  }
        #|  if (place < u.k) { r[i / u.m * u.k + place] = i - base; }
        #|}
      )
    },
    count=size_of(x.shape),
  )
  let values = self.each(
    job("top_k.values", [("x", x), ("ids", indices)], params),
    x.dtype,
    shape,
    () => "fn element(i: i32) { r[i] = x[i / u.k * u.m + ids[i]]; }",
  )
  Some([values, indices])
}
