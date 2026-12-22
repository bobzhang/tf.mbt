///|
/// Number of elements one invocation adds up. Longer reductions take several passes,
/// which is faster and loses fewer digits.
const REDUCE_STEP : Int32 = 256

///|
/// Reduces the middle dimension of `[outer, m, inner]`.
fn WebGpuBackend::reduce_block(
  self : WebGpuBackend,
  op : ReduceOp,
  x : Value,
  outer : Int32,
  m : Int32,
  inner : Int32,
  out : DType,
) -> Value raise TfError {
  let name = op_name(Repr(op).to_string())
  let t = wgsl_type(out)
  let mut x = x
  let mut m = m
  let mut first = true
  while first || m > 1 {
    let chunks = (m + REDUCE_STEP - 1) / REDUCE_STEP
    // Conversions are only needed once.
    let from = x.dtype
    // The first pass can compute its input on the way.
    let fused = if first { self.inline(x) } else { None }
    let params : Array[(String, Param)] = [
      ("m", Int(m)),
      ("chunks", Int(chunks)),
      ("inner", Int(inner)),
    ]
    let j = {
      ..job(
        "reduce.\{name}.\{from.name()}.\{out.name()}",
        if fused is None {
          [("x", x)]
        } else {
          []
        },
        params,
      ),
      fused,
    }
    let y = self.each(j, out, [outer, chunks, inner], () => {
      let read = match fused {
        Some(f) => "compute(at); let v = v\{f.terms.length() - 1};"
        None => "let v = x[at];"
      }
      let truth = if from == F32 { "\{t}(v != 0.0)" } else { "\{t}(v != 0)" }
      let (value, combine) = match op {
        Sum | Mean => ("\{t}(v)", "acc += w;")
        Prod => ("\{t}(v)", "acc *= w;")
        Max if out == F32 => ("v", "if (w > acc || is_nan(w)) { acc = w; }")
        Min if out == F32 => ("v", "if (w < acc || is_nan(w)) { acc = w; }")
        Max => ("v", "acc = max(acc, w);")
        Min => ("v", "acc = min(acc, w);")
        All => (truth, "acc = min(acc, w);")
        Any => (truth, "acc = max(acc, w);")
      }
      // A NaN must stay.
      let combine = if op is (Max | Min) && out == F32 {
        "if (!is_nan(acc)) { \{combine} }"
      } else {
        combine
      }
      (
        $|fn value(at: i32) -> \{t} { \{read} return \{value}; }
        $|fn element(i: i32) {
        $|  let j = i % u.inner;
        $|  let chunk = (i / u.inner) % u.chunks;
        $|  let base = (i / u.inner / u.chunks) * u.m;
        $|  let from_ = chunk * 256;
        $|  let to = min(from_ + 256, u.m);
        $|  var acc = value((base + from_) * u.inner + j);
        $|  for (var k = from_ + 1; k < to; k++) {
        $|    let w = value((base + k) * u.inner + j);
        $|    \{combine}
        $|  }
        $|  r[i] = acc;
        $|}
      )
    })
    if !first {
      self.drop(x)
    }
    x = y
    m = chunks
    first = false
  }
  x
}

///|
fn WebGpuBackend::reduce(
  self : WebGpuBackend,
  op : ReduceOp,
  x : Value,
  axes : Array[Int32],
) -> Value? raise TfError {
  let out = match (op, x.dtype) {
    (All | Any, _) => DType::Bool
    (Mean, _) => F32
    (Sum | Prod, Bool) => I32
    (_, t) => t
  }
  let axes = axes.copy()
  axes.sort()
  let shape = x.shape.copy()
  let mut current = x
  // A mean is a sum until the end. Adjacent axes are reduced together.
  let step = if op is Mean { ReduceOp::Sum } else { op }
  let mut i = axes.length()
  let mut first = true
  while i > 0 || first {
    let (from, to) = if i == 0 {
      (shape.length(), shape.length())
    } else {
      let to = axes[i - 1] + 1
      let mut from = to
      while i > 0 && axes[i - 1] == from - 1 {
        from -= 1
        i -= 1
      }
      (from, to)
    }
    let m = size_of(shape[from:to].to_owned())
    let y = self.reduce_block(
      step,
      current,
      size_of(shape[:from].to_owned()),
      m,
      size_of(shape[to:].to_owned()),
      out,
    )
    for d in from..<to {
      shape[d] = 1
    }
    if !first {
      self.drop(current)
    }
    current = y
    first = false
  }
  let result = @kernel.reduced_shape(x.shape, axes, false)
  if op is Mean {
    let count = axes.fold(init=1, (n, d) => n * x.shape[d])
    let scale = self.number(1.0 / count.to_double())
    let y = self.binary(Mul, current, scale).unwrap()
    self.drop(current)
    self.drop(scale)
    current = y
  }
  Some({ ..current, shape: result, })
}

///|
fn WebGpuBackend::arg_reduce(
  self : WebGpuBackend,
  x : Value,
  axis : Int32,
  max~ : Bool,
) -> Value raise TfError {
  let shape = @kernel.reduced_shape(x.shape, [axis], false)
  let compare = if max { ">" } else { "<" }
  let j = job("arg_reduce\{compare}", [("x", x)], [
    ("m", Int(x.shape[axis])),
    ("inner", Int(size_of(x.shape[axis + 1:].to_owned()))),
  ])
  self.each(j, I32, shape, () => {
    // Nothing is larger than NaN, which therefore only wins in the first place.
    let ordered = if x.dtype == F32 {
      "!is_nan(best_value) && !is_nan(v) && "
    } else {
      ""
    }
    (
      $|fn element(i: i32) {
      $|  let base = (i / u.inner) * u.inner * u.m + i % u.inner;
      $|  var best = 0;
      $|  var best_value = x[base];
      $|  for (var k = 1; k < u.m; k++) {
      $|    let v = x[base + k * u.inner];
      $|    if (\{ordered}v \{compare} best_value) { best = k; best_value = v; }
      $|  }
      $|  r[i] = best;
      $|}
    )
  })
}

///|
/// Prefix sums (or products), doubling the number of elements covered in every pass.
fn WebGpuBackend::cumulate(
  self : WebGpuBackend,
  x : Value,
  axis : Int32,
  exclusive : Bool,
  reverse : Bool,
  product~ : Bool,
) -> Value raise TfError {
  let out = if x.dtype == Bool { DType::I32 } else { x.dtype }
  let m = x.shape[axis]
  let inner = size_of(x.shape[axis + 1:].to_owned())
  let (name, identity, combine) = if product {
    ("prod", "1", "*")
  } else {
    ("sum", "0", "+")
  }
  let params = (distance : Int32) => {
    let r : Array[(String, Param)] = [
      ("m", Int(m)),
      ("inner", Int(inner)),
      ("distance", Int(distance)),
    ]
    r
  }
  // `before` is the position `distance` steps earlier in the direction of the walk.
  let direction = if reverse { "reverse" } else { "forward" }
  let locate = () => {
    if reverse {
      "let k = (i / u.inner) % u.m; let valid = k + u.distance < u.m; let before = i + u.distance * u.inner;"
    } else {
      "let k = (i / u.inner) % u.m; let valid = k >= u.distance; let before = i - u.distance * u.inner;"
    }
  }
  let t = wgsl_type(out)
  let shift = if exclusive { 1 } else { 0 }
  let mut current = self.each(
    job("cumulate.start.\{name}.\{direction}", [("x", x)], params(shift)),
    out,
    x.shape,
    () => {
      (
        $|fn element(i: i32) {
        $|  \{locate()}
        $|  if (valid) { r[i] = \{t}(x[before]); } else { r[i] = \{t}(\{identity}); }
        $|}
      )
    },
  )
  for distance = 1; distance < m; distance = distance * 2 {
    let next = self.each(
      job("cumulate.\{name}.\{direction}", [("x", current)], params(distance)),
      out,
      x.shape,
      () => {
        (
          $|fn element(i: i32) {
          $|  \{locate()}
          $|  if (valid) { r[i] = x[i] \{combine} x[before]; } else { r[i] = x[i]; }
          $|}
        )
      },
    )
    self.drop(current)
    current = next
  }
  current
}

///|
/// A scalar.
fn WebGpuBackend::number(self : WebGpuBackend, value : Double) -> Value {
  let buffer = @kernel.Buffer::filled(F32, 1, value)
  { dtype: F32, shape: [], data: self.add_host(buffer), }
}

///|
fn WebGpuBackend::softmax(
  self : WebGpuBackend,
  x : Value,
  log~ : Bool,
) -> Value raise TfError {
  let m = last_dim(x.shape)
  let rows = size_of(x.shape) / m
  let flat = { ..x, shape: [rows, m], }
  let column = (v : Value) => { ..v, shape: [rows, 1], }
  // Subtracting the maximum keeps the exponentials finite.
  let highest = self.reduce_block(Max, x, rows, m, 1, F32)
  let shifted = self.binary(Sub, flat, column(highest)).unwrap()
  let powers = self.unary(Exp, shifted).unwrap()
  let sums = self.reduce_block(Sum, powers, rows, m, 1, F32)
  let temporary = [highest, shifted, powers, sums]
  let result = if log {
    let logs = self.unary(Log, sums).unwrap()
    temporary.push(logs)
    self.binary(Sub, shifted, column(logs)).unwrap()
  } else {
    self.binary(RealDiv, powers, column(sums)).unwrap()
  }
  for v in temporary {
    self.drop(v)
  }
  { ..result, shape: x.shape, }
}
