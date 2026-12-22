///|
fn complex(re : Value, im : Value) -> Value raise TfError {
  match (host(re), host(im)) {
    (F32(a), F32(b)) => Value::host(re.shape, Complex64(a, b))
    _ => raise InvalidArgument("complex() expects two float32 tensors")
  }
}

///|
fn complex_part(x : Value, imag~ : Bool) -> Value raise TfError {
  match host(x) {
    Complex64(a, b) => Value::host(x.shape, F32(if imag { b } else { a }))
    // A real tensor is its own real part.
    b =>
      Value::host(
        x.shape,
        if imag {
          Buffer::zeros(F32, b.length())
        } else {
          cast(b, F32)
        },
      )
  }
}

///|
fn complex_abs(x : Value) -> Value raise TfError {
  match host(x) {
    Complex64(a, b) => {
      let r = out(F32, a.length())
      for i in 0..<a.length() {
        r[i] = @math.hypot(a[i].to_double(), b[i].to_double())
      }
      Value::host(x.shape, Buffer::seal(F32, r))
    }
    _ => raise InvalidArgument("ComplexAbs expects a complex64 tensor")
  }
}

///|
fn fft(x : Value, inverse : Bool) -> Value raise TfError {
  guard host(x) is Complex64(a, b) else {
    raise InvalidArgument("The Fourier transform expects a complex64 tensor")
  }
  let n = last_dim(x.shape)
  let re = alloc_f32(a.length())
  let im = alloc_f32(a.length())
  let scale = if inverse { 1.0 / n.to_double() } else { 1.0 }
  for o = 0; o < a.length(); o = o + n {
    let r = Array::makei(n, i => a[o + i].to_double())
    let i = Array::makei(n, i => b[o + i].to_double())
    let (r, i) = if (n & (n - 1)) == 0 {
      fft_radix2(r, i, inverse)
      (r, i)
    } else {
      dft(r, i, inverse)
    }
    for k in 0..<n {
      re[o + k] = Float::from_double(r[k] * scale)
      im[o + k] = Float::from_double(i[k] * scale)
    }
  }
  Value::host(x.shape, Complex64(re, im))
}

///|
/// In-place Cooley-Tukey transform; the length must be a power of two.
fn fft_radix2(re : Array[Double], im : Array[Double], inverse : Bool) -> Unit {
  let n = re.length()
  // Bit-reversal permutation.
  let mut j = 0
  for i in 1..<n {
    let mut bit = n >> 1
    while (j & bit) != 0 {
      j = j ^ bit
      bit = bit >> 1
    }
    j = j | bit
    if i < j {
      re.swap(i, j)
      im.swap(i, j)
    }
  }
  let sign = if inverse { 2.0 } else { -2.0 }
  for len = 2; len <= n; len = len * 2 {
    let half = len / 2
    let angle = sign * @math.PI / len.to_double()
    for k in 0..<half {
      let c = @math.cos(angle * k.to_double())
      let s = @math.sin(angle * k.to_double())
      for i = k; i < n; i = i + len {
        let q = i + half
        let tr = re[q] * c - im[q] * s
        let ti = re[q] * s + im[q] * c
        re[q] = re[i] - tr
        im[q] = im[i] - ti
        re[i] += tr
        im[i] += ti
      }
    }
  }
}

///|
fn dft(
  re : Array[Double],
  im : Array[Double],
  inverse : Bool,
) -> (Array[Double], Array[Double]) {
  let n = re.length()
  let sign = if inverse { 2.0 } else { -2.0 }
  let r = Array::make(n, 0.0)
  let i = Array::make(n, 0.0)
  for k in 0..<n {
    for t in 0..<n {
      let e = (k.to_int64() * t.to_int64() % n.to_int64()).to_double()
      let angle = sign * @math.PI * e / n.to_double()
      let c = @math.cos(angle)
      let s = @math.sin(angle)
      r[k] += re[t] * c - im[t] * s
      i[k] += re[t] * s + im[t] * c
    }
  }
  (r, i)
}
