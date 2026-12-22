///|
/// Johannes Baagøe's Alea generator. tfjs draws all of its random numbers from it
/// (through the `seedrandom` package), so equal seeds give equal tensors.
struct Alea {
  mut s0 : Double
  mut s1 : Double
  mut s2 : Double
  mut c : Double
}

///|
/// JS `x >>> 0` for non-negative doubles.
fn to_uint32(x : Double) -> Double {
  let f = x.floor()
  f - (f / 4294967296.0).floor() * 4294967296.0
}

///|
priv struct Mash {
  mut n : Double
}

///|
fn Mash::mix(self : Mash, data : String) -> Double {
  let mut n = self.n
  for i in 0..<data.length() {
    n += data[i].to_int().to_double()
    let mut h = 0.02519603282416938 * n
    n = to_uint32(h)
    h -= n
    h *= n
    n = to_uint32(h)
    h -= n
    n += h * 4294967296.0
  }
  self.n = n
  to_uint32(n) * 2.3283064365386963e-10
}

///|
pub fn Alea::new(seed : String) -> Alea {
  let mash : Mash = { n: 4022871197.0, }
  let s0 = mash.mix(" ")
  let s1 = mash.mix(" ")
  let s2 = mash.mix(" ")
  let sub = (s : Double) => {
    let r = s - mash.mix(seed)
    if r < 0 {
      r + 1
    } else {
      r
    }
  }
  let s0 = sub(s0)
  let s1 = sub(s1)
  let s2 = sub(s2)
  { s0, s1, s2, c: 1, }
}

///|
/// The next number, uniformly distributed in `[0, 1)`.
pub fn Alea::next(self : Alea) -> Double {
  let t = 2091639.0 * self.s0 + self.c * 2.3283064365386963e-10
  self.s0 = self.s1
  self.s1 = self.s2
  self.c = t.floor()
  self.s2 = t - self.c
  self.s2
}

///|
fn multinomial(
  probabilities : Value,
  num_samples : Int32,
  seed : String,
) -> Value raise TfError {
  let p = host(probabilities).view()
  let batch = probabilities.shape[0]
  let events = probabilities.shape[1]
  let r = alloc_i32(batch * num_samples)
  for b in 0..<batch {
    let random = Alea::new(seed)
    for i in 0..<num_samples {
      let u = random.next()
      let mut pick = events - 1
      let mut cdf : Float = 0
      for e in 0..<(events - 1) {
        cdf = Float::from_double(cdf.to_double() + p[b * events + e])
        if u < cdf.to_double() {
          pick = e
          break
        }
      }
      r[b * num_samples + i] = pick
    }
  }
  Value::host([batch, num_samples], I32(r))
}
