// String tensors. They always are on the host.

///|
fn Buffer::texts(self : Buffer) -> FixedArray[String] raise TfError {
  match self {
    Str(a) => a
    _ =>
      raise InvalidArgument("expected strings, but got \{self.dtype().name()}")
  }
}

///|
fn i32_vector(values : Array[Int32]) -> Value {
  let r = alloc_i32(values.length())
  for i, x in values {
    r[i] = x
  }
  Value::host([values.length()], I32(r))
}

///|
fn text_vector(values : Array[String]) -> Value {
  Value::host([values.length()], Str(FixedArray::from_array(values)))
}

///|
fn string_n_grams(
  data : Value,
  splits : Value,
  separator : String,
  widths : Array[Int32],
  left_pad : String,
  right_pad : String,
  pad_width : Int32,
  preserve_short : Bool,
) -> Array[Value] raise TfError {
  let data = host(data).texts()
  let splits = host(splits).ints()
  let n = data.length()
  if splits.length() > 0 {
    guard splits[0] == 0 else {
      raise InvalidArgument("First split value must be 0, got \{splits[0]}")
    }
    for i in 1..<splits.length() {
      guard splits[i] >= splits[i - 1] && splits[i] <= n else {
        raise InvalidArgument(
          "Invalid split value \{splits[i]}, must be in [\{splits[i - 1]}, \{n}]",
        )
      }
    }
    guard splits[splits.length() - 1] == n else {
      raise InvalidArgument(
        "Last split value must be data size. Expected \{n}, got \{splits[splits.length() - 1]}",
      )
    }
  }
  let padding = (width : Int32) => {
    if pad_width < 0 {
      width - 1
    } else {
      Int32::min(pad_width, width - 1)
    }
  }
  let grams = []
  // All windows of `width` tokens over a sequence with its padding.
  let add = (start : Int32, end : Int32, width : Int32) => {
    let pad = padding(width)
    for first = start - pad; first + width <= end + pad; first = first + 1 {
      let tokens = Array::makei(width, k => {
        let i = first + k
        if i < start {
          left_pad
        } else if i >= end {
          right_pad
        } else {
          data[i]
        }
      })
      grams.push(tokens.join(separator))
    }
  }
  let out_splits = Array::make(splits.length(), 0)
  for i in 1..<splits.length() {
    let (start, end) = (splits[i - 1], splits[i])
    let before = grams.length()
    if n > 0 {
      for width in widths {
        add(start, end, width)
      }
      if preserve_short && grams.length() == before && end > start {
        add(start, end, end - start + 2 * Int32::max(pad_width, 0))
      }
    }
    out_splits[i] = grams.length()
  }
  [text_vector(grams), i32_vector(out_splits)]
}

///|
fn split_text(
  text : String,
  delimiters : String,
  skip_empty : Bool,
  tokens : Array[String],
) -> Unit {
  if text == "" {
    return
  }
  if delimiters == "" {
    for c in text {
      tokens.push(c.to_string())
    }
    return
  }
  let mut start = 0
  let n = text.length()
  for i in 0..<=n {
    if i == n || delimiters.iter().any(c => c.to_int() == text[i].to_int()) {
      if i > start || !skip_empty {
        tokens.push(text[start:i].to_owned())
      }
      start = i + 1
    }
  }
}

///|
fn string_split(
  input : Value,
  delimiter : Value,
  skip_empty : Bool,
) -> Array[Value] raise TfError {
  let input = host(input).texts()
  let delimiters = host(delimiter).texts()[0]
  let tokens = []
  let indices = []
  let mut columns = 0
  for i, text in input {
    let before = tokens.length()
    split_text(text, delimiters, skip_empty, tokens)
    let count = tokens.length() - before
    for j in 0..<count {
      indices.push(i)
      indices.push(j)
    }
    columns = Int32::max(columns, count)
  }
  [
    { ..i32_vector(indices), shape: [tokens.length(), 2], },
    text_vector(tokens),
    i32_vector([input.length(), columns]),
  ]
}

///|
fn string_to_hash_bucket(input : Value, buckets : Int32) -> Value raise TfError {
  let texts = host(input).texts()
  let r = alloc_i32(texts.length())
  for i, text in texts {
    r[i] = (fingerprint64(@utf8.encode(text)) %
    buckets.to_int64().reinterpret_as_uint64()).to_int()
  }
  Value::host(input.shape, I32(r))
}

///|
/// Inserts the groups of a match for `\0` to `\9`.
fn expand_rewrite(rewrite : String, found : @string.MatchResult) -> String {
  let out = StringBuilder()
  let mut escaped = false
  for c in rewrite {
    if escaped {
      escaped = false
      if c is ('0'..<='9') {
        let group = c.to_int() - '0'.to_int()
        if group == 0 {
          out.write_view(found.content())
        } else if found.group(group) is Some(text) {
          out.write_view(text)
        }
      } else {
        out.write_char(c)
      }
    } else if c == '\\' {
      escaped = true
    } else {
      out.write_char(c)
    }
  }
  out.to_string()
}

///|
fn regex_replace(
  input : Value,
  pattern : String,
  rewrite : String,
  replace_all : Bool,
) -> Value raise TfError {
  let regex = @string.Regex(translate_regex(pattern)) catch {
    e => raise InvalidArgument("Invalid regular expression \{pattern}: \{e}")
  }
  let texts = host(input).texts()
  let limit = if replace_all { None } else { Some(1) }
  let r = FixedArray::makei(texts.length(), i => {
    regex
    .replace_by(texts[i], found => expand_rewrite(rewrite, found)[:], limit?)
    .to_owned()
  })
  Value::host(input.shape, Str(r))
}

// FarmHash's Fingerprint64, which TensorFlow uses to hash strings.

///|
const K0 : UInt64 = 0xc3a5c85c97cb3127

///|
const K1 : UInt64 = 0xb492b66fbe98f273

///|
const K2 : UInt64 = 0x9ae16a3b2f90404f

///|
fn shift_mix(x : UInt64) -> UInt64 {
  x ^ (x >> 47)
}

///|
fn rotate64(x : UInt64, shift : Int32) -> UInt64 {
  (x >> shift) | (x << (64 - shift))
}

///|
fn fetch(s : Bytes, offset : Int32, count : Int32) -> UInt64 {
  let mut r : UInt64 = 0
  for i = count - 1; i >= 0; i = i - 1 {
    r = (r << 8) | s[offset + i].to_uint64()
  }
  r
}

///|
fn fetch64(s : Bytes, offset : Int32) -> UInt64 {
  fetch(s, offset, 8)
}

///|
fn hash_len16(u : UInt64, v : UInt64, mul : UInt64) -> UInt64 {
  let a = shift_mix((u ^ v) * mul)
  shift_mix((v ^ a) * mul) * mul
}

///|
fn weak_hash_len32(
  s : Bytes,
  offset : Int32,
  a : UInt64,
  b : UInt64,
) -> (UInt64, UInt64) {
  let z = fetch64(s, offset + 24)
  let start = a + fetch64(s, offset)
  let b = rotate64(b + start + z, 21)
  let a = start + fetch64(s, offset + 8) + fetch64(s, offset + 16)
  (a + z, b + rotate64(a, 44) + start)
}

///|
fn hash_short(s : Bytes) -> UInt64 {
  let n = s.length()
  let size = n.to_int64().reinterpret_as_uint64()
  let mul = K2 + size * 2
  if n >= 8 {
    let a = fetch64(s, 0) + K2
    let b = fetch64(s, n - 8)
    let c = rotate64(b, 37) * mul + a
    let d = (rotate64(a, 25) + b) * mul
    hash_len16(c, d, mul)
  } else if n >= 4 {
    hash_len16(size + (fetch(s, 0, 4) << 3), fetch(s, n - 4, 4), mul)
  } else if n > 0 {
    let y = s[0].to_uint64() + (s[n >> 1].to_uint64() << 8)
    let z = size + (s[n - 1].to_uint64() << 2)
    shift_mix((y * K2) ^ (z * K0)) * K2
  } else {
    K2
  }
}

///|
fn hash_medium(s : Bytes) -> UInt64 {
  let n = s.length()
  let mul = K2 + n.to_int64().reinterpret_as_uint64() * 2
  if n <= 32 {
    let a = fetch64(s, 0) * K1
    let b = fetch64(s, 8)
    let c = fetch64(s, n - 8) * mul
    let d = fetch64(s, n - 16) * K2
    return hash_len16(
      rotate64(a + b, 43) + rotate64(c, 30) + d,
      a + rotate64(b + K2, 18) + c,
      mul,
    )
  }
  let a = fetch64(s, 0) * K2
  let b = fetch64(s, 8)
  let c = fetch64(s, n - 8) * mul
  let d = fetch64(s, n - 16) * K2
  let y = rotate64(a + b, 43) + rotate64(c, 30) + d
  let z = hash_len16(y, a + rotate64(b + K2, 18) + c, mul)
  let e = fetch64(s, 16) * mul
  let f = fetch64(s, 24)
  let g = (y + fetch64(s, n - 32)) * mul
  let h = (z + fetch64(s, n - 24)) * mul
  hash_len16(
    rotate64(e + f, 43) + rotate64(g, 30) + h,
    e + rotate64(f + a, 18) + g,
    mul,
  )
}

///|
fn fingerprint64(s : Bytes) -> UInt64 {
  let n = s.length()
  if n <= 16 {
    return hash_short(s)
  } else if n <= 64 {
    return hash_medium(s)
  }
  let mut x : UInt64 = 81
  let mut y = x * K1 + 113
  let mut z = shift_mix(y * K2 + 113) * K2
  let mut v = (0UL, 0UL)
  let mut w = (0UL, 0UL)
  x = x * K2 + fetch64(s, 0)
  let end = ((n - 1) >> 6) * 64
  for offset = 0; offset < end; offset = offset + 64 {
    x = rotate64(x + y + v.0 + fetch64(s, offset + 8), 37) * K1
    y = rotate64(y + v.1 + fetch64(s, offset + 48), 42) * K1
    x = x ^ w.1
    y = y + v.0 + fetch64(s, offset + 40)
    z = rotate64(z + w.0, 33) * K1
    v = weak_hash_len32(s, offset, v.1 * K1, x + w.0)
    w = weak_hash_len32(s, offset + 32, z + w.1, y + fetch64(s, offset + 16))
    let t = z
    z = x
    x = t
  }
  let mul = K1 + ((z & 0xff) << 1)
  let rest = (n - 1) & 63
  let offset = end + rest - 63
  let w0 = w.0 + rest.to_int64().reinterpret_as_uint64()
  let v0 = v.0 + w0
  let w0 = w0 + v0
  x = rotate64(x + y + v0 + fetch64(s, offset + 8), 37) * mul
  y = rotate64(y + v.1 + fetch64(s, offset + 48), 42) * mul
  x = x ^ (w.1 * 9)
  y = y + v0 * 9 + fetch64(s, offset + 40)
  z = rotate64(z + w0, 33) * mul
  let (v0, v1) = weak_hash_len32(s, offset, v.1 * mul, x + w0)
  let (w0, w1) = weak_hash_len32(
    s,
    offset + 32,
    z + w.1,
    y + fetch64(s, offset + 16),
  )
  hash_len16(
    hash_len16(v0, w0, mul) + shift_mix(y) * K0 + x,
    hash_len16(v1, w1, mul) + z,
    mul,
  )
}
