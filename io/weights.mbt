// The binary format for the weights of models, shared with tfjs.

///|
/// How a weight is stored with fewer bits. For the integers, the value is
/// `stored * scale + min`.
pub(all) enum Quantization {
  Uint8(min~ : Double, scale~ : Double)
  Uint16(min~ : Double, scale~ : Double)
  Float16
}

///|
/// Describes a tensor in the binary data of a model.
pub(all) struct WeightSpec {
  name : String
  shape : Array[Int32]
  dtype : @tf.DType
  quantization : Quantization?
  /// `"optimizer"` for the state of an optimizer.
  group : String?
}

///|
fn invalid(message : String) -> @tf.TfError {
  InvalidArgument(message)
}

///|
pub fn WeightSpec::to_json(self : WeightSpec) -> Json {
  let map : Map[String, Json] = {
    "name": self.name,
    "shape": self.shape,
    "dtype": self.dtype.name(),
  }
  if self.group is Some(group) {
    map["group"] = Json::string(group)
  }
  match self.quantization {
    Some(Uint8(min~, scale~)) =>
      map["quantization"] = { "dtype": "uint8", "min": min, "scale": scale }
    Some(Uint16(min~, scale~)) =>
      map["quantization"] = { "dtype": "uint16", "min": min, "scale": scale }
    Some(Float16) => map["quantization"] = { "dtype": "float16" }
    None => ()
  }
  Json::object(map)
}

///|
pub fn WeightSpec::from_json(json : Json) -> WeightSpec raise @tf.TfError {
  guard json
    is Object(
      { "name": String(name), "shape": Array(dims), "dtype": String(dtype), .. } as map,
    ) else {
    raise invalid("invalid weight spec: \{json.stringify()}")
  }
  let shape = dims.map(d => {
    guard d is Number(n, ..) && n >= 0 else {
      raise invalid("invalid shape of weight \{name}")
    }
    n.to_int()
  })
  let quantization = match map.get("quantization") {
    None | Some(Null) => None
    Some(q) =>
      match q {
        { "dtype": "float16", .. } => {
          guard dtype == "float32" else {
            raise invalid(
              "Weight \{name} is quantized with float16 which only supports weights of type float32 not \{dtype}.",
            )
          }
          Some(Float16)
        }
        {
          "dtype": String(kind),
          "min": Number(min, ..),
          "scale": Number(scale, ..),
          ..
        } => {
          guard dtype is ("float32" | "int32") else {
            raise invalid("quantization of weight \{name} with type \{dtype}")
          }
          match kind {
            "uint8" => Some(Uint8(min~, scale~))
            "uint16" => Some(Uint16(min~, scale~))
            _ =>
              raise Unsupported(
                "Weight \{name} has unknown quantization dtype \{kind}.",
              )
          }
        }
        _ =>
          raise invalid(
            "Weight \{name} has a quantization without metadata min and scale.",
          )
      }
  }
  let group = if map.get("group") is Some(String(g)) { Some(g) } else { None }
  { name, shape, dtype: @tf.DType::from_name(dtype), quantization, group, }
}

///|
/// Accumulates bytes.
priv struct Writer {
  mut bytes : FixedArray[Byte]
  mut length : Int32
}

///|
fn Writer::new() -> Writer {
  { bytes: FixedArray::make(1024, 0), length: 0, }
}

///|
/// Makes room for `n` bytes and returns their position.
fn Writer::grow(self : Writer, n : Int32) -> Int32 {
  let start = self.length
  self.length += n
  if self.length > self.bytes.length() {
    let bytes = FixedArray::make(Int32::max(self.length, 2 * start), b'\x00')
    self.bytes.blit_to(bytes, len=start)
    self.bytes = bytes
  }
  start
}

///|
fn Writer::to_bytes(self : Writer) -> Bytes {
  Bytes::from_array(self.bytes[:self.length])
}

///|
fn Writer::write(self : Writer, buffer : @tf.Buffer) -> Unit {
  let write = (at : Int32, x : UInt32) => {
    self.bytes.unsafe_write_uint32_le(at, x)
  }
  match buffer {
    F32(xs) => {
      let start = self.grow(xs.length() * 4)
      for i, x in xs {
        write(start + 4 * i, x.reinterpret_as_uint())
      }
    }
    I32(xs) => {
      let start = self.grow(xs.length() * 4)
      for i, x in xs {
        write(start + 4 * i, x.reinterpret_as_uint())
      }
    }
    Bool(xs) => {
      let start = self.grow(xs.length())
      xs.blit_to(self.bytes, len=xs.length(), dst_offset=start)
    }
    Complex64(re, im) => {
      let start = self.grow(re.length() * 8)
      for i, x in re {
        write(start + 8 * i, x.reinterpret_as_uint())
        write(start + 8 * i + 4, im[i].reinterpret_as_uint())
      }
    }
    Str(xs) =>
      for s in xs {
        let bytes = @utf8.encode(s)
        let n = bytes.length()
        let start = self.grow(4 + n)
        write(start, n.reinterpret_as_uint())
        self.bytes.blit_from_bytes(start + 4, bytes, 0, n)
      }
  }
}

///|
fn spec_of(name : String, x : @tf.Tensor, group : String?) -> WeightSpec {
  { name, shape: x.shape, dtype: x.dtype, quantization: None, group, }
}

///|
/// Stores named tensors one after the other. `group` is kept with each of them.
pub fn encode_weights(
  weights : Array[(String, @tf.Tensor)],
  group? : String,
) -> (Bytes, Array[WeightSpec]) raise @tf.TfError {
  let writer = Writer::new()
  let specs = []
  for weight in weights {
    let (name, x) = weight
    writer.write(x.buffer())
    specs.push(spec_of(name, x, group))
  }
  (writer.to_bytes(), specs)
}

///|
/// `encode_weights` for backends like WebGPU, where reading tensors takes a while.
pub async fn encode_weights_async(
  weights : Array[(String, @tf.Tensor)],
  group? : String,
) -> (Bytes, Array[WeightSpec]) {
  let writer = Writer::new()
  let specs = []
  for weight in weights {
    let (name, x) = weight
    writer.write(x.read())
    specs.push(spec_of(name, x, group))
  }
  (writer.to_bytes(), specs)
}

///|
fn u32(bytes : BytesView, at : Int32) -> UInt32 {
  bytes[at].to_uint() |
  (bytes[at + 1].to_uint() << 8) |
  (bytes[at + 2].to_uint() << 16) |
  (bytes[at + 3].to_uint() << 24)
}

///|
fn u16(bytes : BytesView, at : Int32) -> Int32 {
  bytes[at].to_int() | (bytes[at + 1].to_int() << 8)
}

///|
fn f32(bytes : BytesView, at : Int32) -> Float {
  Float::reinterpret_from_uint(u32(bytes, at))
}

///|
/// The first `n` numbers.
#cfg(not(target="js"))
fn floats(bytes : BytesView, n : Int32) -> FixedArray[Float] {
  FixedArray::makei(n, i => f32(bytes, 4 * i))
}

///|
#cfg(target="js")
fn floats(bytes : BytesView, n : Int32) -> FixedArray[Float] {
  js_floats(bytes.data(), bytes.start_offset(), n)
}

///|
#cfg(target="js")
extern "js" fn js_floats(
  bytes : Bytes,
  from : Int32,
  n : Int32,
) -> FixedArray[Float] =
  #|(bytes, from, n) => new Float32Array(bytes.slice(from, from + 4 * n).buffer)

///|
#cfg(not(target="js"))
fn ints(bytes : BytesView, n : Int32) -> FixedArray[Int32] {
  FixedArray::makei(n, i => u32(bytes, 4 * i).reinterpret_as_int())
}

///|
#cfg(target="js")
fn ints(bytes : BytesView, n : Int32) -> FixedArray[Int32] {
  js_ints(bytes.data(), bytes.start_offset(), n)
}

///|
#cfg(target="js")
extern "js" fn js_ints(
  bytes : Bytes,
  from : Int32,
  n : Int32,
) -> FixedArray[Int32] =
  #|(bytes, from, n) => new Int32Array(bytes.slice(from, from + 4 * n).buffer)

///|
/// The value of a number with 5 bits for the exponent and 10 for the fraction.
fn half_to_float(bits : Int32) -> Double {
  let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 }
  let exponent = (bits >> 10) & 31
  let fraction = (bits & 1023).to_double() / 1024
  let size = match exponent {
    0 => fraction / 16384
    31 => if fraction == 0 { 1.0 / 0.0 } else { 0.0 / 0.0 }
    _ => {
      let power = (1 << exponent).to_double() / 32768
      (1.0 + fraction) * power
    }
  }
  sign * size
}

///|
/// Rounds halves up, like JavaScript.
fn round(x : Double) -> Int32 {
  (x + 0.5).floor().to_int()
}

///|
fn WeightSpec::size(self : WeightSpec) -> Int32 {
  self.shape.fold(init=1, (a, b) => a * b)
}

///|
/// The number of bytes the weight takes at the start of `data`.
fn WeightSpec::byte_length(
  self : WeightSpec,
  data : BytesView,
) -> Int32 raise @tf.TfError {
  let n = self.size()
  let too_short = @tf.TfError::InvalidArgument(
    "The weight data ends before weight \{self.name}",
  )
  let length = match (self.quantization, self.dtype) {
    (Some(Uint8(..)), _) => n
    (Some(Uint16(..) | Float16), _) => n * 2
    (_, F32 | I32) => n * 4
    (_, Bool) => n
    (_, Complex64) => n * 8
    (_, Str) => {
      let mut length = 0
      for _ in 0..<n {
        guard length + 4 <= data.length() else { raise too_short }
        let size = u32(data, length).reinterpret_as_int()
        guard size >= 0 && size <= data.length() - length - 4 else {
          raise too_short
        }
        length += 4 + size
      }
      length
    }
  }
  guard length <= data.length() else { raise too_short }
  length
}

///|
fn WeightSpec::decode(
  self : WeightSpec,
  data : BytesView,
) -> @tf.Tensor raise @tf.TfError {
  let n = self.size()
  let stored : ((Int32) -> Double)? = match self.quantization {
    Some(Uint8(min~, scale~)) =>
      Some(i => data[i].to_int().to_double() * scale + min)
    Some(Uint16(min~, scale~)) =>
      Some(i => u16(data, 2 * i).to_double() * scale + min)
    Some(Float16) => Some(i => half_to_float(u16(data, 2 * i)))
    None => None
  }
  let buffer : @tf.Buffer = match (stored, self.dtype) {
    (Some(f), I32) => I32(FixedArray::makei(n, i => round(f(i))))
    (Some(f), _) => F32(FixedArray::makei(n, i => Float::from_double(f(i))))
    (None, F32) => F32(floats(data, n))
    (None, I32) => I32(ints(data, n))
    (None, Bool) => Bool(FixedArray::makei(n, i => data[i]))
    (None, Complex64) =>
      Complex64(
        FixedArray::makei(n, i => f32(data, 8 * i)),
        FixedArray::makei(n, i => f32(data, 8 * i + 4)),
      )
    (None, Str) => {
      let mut at = 0
      Str(
        FixedArray::makei(n, _ => {
          let size = u32(data, at).reinterpret_as_int()
          at += 4 + size
          @utf8.decode_lossy(data[at - size:at])
        }),
      )
    }
  }
  @tf.Tensor::from_buffer(buffer, self.shape)
}

///|
/// Restores the tensors from binary data.
pub fn decode_weights(
  data : BytesView,
  specs : Array[WeightSpec],
) -> Map[String, @tf.Tensor] raise @tf.TfError {
  let weights : Map[String, @tf.Tensor] = Map([])
  @tf.tidy(() => {
    let mut rest = data
    let all = []
    for spec in specs {
      let n = spec.byte_length(rest)
      let x = spec.decode(rest[:n])
      weights[spec.name] = x
      all.push(x)
      rest = rest[n:]
    }
    all
  })
  |> ignore
  weights
}
