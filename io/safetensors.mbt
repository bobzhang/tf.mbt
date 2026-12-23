// The format in which most models are published on Hugging Face: a description of all tensors
// as JSON, followed by their elements.

///|
/// The tensors in a `.safetensors` file.
struct Safetensors {
  data : BytesView
  entries : Map[String, SafetensorsEntry]
}

///|
priv struct SafetensorsEntry {
  dtype : String
  shape : Array[Int32]
  from : Int32
  to : Int32
}

///|
/// Reads the description. The tensors are only made when they are needed.
pub fn Safetensors::new(bytes : BytesView) -> Safetensors raise @tf.TfError {
  guard bytes.length() >= 8 && u32(bytes, 4) == 0 else {
    raise invalid("this is not a safetensors file")
  }
  let length = u32(bytes, 0).reinterpret_as_int()
  guard length >= 0 && length <= bytes.length() - 8 else {
    raise invalid("the safetensors file ends within its header")
  }
  let json = @json.parse(@utf8.decode_lossy(bytes[8:8 + length])) catch {
    _ => raise invalid("the header of the safetensors file is not valid JSON")
  }
  guard json is Object(map) else {
    raise invalid("the header of the safetensors file is not an object")
  }
  let data = bytes[8 + length:]
  let entries = Map([])
  for name, entry in map {
    if name == "__metadata__" {
      continue
    }
    guard entry
      is {
        "dtype": String(dtype),
        "shape": Array(dims),
        "data_offsets": [Number(from, ..), Number(to, ..)],
        ..
      } else {
      raise invalid("the safetensors file describes \{name} in an unknown way")
    }
    let shape = dims.map(d => {
      guard d is Number(n, ..) && n >= 0 else {
        raise invalid("invalid shape of tensor \{name}")
      }
      n.to_int()
    })
    guard from >= 0 && from <= to && to <= data.length().to_double() else {
      raise invalid("the data of tensor \{name} is not in the safetensors file")
    }
    entries[name] = SafetensorsEntry::{
      dtype,
      shape,
      from: from.to_int(),
      to: to.to_int(),
    }
  }
  { data, entries, }
}

///|
pub fn Safetensors::names(self : Safetensors) -> Array[String] {
  self.entries.keys().collect()
}

///|
/// Makes the tensor with this name. Floats with 16 bits become normal ones.
pub fn Safetensors::tensor(
  self : Safetensors,
  name : String,
) -> @tf.Tensor raise @tf.TfError {
  guard self.entries.get(name) is Some({ dtype, shape, from, to, }) else {
    raise invalid("the safetensors file has no tensor \{name}")
  }
  let data = self.data[from:to]
  let n = shape.fold(init=1, (a, b) => a * b)
  let size = match dtype {
    "F32" | "I32" => 4
    "F16" | "BF16" => 2
    _ => raise Unsupported("tensor \{name} has the unsupported type \{dtype}")
  }
  guard data.length() == n * size else {
    raise invalid(
      "tensor \{name} needs \{n * size} bytes, but has \{data.length()}",
    )
  }
  let buffer : @tf.Buffer = match dtype {
    "F32" => F32(floats(data, n))
    "I32" => I32(ints(data, n))
    "F16" =>
      F32(
        FixedArray::makei(n, i => {
          Float::from_double(half_to_float(u16(data, 2 * i)))
        }),
      )
    // The upper half of a float with 32 bits
    _ =>
      F32(
        FixedArray::makei(n, i => {
          Float::reinterpret_from_uint(
            u16(data, 2 * i).reinterpret_as_uint() << 16,
          )
        }),
      )
  }
  @tf.Tensor::from_buffer(buffer, shape)
}
