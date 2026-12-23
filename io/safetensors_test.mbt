///|
fn safetensors(header : String, data : Bytes) -> Bytes {
  let header = @utf8.encode(header)
  let n = header.length()
  let length = Bytes::from_array([
    (n & 255).to_byte(),
    (n >> 8).to_byte(),
    b'\x00',
    b'\x00',
    b'\x00',
    b'\x00',
    b'\x00',
    b'\x00',
  ])
  length + header + data
}

///|
test "tensors in a safetensors file" {
  let data : Bytes = b"\x00\x00\x80\x3f\x00\x00\x20\xc0\x00\x3e\x00\xc0\xc0\x3f\x80\xc0\xfe\xff\xff\xff"
  let file = @io.Safetensors::new(
    safetensors(
      (
        #|{"__metadata__": {"format": "pt"},
        #| "a": {"dtype": "F32", "shape": [2, 1], "data_offsets": [0, 8]},
        #| "half": {"dtype": "F16", "shape": [2], "data_offsets": [8, 12]},
        #| "brain": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [12, 16]},
        #| "n": {"dtype": "I32", "shape": [], "data_offsets": [16, 20]},
        #| "empty": {"dtype": "F32", "shape": [0, 3], "data_offsets": [20, 20]},
        #| "other": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
        #| "short": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}
      ),
      data,
    ),
  )
  assert_eq(file.names(), ["a", "half", "brain", "n", "empty", "other", "short"])
  let a = file.tensor("a")
  assert_eq(a.shape, [2, 1])
  assert_eq(a.data(), [1, -2.5])
  assert_eq(file.tensor("half").data(), [1.5, -2])
  let brain = file.tensor("brain")
  assert_eq(brain.shape, [1, 2])
  assert_eq(brain.dtype, F32)
  assert_eq(brain.data(), [1.5, -4])
  let n = file.tensor("n")
  assert_eq(n.dtype, I32)
  assert_eq(n.ints(), [-2])
  assert_eq(file.tensor("empty").shape, [0, 3])
  let message = (name : String) => {
    try file.tensor(name) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  inspect(message("b"), content="the safetensors file has no tensor b")
  inspect(message("other"), content="tensor other has the unsupported type U8")
  inspect(message("short"), content="tensor short needs 12 bytes, but has 8")
}

///|
test "damaged safetensors files" {
  let message = (bytes : Bytes) => {
    try @io.Safetensors::new(bytes) catch {
      e => "\{e}"
    } noraise {
      _ => fail("no error")
    }
  }
  inspect(message(b"1234"), content="this is not a safetensors file")
  inspect(
    message(b"\x09\x00\x00\x00\x00\x00\x00\x00{}"),
    content="the safetensors file ends within its header",
  )
  inspect(
    message(safetensors("{", b"")),
    content="the header of the safetensors file is not valid JSON",
  )
  inspect(
    message(
      safetensors(
        "{\"a\": {\"dtype\": \"F32\", \"shape\": [1], \"data_offsets\": [0, 4]}}",
        b"123",
      ),
    ),
    content="the data of tensor a is not in the safetensors file",
  )
}
