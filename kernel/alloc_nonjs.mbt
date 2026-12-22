// Storage primitives for wasm, wasm-gc and native, where views are real copies.

///|
pub fn alloc_f32(n : Int32) -> FixedArray[Float] {
  FixedArray::make(n, 0)
}

///|
pub fn alloc_i32(n : Int32) -> FixedArray[Int32] {
  FixedArray::make(n, 0)
}

///|
pub fn alloc_u8(n : Int32) -> FixedArray[Byte] {
  FixedArray::make(n, 0)
}

///|
fn alloc_f64(n : Int32) -> FixedArray[Double] {
  FixedArray::make(n, 0)
}

///|
fn view_f32(a : FixedArray[Float]) -> FixedArray[Double] {
  let r = alloc_f64(a.length())
  for i in 0..<a.length() {
    r[i] = a[i].to_double()
  }
  r
}

///|
fn view_i32(a : FixedArray[Int32]) -> FixedArray[Double] {
  let r = alloc_f64(a.length())
  for i in 0..<a.length() {
    r[i] = a[i].to_double()
  }
  r
}

///|
fn view_u8(a : FixedArray[Byte]) -> FixedArray[Double] {
  let r = alloc_f64(a.length())
  for i in 0..<a.length() {
    r[i] = a[i].to_int().to_double()
  }
  r
}

///|
fn out_f32(n : Int32) -> FixedArray[Double] {
  alloc_f64(n)
}

///|
fn out_i32(n : Int32) -> FixedArray[Double] {
  alloc_f64(n)
}

///|
fn out_u8(n : Int32) -> FixedArray[Double] {
  alloc_f64(n)
}

///|
fn seal_f32(a : FixedArray[Double]) -> FixedArray[Float] {
  let r = alloc_f32(a.length())
  for i in 0..<a.length() {
    r[i] = Float::from_double(a[i])
  }
  r
}

///|
fn seal_i32(a : FixedArray[Double]) -> FixedArray[Int32] {
  let r = alloc_i32(a.length())
  for i in 0..<a.length() {
    r[i] = a[i].to_int()
  }
  r
}

///|
fn seal_u8(a : FixedArray[Double]) -> FixedArray[Byte] {
  let r = alloc_u8(a.length())
  for i in 0..<a.length() {
    r[i] = a[i].to_int().to_byte()
  }
  r
}
