// Storage primitives for the JS target.
//
// A `FixedArray[Float]` is compiled to a plain JS array and only ever accessed
// with `a[i]` and `a.length`, so a `Float32Array` can stand in for one. The same
// holds for `Int32Array` and `Uint8Array`. Reading any of them yields a JS number,
// which is exactly a MoonBit `Double`, so they can also be *viewed* as
// `FixedArray[Double]` without copying; writes through such a view are rounded or
// truncated by the typed array itself, just like in tfjs.

///|
pub extern "js" fn alloc_f32(n : Int32) -> FixedArray[Float] =
  #|(n) => new Float32Array(n)

///|
pub extern "js" fn alloc_i32(n : Int32) -> FixedArray[Int32] =
  #|(n) => new Int32Array(n)

///|
pub extern "js" fn alloc_u8(n : Int32) -> FixedArray[Byte] =
  #|(n) => new Uint8Array(n)

///|
extern "js" fn alloc_f64(n : Int32) -> FixedArray[Double] =
  #|(n) => new Float64Array(n)

///|
extern "js" fn view_f32(a : FixedArray[Float]) -> FixedArray[Double] =
  #|(a) => a

///|
extern "js" fn view_i32(a : FixedArray[Int32]) -> FixedArray[Double] =
  #|(a) => a

///|
extern "js" fn view_u8(a : FixedArray[Byte]) -> FixedArray[Double] =
  #|(a) => a

///|
/// Allocates zeroed output storage that `seal_*` can turn into a buffer.
extern "js" fn out_f32(n : Int32) -> FixedArray[Double] =
  #|(n) => new Float32Array(n)

///|
extern "js" fn out_i32(n : Int32) -> FixedArray[Double] =
  #|(n) => new Int32Array(n)

///|
extern "js" fn out_u8(n : Int32) -> FixedArray[Double] =
  #|(n) => new Uint8Array(n)

///|
extern "js" fn seal_f32(a : FixedArray[Double]) -> FixedArray[Float] =
  #|(a) => a instanceof Float32Array ? a : Float32Array.from(a)

///|
extern "js" fn seal_i32(a : FixedArray[Double]) -> FixedArray[Int32] =
  #|(a) => a instanceof Int32Array ? a : Int32Array.from(a)

///|
extern "js" fn seal_u8(a : FixedArray[Double]) -> FixedArray[Byte] =
  #|(a) => a instanceof Uint8Array ? a : Uint8Array.from(a)
