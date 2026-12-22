///|
/// The backend using vector instructions. JS and wasm-gc have none that can work on
/// arrays, so there is no such backend on these targets.
pub fn simd_backend() -> &Backend? {
  None
}
