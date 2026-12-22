// The reference values are those of tfjs-core/src/hash_util_test.ts, which come from
// FarmHash.

///|
/// The bytes that the reference implementation tests with.
fn random_bytes(n : Int32) -> Array[Byte] {
  let mut seed : UInt64 = 10
  Array::makei(n, _ => {
    let product = seed * 0x41a7
    seed = (product >> 31) + (product & 0x7fffffff)
    if seed > 0x7fffffff {
      seed -= 0x7fffffff
    }
    ((seed >> 1) & 0xff).to_byte()
  })
}

///|
test "fingerprints of all lengths" {
  let bytes = random_bytes(1000)
  let expected : Array[(Int32, UInt64)] = [
    (0, 0x9ae16a3b2f90404f),
    (1, 0x49d8a5e3fa93c327),
    (2, 0xfd259abb0ff2bf12),
    (3, 0x781f1c6437096ac2),
    (4, 0x0f1369d6c0b45716),
    (5, 0x02d8cec6394de09a),
    (7, 0x1faf6c6d43626c48),
    (9, 0xc93efd6dbe139be8),
    (12, 0x65abbc967c87d515),
    (16, 0x3f61450a03cff5af),
    (20, 0x5d2fe297e45fed1a),
    (26, 0xeb665983aeb9ab94),
    (33, 0x3a5f3890b124b4a3),
    (42, 0xf0c1cd66d7d9f246),
    (53, 0xcf7e3e4b1efeba6d),
    (67, 0x0ced753b45740875),
    (84, 0xa585e0be01846ff4),
    (105, 0xfb6496deb356cdda),
    (132, 0xf2e4c5b6db6c154a),
    (166, 0x4498451c3bca85a0),
    (208, 0xd604355fa4d0b14e),
    (261, 0xbb165e6b84ba9cdf),
    (327, 0x9ebfab4519b1348c),
    (409, 0x5921974ba2e9a5c2),
    (512, 0xa86a96e7a44282e3),
    (640, 0xdd731dfee500aa3c),
    (800, 0xa69f3400e6c98357),
    (1000, 0x5c63b66443990bec),
  ]
  for (n, hash) in expected {
    assert_eq(fingerprint64(Bytes::from_array(bytes[:n])), hash)
  }
}

///|
test "fingerprints of strings" {
  let mix = (hash : UInt64) => {
    let mul : UInt64 = 0x9ddfea08eb382d69
    let b = hash * mul
    let b = (b ^ (b >> 44)) * mul
    (b ^ (b >> 41)) * mul
  }
  let expected : Array[(Int32, UInt64)] = [
    (40, 0x2117170c4aebaffe),
    (60, 0xe252963f3fd7a3af),
    (70, 0xb0a8cf4a56c570fa),
    (80, 0xd6ddaa49ddef5839),
    (90, 0x168f3a694b4dce29),
  ]
  for (n, hash) in expected {
    assert_eq(mix(fingerprint64(@utf8.encode("x".repeat(n)))), hash)
  }
}

///|
test "fingerprints of many different strings" {
  let count = 800
  let s : Array[Byte] = Array::make(4 * count, 0)
  let mut len = 0
  let mut h : UInt64 = 0
  let add = (n : Int32) => {
    h = h ^ fingerprint64(Bytes::from_array(s[:n]))
    h = (h ^ (h >> 41)) * 949921979
    s[len] = (97UL + (h & 0xfffff) % 26).to_byte()
    len += 1
  }
  for i in 0..<count {
    add(i)
    add(i * i % len)
    add(i * i * i % len)
    add(len)
    let x0 = s[len - 1].to_int()
    let x1 = s[len - 2].to_int()
    let x2 = s[len - 3].to_int()
    let x3 = s[len >> 1].to_int()
    let j = ((x0 << 16) + (x1 << 8) + x2) % len
    s[j] = s[j] ^ x3.to_byte()
    let j = ((x1 << 16) + (x2 << 8) + x3) % len
    s[j] = s[j] ^ (i % 256).to_byte()
  }
  assert_eq(h, 0x7a1d67c50ec7e167)
}
