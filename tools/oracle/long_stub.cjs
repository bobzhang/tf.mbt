// The part of the package 'long' that tfjs needs to hash strings: unsigned 64-bit
// integers.
const mask = (1n << 64n) - 1n;
class Long {
  constructor(v) { this.v = v & mask; }
  static of(x) { return x instanceof Long ? x.v : BigInt(x); }
  static fromString(s, _unsigned, radix) { return new Long(BigInt(radix === 16 ? `0x${s}` : s)); }
  static fromNumber(n) { return new Long(BigInt(n)); }
  static fromBytes(bytes, _unsigned, littleEndian) {
    return new Long((littleEndian ? [...bytes].reverse() : bytes).reduce((r, b) => (r << 8n) | BigInt(b), 0n));
  }
  add(x) { return new Long(this.v + Long.of(x)); }
  mul(x) { return new Long(this.v * Long.of(x)); }
  xor(x) { return new Long(this.v ^ Long.of(x)); }
  or(x) { return new Long(this.v | Long.of(x)); }
  and(x) { return new Long(this.v & Long.of(x)); }
  shl(n) { return new Long(this.v << BigInt(n)); }
  shru(n) { return new Long(this.v >> BigInt(n)); }
  modulo(x) { return new Long(this.v % Long.of(x)); }
  getLowBitsUnsigned() { return Number(this.v & 0xffffffffn); }
}
Long.UZERO = new Long(0n);
module.exports = Long;
