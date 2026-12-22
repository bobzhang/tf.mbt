// Johannes Baagøe's Alea generator, the only part of `seedrandom` tfjs uses.
function mash() {
  let n = 0xefc8249d;
  return (data) => {
    data = String(data);
    for (let i = 0; i < data.length; i++) {
      n += data.charCodeAt(i);
      let h = 0.02519603282416938 * n;
      n = h >>> 0; h -= n; h *= n; n = h >>> 0; h -= n; n += h * 0x100000000;
    }
    return (n >>> 0) * 2.3283064365386963e-10;
  };
}
function alea(seed) {
  const m = mash();
  let c = 1, s0 = m(' '), s1 = m(' '), s2 = m(' ');
  s0 -= m(seed); if (s0 < 0) s0 += 1;
  s1 -= m(seed); if (s1 < 0) s1 += 1;
  s2 -= m(seed); if (s2 < 0) s2 += 1;
  const next = () => {
    const t = 2091639 * s0 + c * 2.3283064365386963e-10;
    s0 = s1; s1 = s2;
    return (s2 = t - (c = t | 0));
  };
  next.int32 = () => (next() * 0x100000000) | 0;
  next.double = () => next() + ((next() * 0x200000) | 0) * 1.1102230246251565e-16;
  next.quick = next;
  return next;
}
module.exports = { alea };
