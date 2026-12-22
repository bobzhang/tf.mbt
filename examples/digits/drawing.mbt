// What the visitor draws.

///|
/// Lets the visitor draw on a canvas.
extern "js" fn start_drawing(id : String) -> Unit =
  #|(id) => {
  #|  const canvas = document.getElementById(id);
  #|  const c = canvas.getContext('2d', { willReadFrequently: true });
  #|  c.lineWidth = canvas.width / 13;
  #|  c.lineCap = c.lineJoin = 'round';
  #|  canvas.style.touchAction = 'none';
  #|  canvas.tfVersion = 0;
  #|  let last = null;
  #|  const at = (e) => {
  #|    const box = canvas.getBoundingClientRect();
  #|    return [(e.clientX - box.left) / box.width * canvas.width,
  #|      (e.clientY - box.top) / box.height * canvas.height];
  #|  };
  #|  const line = (to) => {
  #|    c.beginPath();
  #|    c.moveTo(...last);
  #|    c.lineTo(...to);
  #|    c.stroke();
  #|    last = to;
  #|    canvas.tfVersion++;
  #|  };
  #|  canvas.addEventListener('pointerdown', (e) => {
  #|    last = at(e);
  #|    line(last);
  #|    try { canvas.setPointerCapture(e.pointerId); } catch {}
  #|  });
  #|  canvas.addEventListener('pointermove', (e) => {
  #|    if (!last) return;
  #|    // Browsers combine fast movements.
  #|    const all = e.getCoalescedEvents?.() ?? [];
  #|    for (const part of all.length ? all : [e]) line(at(part));
  #|  });
  #|  for (const end of ['pointerup', 'pointercancel']) {
  #|    canvas.addEventListener(end, () => { last = null; });
  #|  }
  #|}

///|
extern "js" fn clear_drawing(id : String) -> Unit =
  #|(id) => {
  #|  const canvas = document.getElementById(id);
  #|  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
  #|  canvas.tfVersion++;
  #|}

///|
/// Changes whenever the drawing does.
extern "js" fn drawing_version(id : String) -> Int32 =
  #|(id) => document.getElementById(id).tfVersion

///|
/// The drawing in the form of the digits in MNIST: 20 pixels in its larger direction, and
/// its center of mass in the middle of 28×28 pixels. Empty if nothing was drawn. The
/// canvas `preview` shows the result.
extern "js" fn read_drawing(id : String, preview : String) -> FixedArray[Float] =
  #|(id, preview) => {
  #|  const canvas = document.getElementById(id);
  #|  const { width, height } = canvas;
  #|  const small = document.getElementById(preview);
  #|  const s = small.getContext('2d', { willReadFrequently: true });
  #|  s.clearRect(0, 0, 28, 28);
  #|  const ink = canvas.getContext('2d').getImageData(0, 0, width, height).data;
  #|  let left = width, right = -1, top = height, bottom = -1, sum = 0, sumX = 0, sumY = 0;
  #|  for (let y = 0, i = 3; y < height; y++) {
  #|    for (let x = 0; x < width; x++, i += 4) {
  #|      const a = ink[i];
  #|      if (a === 0) continue;
  #|      if (x < left) left = x;
  #|      if (x > right) right = x;
  #|      if (y < top) top = y;
  #|      if (y > bottom) bottom = y;
  #|      sum += a;
  #|      sumX += a * (x + 0.5);
  #|      sumY += a * (y + 0.5);
  #|    }
  #|  }
  #|  if (sum === 0) return new Float32Array(0);
  #|  const scale = 20 / Math.max(right - left + 1, bottom - top + 1);
  #|  // Halve the size as often as possible, because scaling only looks at a few pixels.
  #|  let from = canvas, size = width, rest = scale;
  #|  while (rest < 0.5) {
  #|    const half = new OffscreenCanvas(size / 2, size / 2);
  #|    half.getContext('2d').drawImage(from, 0, 0, size / 2, size / 2);
  #|    from = half;
  #|    size /= 2;
  #|    rest *= 2;
  #|  }
  #|  s.imageSmoothingQuality = 'high';
  #|  s.drawImage(from, 14 - sumX / sum * scale, 14 - sumY / sum * scale, width * scale, height * scale);
  #|  const pixels = s.getImageData(0, 0, 28, 28).data;
  #|  return Float32Array.from({ length: 784 }, (_, i) => pixels[i * 4 + 3] / 255);
  #|}

///|
/// Sets the bars for the ten digits, from 0 to 1, and marks the largest one.
extern "js" fn show_bars(id : String, values : FixedArray[Double]) -> Unit =
  #|(id, values) => {
  #|  const best = values.length ? values.indexOf(Math.max(...values)) : -1;
  #|  [...document.getElementById(id).children].forEach((row, i) => {
  #|    const value = values[i] ?? 0;
  #|    row.classList.toggle('best', i === best);
  #|    row.querySelector('i').style.width = `${value * 100}%`;
  #|    row.querySelector('span').textContent = values.length ? `${(value * 100).toFixed(0)} %` : '';
  #|  });
  #|}
