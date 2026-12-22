// What the demos need from their pages.

///|
/// Shows a text in the element with this id.
pub extern "js" fn show(id : String, text : String) -> Unit =
  #|(id, text) => { document.getElementById(id).textContent = text; }

///|
/// The number in an `<input>` or `<select>`.
pub extern "js" fn number(id : String) -> Double =
  #|(id) => Number(document.getElementById(id).value)

///|
/// The text in an `<input>` or `<select>`.
pub extern "js" fn text(id : String) -> String =
  #|(id) => document.getElementById(id).value

///|
/// Whether a checkbox is on.
pub extern "js" fn checked(id : String) -> Bool =
  #|(id) => document.getElementById(id).checked

///|
/// Whether the button was clicked since the last call.
pub extern "js" fn clicked(id : String) -> Bool =
  #|(id) => {
  #|  const button = document.getElementById(id);
  #|  if (button.tfClicks === undefined) {
  #|    button.tfClicks = 0;
  #|    button.addEventListener('click', () => { button.tfClicks++; });
  #|  }
  #|  const clicks = button.tfClicks;
  #|  button.tfClicks = 0;
  #|  return clicks > 0;
  #|}

///|
/// A parameter of the page's address, or an empty string.
pub extern "js" fn query(name : String) -> String =
  #|(name) => new URLSearchParams(location.search).get(name) ?? ''

///|
/// Milliseconds since the page was opened.
pub extern "js" fn now() -> Double =
  #|() => performance.now()

///|
extern "js" fn read_pointer(id : String) -> FixedArray[Double] =
  #|(id) => {
  #|  const canvas = document.getElementById(id);
  #|  if (!canvas.tfPointer) {
  #|    const p = canvas.tfPointer = { x: 0, y: 0, dx: 0, dy: 0, down: 0 };
  #|    const move = (e) => {
  #|      const box = canvas.getBoundingClientRect();
  #|      const x = (e.clientX - box.left) / box.width, y = (e.clientY - box.top) / box.height;
  #|      if (p.down) { p.dx += x - p.x; p.dy += y - p.y; }
  #|      p.x = x;
  #|      p.y = y;
  #|    };
  #|    canvas.style.touchAction = 'none';
  #|    canvas.addEventListener('pointerdown', (e) => {
  #|      move(e);
  #|      p.down = 1;
  #|      try { canvas.setPointerCapture(e.pointerId); } catch {}
  #|    });
  #|    canvas.addEventListener('pointermove', move);
  #|    for (const end of ['pointerup', 'pointercancel']) {
  #|      canvas.addEventListener(end, () => { p.down = 0; });
  #|    }
  #|  }
  #|  const p = canvas.tfPointer;
  #|  const result = [p.x, p.y, p.dx, p.dy, p.down];
  #|  p.dx = p.dy = 0;
  #|  return result;
  #|}

///|
/// The mouse or finger on an element. All numbers are relative to its size.
pub struct Pointer {
  x : Double
  y : Double
  /// The movement since the last call while pressed.
  dx : Double
  dy : Double
  down : Bool
}

///|
pub fn pointer(id : String) -> Pointer {
  let p = read_pointer(id)
  { x: p[0], y: p[1], dx: p[2], dy: p[3], down: p[4] > 0, }
}

///|
extern "js" fn draw_lines(id : String, values : FixedArray[Double]) -> Unit =
  #|(id, values) => {
  #|  const canvas = document.getElementById(id);
  #|  const ratio = devicePixelRatio;
  #|  const w = canvas.width = canvas.clientWidth * ratio;
  #|  const h = canvas.height = canvas.clientHeight * ratio;
  #|  const c = canvas.getContext('2d');
  #|  if (values.length < 2) return;
  #|  const lo = Math.min(...values), hi = Math.max(...values);
  #|  const at = (v) => h - 2 * ratio - (v - lo) / (hi - lo || 1) * (h - 4 * ratio);
  #|  c.strokeStyle = getComputedStyle(canvas).color;
  #|  c.lineWidth = 1.5 * ratio;
  #|  c.beginPath();
  #|  values.forEach((v, i) => c.lineTo(i / (values.length - 1) * w, at(v)));
  #|  c.stroke();
  #|}

///|
/// Draws a line through at most `points` averages of the values.
pub fn plot(id : String, values : Array[Double], points~ : Int32 = 200) -> Unit {
  let n = values.length()
  let count = Int32::min(points, n)
  let line = FixedArray::makei(count, i => {
    let (from, to) = (i * n / count, (i + 1) * n / count)
    let part = values[from:to]
    part.fold(init=0.0, (a, b) => a + b) / part.length().to_double()
  })
  draw_lines(id, line)
}

///|
/// Measures how often something happens per second.
pub struct Rate {
  priv mut since : Double
  priv mut count : Int32
  mut per_second : Double
}

///|
pub fn Rate::new() -> Rate {
  { since: now(), count: 0, per_second: 0, }
}

///|
/// Counts one event. The result is true when there is a new measurement.
pub fn Rate::tick(self : Rate) -> Bool {
  self.count += 1
  let passed = now() - self.since
  if passed < 500 {
    return false
  }
  self.per_second = self.count.to_double() / passed * 1000
  self.since = now()
  self.count = 0
  true
}
