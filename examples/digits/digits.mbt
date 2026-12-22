// The MNIST database of handwritten digits, in the format that the tutorials of
// TensorFlow.js use: a picture in which every row is one digit of 28×28 pixels, and ten
// bytes per digit, of which one is 1.

///|
/// Side of the pictures
const SIDE : Int32 = 28

///|
/// The last digits are only used to see how good the network is.
const TESTS : Int32 = 10000

///|
#external
type Digits

///|
extern "js" fn load_digits(from : String) -> @js_async.Promise[Digits] =
  #|async (from) => {
  #|  const image = new Image();
  #|  image.crossOrigin = 'anonymous';
  #|  image.src = from + 'mnist_images.png';
  #|  const answer = await fetch(from + 'mnist_labels_uint8');
  #|  if (!answer.ok) throw new Error(`The labels are not there: ${answer.status}`);
  #|  const marks = new Uint8Array(await answer.arrayBuffer());
  #|  await image.decode();
  #|  const count = Math.min(image.height, Math.floor(marks.length / 10));
  #|  const size = image.width;
  #|  const pixels = new Uint8Array(count * size);
  #|  // The whole picture would need four times the memory at once.
  #|  const ROWS = 5000;
  #|  const canvas = new OffscreenCanvas(size, ROWS);
  #|  const c = canvas.getContext('2d', { willReadFrequently: true });
  #|  for (let from = 0; from < count; from += ROWS) {
  #|    const rows = Math.min(ROWS, count - from);
  #|    c.drawImage(image, 0, from, size, rows, 0, 0, size, rows);
  #|    const { data } = c.getImageData(0, 0, size, rows);
  #|    for (let i = 0; i < rows * size; i++) pixels[from * size + i] = data[i * 4];
  #|    // Let the page react.
  #|    await new Promise((resolve) => setTimeout(resolve));
  #|  }
  #|  const labels = new Uint8Array(count);
  #|  for (let i = 0; i < count; i++) labels[i] = marks.subarray(i * 10, i * 10 + 10).indexOf(1);
  #|  return { pixels, labels, count };
  #|}

///|
extern "js" fn Digits::count(self : Digits) -> Int32 =
  #|(digits) => digits.count

///|
extern "js" fn Digits::label(self : Digits, i : Int32) -> Int32 =
  #|(digits, i) => digits.labels[i]

///|
/// The pixels of these digits, from 0 to 1.
extern "js" fn Digits::pixels(
  self : Digits,
  indices : FixedArray[Int32],
) -> FixedArray[Float] =
  #|({ pixels }, indices) => {
  #|  const result = new Float32Array(indices.length * 784);
  #|  for (let k = 0; k < indices.length; k++) {
  #|    const from = indices[k] * 784;
  #|    for (let i = 0; i < 784; i++) result[k * 784 + i] = pixels[from + i] / 255;
  #|  }
  #|  return result;
  #|}

///|
/// Pictures of shape `[n, SIDE, SIDE, 1]`, and what they show, of shape `[n, 1]`.
fn Digits::batch(
  self : Digits,
  indices : FixedArray[Int32],
) -> (@tf.Tensor, @tf.Tensor) raise {
  let labels = indices.map(i => self.label(i).to_double())
  (
    @tf.Tensor::from_buffer(F32(self.pixels(indices)), [
      indices.length(),
      SIDE,
      SIDE,
      1,
    ]),
    @tf.tensor(Array::from_fixed_array(labels), shape=[indices.length(), 1]),
  )
}

///|
/// Shows some digits, with a caption for each of them.
extern "js" fn Digits::show(
  self : Digits,
  id : String,
  indices : FixedArray[Int32],
  captions : FixedArray[String],
) -> Unit =
  #|({ pixels }, id, indices, captions) => {
  #|  const list = document.getElementById(id);
  #|  list.replaceChildren(...Array.from(indices, (index, k) => {
  #|    const canvas = document.createElement('canvas');
  #|    canvas.width = canvas.height = 28;
  #|    canvas.setAttribute('role', 'img');
  #|    canvas.setAttribute('aria-label', 'A handwritten digit');
  #|    const c = canvas.getContext('2d');
  #|    const image = c.createImageData(28, 28);
  #|    for (let i = 0; i < 784; i++) {
  #|      image.data.fill(255 - pixels[index * 784 + i], i * 4, i * 4 + 3);
  #|      image.data[i * 4 + 3] = 255;
  #|    }
  #|    c.putImageData(image, 0, 0);
  #|    const item = document.createElement('li');
  #|    item.append(canvas, captions[k]);
  #|    return item;
  #|  }));
  #|}
