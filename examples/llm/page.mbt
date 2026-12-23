///|
extern "js" fn set_text(id : String, text : String) -> Unit =
  #|(id, text) => {
  #|  const area = document.getElementById(id);
  #|  area.value = text;
  #|  area.scrollTop = area.scrollHeight;
  #|}

///|
/// Whether the text can be changed, and what the button does.
extern "js" fn set_writing(writing : Bool) -> Unit =
  #|(writing) => {
  #|  document.getElementById('text').readOnly = writing;
  #|  const button = document.getElementById('go');
  #|  button.disabled = false;
  #|  button.textContent = writing ? 'Stop' : 'Continue the text';
  #|}

///|
/// Loads a file and tells how much of it is there, in bytes, and its size, or 0 if unknown.
extern "js" fn load(
  url : String,
  progress : (Double, Double) -> Unit,
) -> @js_async.Promise[Bytes] =
  #|async (url, progress) => {
  #|  const response = await fetch(url);
  #|  if (!response.ok) throw new Error(`${url}: status code ${response.status}`);
  #|  // The length of a compressed file says nothing about what comes out of it.
  #|  const compressed = response.headers.has('content-encoding');
  #|  const total = compressed ? 0 : Number(response.headers.get('content-length') ?? 0);
  #|  const parts = [];
  #|  let length = 0;
  #|  const reader = response.body.getReader();
  #|  for (;;) {
  #|    const { done, value } = await reader.read();
  #|    if (done) break;
  #|    parts.push(value);
  #|    length += value.length;
  #|    progress(length, total);
  #|  }
  #|  const bytes = new Uint8Array(length);
  #|  let at = 0;
  #|  for (const part of parts) { bytes.set(part, at); at += part.length; }
  #|  return bytes;
  #|}
