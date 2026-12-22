// Checks that models in localStorage can be exchanged with tfjs:
//   moon build --release --target js tools/webgpu/storage
//   TYPESCRIPT=/path/to/typescript node tools/oracle/check_storage.cjs
const path = require('path');
const items = new Map();
const storage = {
  getItem: (k) => items.get(k) ?? null,
  setItem: (k, v) => { items.set(k, String(v)); },
  removeItem: (k) => { items.delete(k); },
  key: (i) => [...items.keys()][i] ?? null,
  get length() { return items.size; },
};
Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true });
const { tf, layers: load } = require('./load_tfjs.cjs');
const layers = load();
globalThis.window = { localStorage: storage };
tf.env().set('IS_BROWSER', true);
const handlers = require(path.join(__dirname, '../../.repos/tfjs/tfjs-core/src/io/local_storage.ts'));
(async () => {
  const mbt = path.join(__dirname, '../../_build/js/release/build/tools/webgpu/storage/storage.js');
  await new Promise((resolve) => {
    globalThis.tfStorageReport = (line) => { console.log(line); if (line === 'done') resolve(); };
    require(mbt);
  });
  const model = await layers.loadLayersModel(handlers.browserLocalStorage('port-model'));
  console.log(`tfjs loads it: ${model.name === 'stored'}, ${JSON.stringify(model.getUserDefinedMetadata())}`);
  await model.save(handlers.browserLocalStorage('tfjs-model'));
  const keys = (name) => [...items.keys()].filter((k) => k.includes(name)).map((k) => k.replace(name, '')).sort();
  console.log(`same keys: ${JSON.stringify(keys('port-model')) === JSON.stringify(keys('tfjs-model'))}`);
  const data = (name) => items.get(`tensorflowjs_models/${name}/weight_data`);
  console.log(`same weights: ${data('port-model') === data('tfjs-model')}`);
})();
