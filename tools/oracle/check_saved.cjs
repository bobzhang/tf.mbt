// Loads models saved by the port with tfjs, compares the predictions, and continues the
// training to compare the losses:
//   moon run --target js tools/oracle/saved > models.txt
//   TYPESCRIPT=/path/to/typescript node tools/oracle/check_saved.cjs models.txt
const fs = require('fs');
const warn = console.warn; console.warn = () => {};
const { tf, layers: load } = require('./load_tfjs.cjs');
const layers = load();
console.warn = warn;

const tensor = ({ shape, values }) => tf.tensor(values, shape);
const single = (xs) => (xs.length === 1 ? xs[0] : xs);
const difference = (a, b) => {
  if (a.length !== b.length) return Infinity;
  return a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);
};
(async () => {
  let failed = 0;
  for (const line of fs.readFileSync(process.argv[2], 'utf8').trim().split('\n')) {
    const saved = JSON.parse(line);
    try {
      const { weightsManifest, ...artifacts } = saved.model;
      const bytes = Buffer.from(saved.weights, 'base64');
      const model = await layers.loadLayersModel({
        load: async () => ({
          ...artifacts,
          weightSpecs: weightsManifest.flatMap((g) => g.weights),
          weightData: new Uint8Array(bytes).buffer,
        }),
      });
      const xs = saved.inputs.map(tensor), ys = saved.targets.map(tensor);
      const outputs = [model.predict(single(xs))].flat();
      const errors = outputs.map((y, i) => difference([...y.dataSync()], saved.predictions[i].values));
      const history = await model.fit(single(xs), single(ys), { epochs: 3, shuffle: false, verbose: 0, yieldEvery: 'never' });
      const loss = difference(history.history.loss, saved.losses);
      const ok = Math.max(...errors) < 1e-5 && loss < 1e-4;
      if (!ok) failed++;
      console.log(`${ok ? 'ok    ' : 'FAILED'} ${saved.name}: predictions differ by ${Math.max(...errors).toExponential(1)}, losses by ${loss.toExponential(1)}`);
    } catch (e) {
      failed++;
      console.log(`FAILED ${saved.name}: ${e.stack.split('\n').slice(0, 3).join('\n')}`);
    }
  }
  process.exit(failed ? 1 : 0);
})();
