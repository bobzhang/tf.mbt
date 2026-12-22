// Runs the *real* tfjs (core, CPU backend, layers, converter and data) straight from the TypeScript
// sources in .repos/tfjs, so its results can be used as golden values.
//
// Needs a `typescript` module. Set TYPESCRIPT to its path, or have it resolvable
// from here (e.g. `npm i typescript` in this directory).
const Module = require('module');
const fs = require('fs');
const path = require('path');
const ts = require(process.env.TYPESCRIPT || 'typescript');

const root = path.resolve(__dirname, '../../.repos/tfjs');
const pkgs = {
  '@tensorflow/tfjs-core': 'tfjs-core/src',
  '@tensorflow/tfjs-layers': 'tfjs-layers/src',
  '@tensorflow/tfjs-backend-cpu': 'tfjs-backend-cpu/src',
  '@tensorflow/tfjs-converter': 'tfjs-converter/src',
  '@tensorflow/tfjs-data': 'tfjs-data/src',
};
const stubs = { seedrandom: 'seedrandom_stub.cjs', long: 'long_stub.cjs' };

const origResolve = Module._resolveFilename;
Module._resolveFilename = function (req, parent, ...rest) {
  if (stubs[req]) return path.join(__dirname, stubs[req]);
  // The build turns these tables into TypeScript.
  const table = /\.\/op_list\/(\w+)$/.exec(req);
  if (table) return path.join(root, 'tfjs-converter/python/tensorflowjs/op_list', `${table[1]}.json`);
  let p = null;
  for (const [name, dir] of Object.entries(pkgs)) {
    if (req === name) p = path.join(root, dir, 'index');
    else if (req.startsWith(name + '/dist/')) p = path.join(root, dir, req.slice(name.length + 6));
  }
  if (!p && req.startsWith('.') && parent && parent.filename && parent.filename.startsWith(root)) {
    p = path.resolve(path.dirname(parent.filename), req);
  }
  if (p) {
    for (const c of [p + '.ts', path.join(p, 'index.ts'), p]) {
      if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
    }
  }
  return origResolve.call(this, req, parent, ...rest);
};
Module._extensions['.ts'] = (mod, filename) => {
  const out = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2017, esModuleInterop: false },
    fileName: filename,
  });
  mod._compile(out.outputText, filename);
};

const loadJson = Module._extensions['.json'];
Module._extensions['.json'] = (mod, filename) => {
  loadJson(mod, filename);
  if (filename.includes('op_list')) mod.exports = { json: mod.exports };
};

const tf = require('@tensorflow/tfjs-core');
require(path.join(root, 'tfjs-core/src/public/chained_ops/register_all_chained_ops.ts'));
require(path.join(root, 'tfjs-core/src/register_all_gradients.ts'));
require('@tensorflow/tfjs-backend-cpu');
module.exports = {
  tf,
  layers: () => require('@tensorflow/tfjs-layers'),
  converter: () => require('@tensorflow/tfjs-converter'),
  data: () => require('@tensorflow/tfjs-data'),
  // Parts that no package exports, such as 'tfjs-layers/src/layers/nlp/tokenizers'.
  source: (name) => require(path.join(root, name + '.ts')),
};
