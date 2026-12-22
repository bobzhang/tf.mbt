// Builds both sides of the comparison with tfjs, see index.html:
//   node tools/compare/build.cjs
//
// Bundles tfjs with its WebGPU backend straight from the TypeScript sources in .repos/tfjs,
// so it needs a `typescript` module, like tools/oracle/load_tfjs.cjs.
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const ts = require(process.env.TYPESCRIPT || 'typescript');

const root = path.resolve(__dirname, '../..');
const tfjs = path.join(root, '.repos/tfjs');
const out = path.join(root, '_build/compare/tfjs.js');

const resolve = (name, from) => {
  if (name === 'seedrandom' || name === 'long') return path.join(root, `tools/oracle/${name}_stub.cjs`);
  // The build of tfjs turns these tables into TypeScript.
  const table = /\.\/op_list\/(\w+)$/.exec(name);
  if (table) return path.join(tfjs, `tfjs-converter/python/tensorflowjs/op_list/${table[1]}.json`);
  const pkg = /^@tensorflow\/tfjs-([a-z-]+?)(?:\/dist\/(.*))?$/.exec(name);
  const file = pkg ? path.join(tfjs, `tfjs-${pkg[1]}/src`, pkg[2] ?? 'index')
    : name.startsWith('.') ? path.resolve(path.dirname(from), name) : null;
  const files = file ? [file + '.ts', path.join(file, 'index.ts'), file] : [];
  return files.find((f) => fs.existsSync(f) && fs.statSync(f).isFile());
};

const ids = new Map(), modules = [], missing = new Set();
const add = (file) => {
  if (ids.has(file)) return ids.get(file);
  const id = ids.size;
  ids.set(file, id);
  let code = fs.readFileSync(file, 'utf8');
  if (file.endsWith('.json')) code = `module.exports = { json: ${code} };`;
  if (file.endsWith('.ts')) {
    const compilerOptions = {
      module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2017, removeComments: true,
    };
    code = ts.transpileModule(code, { fileName: file, compilerOptions }).outputText;
  }
  code = code.replace(/require\((['"])([^'"]+)\1\)/g, (all, _, name) => {
    const found = resolve(name, file);
    if (found) return `require(${add(found)})`;
    missing.add(name);
    return all;
  });
  modules[id] = `(module, exports, require) => {${code}\n}`;
  return id;
};

const entries = [
  'tfjs-core/src/index', 'tfjs-core/src/public/chained_ops/register_all_chained_ops',
  'tfjs-core/src/register_all_gradients', 'tfjs-backend-cpu/src/index',
  'tfjs-backend-webgpu/src/index', 'tfjs-layers/src/index',
  'tfjs-converter/src/index',
].map((name) => add(path.join(tfjs, name + '.ts')));
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, `(() => {
const modules = [${modules.join(',\n')}];
const loaded = [];
const require = (id) => {
  // Modules of Node, which are not used in browsers
  if (typeof id !== 'number') return {};
  if (!loaded[id]) {
    loaded[id] = { exports: {} };
    modules[id](loaded[id], loaded[id].exports, require);
  }
  return loaded[id].exports;
};
const entries = [${entries}].map(require);
window.tf = entries[0];
window.tfl = entries[5];
window.tfc = entries[6];
})();
`);
console.log(`tfjs: ${modules.length} modules, without ${[...missing].join(', ') || 'exceptions'}`);

execFileSync('moon', ['build', '--release', '--target', 'js', 'tools/compare'], {
  cwd: root, stdio: 'inherit',
});
