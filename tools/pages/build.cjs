// Makes a static website of the demos, for GitHub Pages or any other server:
//   node tools/pages/build.cjs [directory]
//
// Before, examples/llm/model needs the language model, see README.mbt.md.
//
// It has the same directories as this repository, and only contains relative links, so it
// can be served from anywhere, like https://name.github.io/repository/.
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const root = path.resolve(__dirname, '../..');
const site = path.resolve(process.argv[2] ?? path.join(root, '_build/site'));
const demos = ['fluid', 'automaton', 'writer', 'digits', 'llm'];

const write = (name, content) => {
  const file = path.join(site, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, content);
};
const read = (name) => fs.readFileSync(path.join(root, name));
const copy = (name) => write(name, read(name));

const model = ['model.json', 'model.weights.bin'].map((name) => `examples/llm/model/${name}`);
for (const name of model) {
  if (!fs.existsSync(path.join(root, name))) {
    throw new Error(`${name} is missing. README.mbt.md tells how to make it.`);
  }
}

execFileSync('moon', ['build', '--release', '--target', 'js', ...demos.map((d) => `examples/${d}`)], {
  cwd: root, stdio: 'inherit',
});

for (const demo of demos) {
  const built = `_build/js/release/build/examples/${demo}/${demo}.js`;
  const page = `examples/${demo}/index.html`;
  const html = read(page).toString();
  if (!html.includes(`"/${built}"`)) throw new Error(`${page} does not load /${built}`);
  write(page, html.replace(`"/${built}"`, `"${demo}.js"`));
  write(`examples/${demo}/${demo}.js`, read(built));
}
copy('examples/index.html');
copy('examples/demo.css');
copy('examples/webgpu.js');
for (const image of fs.readdirSync(path.join(root, 'examples/images'))) copy(`examples/images/${image}`);

// What the GPT learns from
const list = read('examples/writer/model/writer.mbt').toString().match(/let sources[^=]*= \[([^\]]*)\]/)[1];
const sources = [...list.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
if (sources.length === 0) throw new Error('found no sources in examples/writer/model/writer.mbt');
sources.forEach(copy);

// The language model, whose license asks for a copy of itself
model.forEach(copy);
copy('LICENSE');

write('index.html', `<!doctype html>
<meta charset="utf-8">
<title>tf.mbt demos</title>
<meta http-equiv="refresh" content="0; url=examples/index.html">
<a href="examples/index.html">Demos of tf.mbt</a>
`);
// Without this file, a branch on GitHub Pages goes through Jekyll.
write('.nojekyll', '');
console.log(`The website is in ${path.relative(process.cwd(), site) || '.'}`);
