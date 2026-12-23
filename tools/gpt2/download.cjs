// Downloads DistilGPT-2 (354 MB) from Hugging Face, for tools/gpt2 to convert:
//   node tools/gpt2/download.cjs directory
//
// This is always the same version of the model, and every file has to have the expected
// content. Files that are there already are not downloaded again.
const fs = require('fs');
const path = require('path');
const { createHash } = require('crypto');

const from = 'https://huggingface.co/distilbert/distilgpt2/resolve/2290a62682d06624634c1f46a6ad5be0f47f38aa';
// With their SHA-256
const files = {
  'config.json': '4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a',
  'vocab.json': '196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
  'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
  'model.safetensors': 'e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b',
};
const attempts = 3;

async function sha256(file) {
  const hash = createHash('sha256');
  for await (const part of fs.createReadStream(file)) hash.update(part);
  return hash.digest('hex');
}

async function download(name, to) {
  const response = await fetch(`${from}/${name}`);
  if (!response.ok) throw new Error(`status code ${response.status}`);
  // A download that breaks off must not leave a file that looks complete.
  const part = `${to}.part`;
  await fs.promises.writeFile(part, response.body);
  const found = await sha256(part);
  if (found !== files[name]) throw new Error(`the SHA-256 is ${found} instead of ${files[name]}`);
  fs.renameSync(part, to);
}

async function main() {
  const directory = process.argv[2];
  if (!directory) throw new Error('usage: node tools/gpt2/download.cjs directory');
  fs.mkdirSync(directory, { recursive: true });
  for (const name of Object.keys(files)) {
    const to = path.join(directory, name);
    if (fs.existsSync(to) && await sha256(to) === files[name]) {
      console.log(`${name} is there already`);
      continue;
    }
    for (let attempt = 1; ; attempt++) {
      try {
        await download(name, to);
        break;
      } catch (error) {
        const reason = `${name}: ${error.message}${error.cause ? ` (${error.cause.message})` : ''}`;
        if (attempt === attempts) throw new Error(reason);
        console.log(`${reason}, trying again`);
        await new Promise((resolve) => setTimeout(resolve, 5000 * attempt));
      }
    }
    console.log(`${name} downloaded`);
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
