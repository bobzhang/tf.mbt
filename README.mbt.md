# tf

A port of [TensorFlow.js](https://github.com/tensorflow/tfjs) to
[MoonBit](https://www.moonbitlang.com): tensors, automatic differentiation, optimizers,
a Keras-style layers API, saved models, graph models and data pipelines. It runs on JS,
wasm, wasm-gc and native, with SIMD instructions on wasm and native, and on the GPU in
browsers with WebGPU.

| Package | Contents | In tfjs |
| --- | --- | --- |
| `moonbit-community/tf` | tensors, operations, gradients, optimizers | `tfjs-core` |
| `kernel` | the CPU and SIMD backends, and the trait for others | `tfjs-backend-cpu`, `-wasm` |
| `webgpu` | the WebGPU backend, for the JS target | `tfjs-backend-webgpu` |
| `layers` | layers, models, training | `tfjs-layers` |
| `io` | reading and writing models | `tf.io` |
| `graph` | models converted from TensorFlow | `tfjs-converter` |
| `data` | datasets, CSV and text files | `tfjs-data` |
| `browser` | canvas, images, files, webcam, microphone | `tf.browser`, `tfjs-data` |
| `nlp` | the tokenizer and the network of GPT-2, and writing text with it | `tfjs-layers` (not exported) |

## Tensors and gradients

```mbt check
///|
test "readme: tensors" {
  let x = @tf.tensor([[1.0, 2.0], [3.0, 4.0]])
  let y = x.mat_mul(x).add(1.0)
  assert_eq(y.data(), [8, 11, 16, 23])
  // Operators work as well, but abort instead of raising errors.
  assert_eq((x * x - x).data(), [0, 2, 6, 12])
  // The derivative of the sum of x^3
  let df = @tf.grad(x => x.pow(3.0).sum())
  assert_eq(df(x).data(), [3, 12, 27, 48])
}
```

As in tfjs, memory is managed by hand: `tidy` frees all tensors created inside, except
for the result.

```mbt check
///|
test "readme: training" {
  let w = @tf.variable(@tf.zeros([2, 1]))
  let xs = @tf.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
  let ys = @tf.tensor([[2.0], [3.0], [5.0]])
  let optimizer = @tf.adam(learning_rate=0.1)
  for _ in 0..<200 {
    let loss = optimizer.minimize(() => {
      @tf.mean_squared_error(ys, xs.mat_mul(w.value()))
    })
    loss.dispose()
  }
  let rounded = @tf.tidy(() => w.value().round())
  assert_eq(rounded.data(), [2, 3])
  w.dispose()
}
```

## Layers

```mbt nocheck
let model = @layers.sequential(
  [
    @layers.conv2d(8, [3], activation=Relu),
    @layers.max_pooling2d(),
    @layers.flatten(),
    @layers.dense(10, activation=Softmax),
  ],
  input_shape=[28, 28, 1],
)
model.compile(
  optimizer=@tf.adam(),
  loss=[SparseCategoricalCrossentropy],
  metrics=[Accuracy],
)
let history = model.fit(images, labels, epochs=5, validation_split=0.1)
let probabilities = model.predict(new_images)
```

Graphs with several inputs, outputs or shared layers are built with `input`,
`Layer::apply`, `Layer::apply_all` and `model`. `Layer::new` defines new kinds of layers.
`Model::output_of` gives the output of a layer inside a model, to build a new model on a
part of a trained one. Run the complete example with

```
moon run examples/spiral --target js
```

`fit` computes everything before it returns. `fit_async` and `fit_dataset` let other tasks
run in between. All of them take class weights and callbacks such as `early_stopping`:

```mbt nocheck
///|
let rows = @data.csv(@data.file("houses.csv"), columns={
  "price": @data.column(label=true),
}).rows()

///|
let batches = rows.map(row => (row.xs(), row.ys())).shuffle(1000).batch(32)

///|
let history = model.fit_dataset(batches, epochs=20, callbacks=[
  @layers.early_stopping(monitor="loss", patience=3),
])
```

## Saving and loading

```mbt nocheck
model.save(@io.files("model/model.json"))
let same = @layers.load_model(@io.http("https://example.com/model/model.json"))
let converted = @graph.load_graph_model(@io.files("converted/model.json"))
let outputs = converted.predict([image])
```

The files are those of tfjs: `model.json` and binary weights. There are also
`local_storage`, `indexed_db`, `downloads`, `browser_files` and `memory`. `graph` runs
models made by the converter of tfjs, including control flow; operations it does not know
can be passed as `custom_ops`. The converter itself is a Python program and works as it is.
`Safetensors` reads the weights of models from Hugging Face.

## Language models

`Gpt2Writer` continues texts with a trained GPT-2. It remembers what it computed for
earlier tokens, so that a new one takes the same small amount of work wherever it is:

```mbt nocheck
let (weights, tokenizer) = @nlp.gpt2_from_artifacts(@io.http(url).load())
let writer = @nlp.Gpt2Writer::new(weights)
let mut next = @tf.tensor(tokenizer.encode("Once upon a time"), dtype=I32)
for _ in 0..<100 {
  next = @nlp.choose_token(writer.read(next))
}
```

Its weights are a `PackedMatrix` each, with integers of 4 or 8 bits and a scale for every
32 of them. `mat_mul_packed` multiplies with them as they are, on the CPU and in shaders on
the GPU. They never take more memory than that. `tools/gpt2` makes such files out of
published models. `discourage` and `discourage_phrases` keep small models from repeating
themselves.

## Backends

| Backend | Used for |
| --- | --- |
| `cpu` | JS and wasm-gc, and kernels that others do not have |
| `simd` | wasm and native, without further settings |
| `webgpu` | browsers, after it is registered |

```mbt nocheck
if @webgpu.WebGpuBackend::create() is Some(gpu) {
  @tf.register_backend("webgpu", gpu, priority=3)
}
```

With WebGPU, read results with `read_data`, `fit_async` and `evaluate_async`. `data()`
works too, but it has to stop the whole page until the GPU is done.
`WebGpuBackend::fallbacks` counts the kernels that ran on the CPU instead. Those are mostly
operations on complex numbers, sparse and ragged tensors, `unique`, `multinomial`,
`bincount` and non-maximum suppression. Among the layers, only `category_encoding`
needs one.

The WebGPU backend does not run element-wise operations, broadcasts, slices, transpositions
and the like right away. It remembers them until a result is needed, and then turns all of
them into a single shader. `a.mul(b).add(c).relu()` is one shader, and the intermediate
results take no memory. Matrix products and convolutions wait for what follows them, so
`x.conv2d(w).add(b).relu()` is one shader too. Nothing in a program has to change for this.

`WebGpuBackend::counters` tells how many shaders ran and how much memory is in use, and
`WebGpuBackend::profile` measures the time of every shader on the GPU. `@browser.draw` shows
a tensor on a canvas without reading it back, so that it can do this for every frame.

`examples/gpu` compares the CPU with the GPU and trains a small network on both.

## Demos

These pages need a browser with WebGPU:

- `examples/fluid`: a fluid to stir with the mouse. The simulation consists of tensor
  operations, and therefore has gradients. "Shape the smoke" uses them to find out how to
  push smoke so that it turns into letters.
- `examples/automaton`: cells that only see their neighbors learn to grow a picture
  together, and to repair it.
- `examples/writer`: a small GPT that learns to write MoonBit from the sources of this
  repository, and shows what it writes in the meantime.
- `examples/digits`: a convolutional network learns to read handwritten digits, and guesses
  what you draw. The page loads the MNIST database (11 MB) from Google's tutorials for
  TensorFlow.js. `moon run --release --target native examples/digits/generate.mbtx` makes
  simple digits to try it without; see there.
- `examples/llm`: DistilGPT-2, a small language model that others trained, continues your
  text. The first two commands below download it (354 MB) from
  [Hugging Face](https://huggingface.co/distilbert/distilgpt2) and convert it (73 MB). With
  `random` instead of `.repos/distilgpt2`, the second one makes up a model that writes
  nonsense, without a download.

```
moon run --release --target native tools/gpt2/download.mbtx -- .repos/distilgpt2
moon run --release --target native tools/gpt2 -- .repos/distilgpt2 examples/llm/model
moon build --release --target js examples/fluid examples/automaton examples/writer examples/digits examples/llm
moon run --release --target native tools/webgpu/serve.mbtx
```

Then open `http://localhost:8817/examples/`.

`moon run --release --target native tools/pages/build.mbtx` makes a website of the demos in
`_build/site`, which any server can host, in any directory. It needs the converted language
model. The workflow `.github/workflows/pages.yml` prepares that, too, and publishes the website
on GitHub Pages after every push to `main`. For this, choose "GitHub Actions" as the source
under Settings, Pages.

## Differences in the API

- Names are in snake case, and operations are methods where tfjs has both:
  `tf.matMul(a, b)` is `a.mat_mul(b)`.
- Operations check their arguments and raise `TfError`.
- Functions with an `_async` variant are synchronous without it, including `fit`.
- Kernels are values of the enum `Kernel` instead of names in a registry. Other backends
  implement the trait `Backend` in the package `kernel`, see `register_backend`.
- Seeded random numbers are the same as in tfjs. Without a seed, the GPU makes its own.
- `regex_replace` has the syntax of RE2 as in TensorFlow (`\1`), not that of JavaScript.
- Stopping training is the result of a callback, and `early_stopping` raises an error if
  its metric does not exist.

## What is not ported

- The WebGL backend and `tfjs-node`, whose places WebGPU and the native target take, and
  `tfjs-vis`, `tfjs-automl`, `tfjs-tflite` and `tfjs-tfdf`. Graph models with decision
  forests need `custom_ops`.
- Several threads: the CPU backends use one
- Uploading pictures to the GPU directly: `from_pixels` goes through the CPU
- `GPT2CausalLM` and its preprocessor, which are only stubs in tfjs, too
- `restoreBestWeights` and sample weights, which tfjs does not support either

## Different results

The port deliberately deviates from tfjs 4 where that has bugs. In the operations:

- Batches of matrices that broadcast on both sides (`[2,1,n,m]` and `[1,3,m,k]`) are
  multiplied completely.
- The gradient of nearest neighbor resizing is right for batches of more than one image.
- The gradient of average pooling counts only elements inside the image, like the
  pooling itself.
- Gradients exist for `prod`, dilated convolutions and all of `mirror_pad`, and
  gradients of gradients work for functions such as `exp`.
- `transform` handles all images of a batch.
- Centered RMSProp does not become NaN.
- Windows that do not fit into the image are an error instead of an empty result.
- Ragged operations accept strings, and rows of vectors.

In layers:

- Weight constraints are applied during training.
- The pointwise kernel of `separable_conv2d` layers uses its own initializer.
- Merging layers respect the masks of all inputs, and every output has its own mask.
- The `Softmax` layer uses the last axis by default, like Keras.
- `random_height` and `random_width` act only during training, and `center_crop` cuts out
  the center also if the sizes differ by one.
- `category_encoding` of a single example gives 0 and 1 for `MultiHot`, not counts.
- `einsum_dense` works with `...`.
- `TransformerDecoder` has its three normalizations and trainable weights, respects masks
  and is causal by default, like that of KerasNLP. In tfjs, two of them are the same, and
  its weights are neither trained nor saved.
- `fit_dataset` ends when the data does, instead of going through empty epochs.

In graph models:

- `MatrixBandPart` respects both limits, `BitwiseAnd` and the ragged operations work, and
  `EnsureShape` accepts unknown dimensions.
- NCHW strides, the axis of `OneHot`, the length of `RFFT`, and additional outputs of
  operations are respected.

In data pipelines and tokenizers:

- Quoted CSV values can contain doubled quotes.
- `shuffle` with `reshuffle_each_iteration=false` keeps the order.
- The tokenizer splits texts like GPT-2 and encodes them as UTF-8, so texts that are not
  in English get the right tokens, and `decode` gives back the original text.

A layer that is used both directly and inside `time_distributed` is stored twice, because
the format has no way to express that.

## Tests

```
moon test --target js        # or wasm, wasm-gc, native
```

`golden_test.mbt` files hold the results of 517 expressions, 156 uses of layers, 51 saved
models and 226 graphs, computed by the real tfjs. The usual tolerance is 1e-5, and 1e-4 on
the GPU. Not everything could be compared: where tfjs has a bug or cannot run a case, the
expected values come from the definition of the operation. The files of attention, einsum
and transformer layers follow Keras 2, but have not been tried with Keras.

After changing the cases, generate them from a clone of tfjs in `.repos/tfjs`:

```
git clone --depth 1 https://github.com/tensorflow/tfjs .repos/tfjs
npm install --no-save typescript
node tools/oracle/generate.cjs
moon fmt
```

`TYPESCRIPT=/path/to/typescript` uses an existing copy of the compiler instead.

The tests of `tf`, `layers`, `graph` and `nlp` also run on the GPU in a browser. The other
pages try storage and devices:

```
moon test --target js
moon build --release --target js tools/webgpu/storage tools/webgpu/devices examples/gpu
moon run --release --target native tools/webgpu/serve.mbtx
```

- `http://localhost:8817/`: the tests with WebGPU, `?filter=name` or `?package=layers`
  selects some
- `/tools/webgpu/storage.html`: local storage and IndexedDB
- `/tools/webgpu/devices.html`: canvas, files, webcam and microphone, with `?gpu` on WebGPU
- `/examples/gpu/index.html`: the comparison of CPU and GPU

`fusion_test.mbt` runs random programs on the GPU and on the CPU, and expects the same
results.

`tools/oracle/check_saved.cjs` loads models saved by the port with tfjs.

## Performance

Milliseconds on one Mac with an Apple GPU, from `examples/benchmark` with `--release`:

| | JS | wasm-gc | wasm, SIMD | native, SIMD |
| --- | --- | --- | --- | --- |
| `mat_mul`, 256×256 | 4.7 | 4.7 | 0.7 | 0.5 |
| `conv2d`, 8×64×64×16 to 32 channels | 106 | 76 | 8.7 | 5.7 |
| its gradients | 380 | 224 | 29.5 | 19 |
| `max_pool` | 4.3 | 2.0 | 0.4 | 0.2 |
| `add`, 1M elements | 3.5 | 2.9 | 0.3 | 0.2 |
| `exp` | 5.7 | 7.9 | 0.7 | 0.5 |
| `softmax` | 8 | 8.6 | 1.7 | 1.0 |
| 1000 additions of 1000 elements | 3.7 | 1.6 | 2.1 | 0.8 |

And in a browser, from `examples/gpu`, including the time until results can be read:

| | JS | WebGPU |
| --- | --- | --- |
| `mat_mul`, 512×512 | 40 | 0.20 |
| `conv2d` | 115 | 0.26 |
| its gradients | 449 | 1.1 |
| `softmax`, 1M elements | 10 | 0.20 |
| training a small convolutional network | 3150 | 66 |

New shaders have to be compiled first: the training took 216 ms on the first visit.

### Compared with tfjs

The same work with the WebGPU backend of tfjs, from `tools/compare`:

| | tfjs | tf.mbt | faster by |
| --- | --- | --- | --- |
| `matMul`, 512×512 | 0.24 | 0.20 | 1.2× |
| `conv2d`, 8×64×64×16 to 32 channels | 0.52 | 0.26 | 2.0× |
| its gradient | 8.0 | 0.74 | 11× |
| `depthwiseConv2d`, 4×256×256×32 | 4.0 | 0.88 | 4.5× |
| `maxPool` 2×2, 4×256×256×32 | 1.1 | 0.46 | 2.5× |
| its gradient | 6.5 | 2.0 | 3.2× |
| `avgPool` 3×3, 4×256×256×32 | 4.6 | 1.6 | 2.8× |
| its gradient | 14 | 7.7 | 1.9× |
| `add`, 1M elements | 0.40 | 0.08 | 5.0× |
| `softmax`, 1M elements | 0.40 | 0.20 | 2.0× |
| `transpose`, 1M elements | 0.42 | 0.22 | 1.9× |
| 8 element-wise operations, 1M elements | 0.76 | 0.10 | 7.6× |
| training a small convolutional network, 4 epochs | 95 | 31 | 3.1× |
| one step of the fluid, 256×256 | 2.7 | 0.59 | 4.5× |
| one step of the fluid, 1024×1024 | 46 | 11 | 4.3× |
| gradients of the fluid through 16 steps, 96×96 | 54 | 17 | 3.1× |
| one training step of the GPT with 1.8M weights | 254 | 46 | 5.5× |
| MobileNet v2, from loading to the first result | 54 | 49 | 1.1× |
| MobileNet v2, one picture | 1.9 | 1.3 | 1.5× |
| MobileNet v2, 32 pictures | 47 | 17 | 2.7× |

These are milliseconds again, and medians. Single operations include the sum of their
result, which makes sure that they really run. Most of the difference in the larger
programs comes from running several operations as one shader. This is one computer and one
browser, and the WebGL and wasm backends of tfjs were not measured. Loading is from the
same computer, after the browser has compiled the shaders once.

MobileNet v2 is a model that Google trained. Both libraries find the same three most
likely classes in five photos. Where both get the same pixels from the browser, the scores
of all 1001 classes agree to 0.001. For two photos, the browser rounds some pixels
differently for tfjs, and the scores differ by up to 0.04, with the highest near 10.

To repeat it, with tfjs and TypeScript as described under [Tests](#tests), open
`/tools/compare/index.html` after the following. Without the model, which takes 14 MB, the
page leaves out that part.

```
mkdir .repos/mobilenet_v2_1.0_224
cd .repos/mobilenet_v2_1.0_224
curl --remote-name-all "https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224/{model.json,group1-shard[1-4]of4}"
cd ../..
node tools/compare/build.cjs
moon run --release --target native tools/webgpu/serve.mbtx
```

### The demos

Before and after element-wise operations were fused, matrix products were split and
widened, random numbers and pictures stayed on the GPU, free memory was reused better, and
products were joined with what follows them:

| | before | after |
| --- | --- | --- |
| training the automaton through 24 steps | 63 ms, 1039 shaders, 438 MB | 12 ms, 563 shaders, 435 MB |
| one training step of the GPT with 1.8M weights | 98 ms, 1746 shaders, 1947 MB | 47 ms, 481 shaders, 1072 MB |
| 20 steps of the fluid, 256×256 | 44 ms, 8803 shaders, 144 MB | 12 ms, 1583 shaders, 40 MB |
| one step of the fluid, 1024×1024 | 62 ms, 443 shaders, 2307 MB | 11 ms, 82 shaders, 600 MB |
| gradients of the fluid through 16 steps, 96×96 | 32 ms, 7549 shaders, 349 MB | 18 ms, 1981 shaders, 134 MB |

These are medians, and the most memory that was in use. Writing one letter with the GPT
takes 2 ms as before: such short jobs mostly consist of waiting for the result. Open the
pages with `?measure=24`, `?measure=1` or `?measure=256&steps=16` to repeat this.

One token of DistilGPT-2, which has 82 million weights, and the most memory that was in use.
Before, the network went through the whole text again for each token:

| Tokens before it | before | remembering, 32 bits | remembering, 4 and 8 bits |
| --- | --- | --- | --- |
| 128 | 14 ms, 375 MB | 5.4 ms, 579 MB | 4.0 ms, 299 MB |
| 512 | 29 ms, 472 MB | 5.4 ms, 579 MB | 3.9 ms, 299 MB |
| 1000 | 65 ms, 731 MB | 5.2 ms, 728 MB | 4.5 ms, 448 MB |

The memory includes reading the text before it at once, which takes 10, 35 and 68 ms. The
page writes about 300 tokens per second, because it starts with the next token before it
knows the last one.

What fewer bits do to DistilGPT-2, on 999 tokens of English text. `tools/gpt2` takes 4 bits
for the layers and 8 for the table of tokens, unless told otherwise:

| Bits of layers and tokens | Weights | Loss | Same likeliest token |
| --- | --- | --- | --- |
| 32 and 32 | 328 MB | 2.87 | 100 % |
| 8 and 8 | 95 MB | 2.88 | 96 % |
| 4 and 8 | 73 MB | 2.94 | 83 % |
| 4 and 4 | 54 MB | 3.66 | 55 % |

## License

Apache 2.0, like TensorFlow.js.
