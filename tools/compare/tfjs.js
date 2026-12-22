// The side of tfjs in the comparison, see index.html. main.mbt does the same with this
// library: change both together.

const parameter = (name) => new URLSearchParams(location.search).get(name) ?? '';
const only = parameter('only');

// Prints the median of several runs of `f`, in milliseconds. `f` does something `per` times
// and has to wait for the result.
const measure = async (name, runs, per, f) => {
  if (!name.includes(only)) return;
  // Compile shaders and fill the pool of buffers first.
  for (let i = 0; i < 3; i++) await f();
  const times = [];
  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    await f();
    times.push((performance.now() - start) / per);
  }
  times.sort((a, b) => a - b);
  console.log(`time|${name}|${times[runs >> 1]}`);
};

const read = async (x) => {
  const value = (await x.data())[0];
  x.dispose();
  return value;
};

// The gradient of the sum of `f` with respect to the last of `xs`.
const slope = (xs, f) => tf.valueAndGrads((...xs) => f(...xs).sum())(xs).grads.at(-1);

const operations = async () => {
  const random = (shape, seed) => tf.randomUniform(shape, 0, 1, 'float32', seed);
  const a = random([512, 512], 1), b = random([512, 512], 2);
  const images = random([8, 64, 64, 16], 1), filter = random([3, 3, 16, 32], 2);
  const big = random([1000, 1000], 1), wide = random([4, 256, 256, 32], 4);
  const depthwise = random([3, 3, 32, 1], 5);
  const cases = {
    'matMul, 512×512': () => a.matMul(b),
    'conv2d, 8×64×64×16 to 32 channels': () => images.conv2d(filter, 1, 'same'),
    'conv2d, its gradient': () => slope([images, filter], (x, f) => x.conv2d(f, 1, 'same')),
    'depthwiseConv2d, 4×256×256×32': () => wide.depthwiseConv2d(depthwise, 1, 'same'),
    'maxPool 2×2, 4×256×256×32': () => wide.maxPool(2, 2, 'valid'),
    'maxPool 2×2, its gradient': () => slope([wide], (x) => x.maxPool(2, 2, 'valid')),
    'avgPool 3×3, 4×256×256×32': () => wide.avgPool(3, 1, 'same'),
    'avgPool 3×3, its gradient': () => slope([wide], (x) => x.avgPool(3, 1, 'same')),
    'add, 1M elements': () => big.add(big),
    'softmax, 1M elements': () => big.softmax(),
    'transpose, 1M elements': () => big.transpose(),
    '8 element-wise operations, 1M elements': () =>
      big.mul(2).add(1).tanh().square().sub(big).mul(0.5).exp().add(big),
  };
  for (const [name, f] of Object.entries(cases)) {
    // The sums need every result, so that no work can be left out.
    await measure(name, 41, 5, () => read(tf.tidy(() => {
      let sum = f().sum();
      for (let i = 1; i < 5; i++) sum = sum.add(f().sum());
      return sum;
    })));
  }
};

// Learns to tell horizontal from vertical stripes.
const network = async () => {
  const n = 512;
  const rows = tf.range(0, 16).reshape([1, 16, 1, 1]), cols = tf.range(0, 16).reshape([1, 1, 16, 1]);
  const label = tf.range(0, n).mod(2), pick = label.reshape([n, 1, 1, 1]);
  const stripes = rows.mul(pick).add(cols.mul(tf.scalar(1).sub(pick)));
  const x = stripes.mul(1.5).sin().add(tf.randomUniform([n, 16, 16, 1], -1, 1, 'float32', 3));
  const y = label.reshape([n, 1]);
  const layers = tfl.layers;
  const model = tfl.sequential({
    layers: [
      layers.conv2d({ inputShape: [16, 16, 1], filters: 16, kernelSize: 3, activation: 'relu', padding: 'same' }),
      layers.maxPooling2d({ poolSize: 2 }),
      layers.conv2d({ filters: 32, kernelSize: 3, activation: 'relu', padding: 'same' }),
      layers.maxPooling2d({ poolSize: 2 }),
      layers.flatten(),
      layers.dense({ units: 2, activation: 'softmax' }),
    ],
  });
  model.compile({
    optimizer: tf.train.adam(0.003), loss: 'sparseCategoricalCrossentropy', metrics: ['accuracy'],
  });
  await measure('training a small convolutional network, 4 epochs', 15, 1, () =>
    model.fit(x, y, { epochs: 4, batchSize: 64, yieldEvery: 'never' }));
};

// Like examples/fluid/solver/grid.mbt
class Grid {
  constructor(side) {
    this.side = side;
    [this.places, this.inside] = tf.tidy(() => {
      const at = tf.range(0, side);
      return [
        tf.stack(tf.meshgrid(at, at), 2),
        tf.ones([side - 2, side - 2, 1]).pad([[1, 1], [1, 1], [0, 0]]),
      ];
    });
  }

  neighbors(x) {
    const n = this.side, size = [n, n, x.shape[2]], padded = x.pad([[1, 1], [1, 1], [0, 0]]);
    return [[1, 0, 0], [1, 2, 0], [0, 1, 0], [2, 1, 0]].map((at) => padded.slice(at, size));
  }

  advect(x, velocity) {
    const n = this.side;
    const from = this.places.sub(velocity).clipByValue(0, n - 1.001);
    const corner = from.floor(), part = from.sub(corner);
    // tfjs cannot differentiate through indices, so they are computed without gradients.
    const { state } = tf.engine(), depth = state.gradientDepth;
    state.gradientDepth = 0;
    const index = corner.mul(tf.tensor1d([1, n])).sum([2]).cast('int32').flatten();
    const places = [0, 1, n, n + 1].map((offset) => index.add(tf.scalar(offset, 'int32')));
    state.gradientDepth = depth;
    const cells = x.reshape([n * n, x.shape[2]]);
    const at = places.map((place) => cells.gather(place).reshape(x.shape));
    const right = channel(part, 0), down = channel(part, 1);
    const mix = (a, b, t) => a.add(b.sub(a).mul(t));
    return mix(mix(at[0], at[1], right), mix(at[2], at[3], right), down);
  }

  project(velocity, pressure, iterations) {
    let [left, right, up, down] = this.neighbors(velocity);
    const inflow = channel(right.sub(left), 0).add(channel(down.sub(up), 1)).mul(0.5);
    for (let i = 0; i < iterations; i++) {
      [left, right, up, down] = this.neighbors(pressure);
      pressure = left.add(right).add(up).add(down).sub(inflow).mul(0.25);
    }
    [left, right, up, down] = this.neighbors(pressure);
    const slope = tf.concat([right.sub(left), down.sub(up)], 2).mul(0.5);
    return [velocity.sub(slope).mul(this.inside), pressure];
  }

  swirl(velocity, strength) {
    let [left, right, up, down] = this.neighbors(velocity);
    const curl = channel(right.sub(left), 1).sub(channel(down.sub(up), 0)).mul(0.5);
    [left, right, up, down] = this.neighbors(curl.abs());
    const dx = right.sub(left), dy = down.sub(up);
    const length = dx.square().add(dy.square()).add(1e-5).sqrt();
    const force = curl.div(length).mul(strength);
    return velocity.add(tf.concat([dy.mul(force), dx.mul(force).neg()], 2));
  }

  spot(x, y, radius, value) {
    const n = this.side;
    const distance = this.places.sub(tf.tensor1d([x * n, y * n])).div(radius * n).square().sum([2], true);
    return distance.neg().exp().mul(tf.tensor1d(value));
  }
}
const channel = (x, i) => x.slice([0, 0, i], [-1, -1, 1]);

// Like examples/fluid/solver/fluid.mbt
const wanderers = (time) => [0, 1].map((i) => {
  const t = time * 0.9 + i * 2.4;
  const place = (t) => [0.5 + 0.3 * Math.sin(t * 1.3), 0.5 + 0.3 * Math.sin(t * 1.9 + 1)];
  const [x, y] = place(t), [x1, y1] = place(t + 0.016);
  const color = [0, 1, 2].map((c) => 0.25 + 0.25 * Math.cos(2 * Math.PI * (time * 0.07 + i / 2 + c / 3)));
  return { x, y, dx: x1 - x, dy: y1 - y, color };
});

const fluid = async (side, steps, runs) => {
  const grid = new Grid(side);
  let state = [tf.zeros([side, side, 2]), tf.zeros([side, side, 1]), tf.zeros([side, side, 3])];
  const step = () => {
    const next = tf.tidy(() => {
      let velocity = grid.swirl(state[0], 0.2), dye = state[2], pressure;
      for (const push of wanderers(1)) {
        velocity = velocity.add(grid.spot(push.x, push.y, 0.04, [push.dx * side, push.dy * side]));
        dye = dye.add(grid.spot(push.x, push.y, 0.04, push.color));
      }
      [velocity, pressure] = grid.project(velocity, state[1], 30);
      return [grid.advect(velocity, velocity).mul(0.999), pressure, grid.advect(dye, velocity).mul(0.995)];
    });
    tf.dispose(state);
    state = next;
  };
  await measure(`one step of the fluid, ${side}×${side}`, runs, steps, () => {
    for (let i = 0; i < steps; i++) step();
    return read(tf.tidy(() => state[2].sum()));
  });
  tf.dispose([state, grid.places, grid.inside]);
};

// Looks for the flow that turns a disk into a square.
const search = async () => {
  const side = 96, grid = new Grid(side);
  const target = tf.tidy(() => grid.places.sub(side / 2).abs().max(2, true).less(side / 5).cast('float32'));
  const radius = Math.sqrt((await target.sum().data())[0] / Math.PI);
  const smoke = tf.tidy(() =>
    grid.places.sub(side / 2).square().sum([2], true).sqrt().sub(radius).mul(-1).sigmoid());
  const start = tf.variable(tf.zeros([side, side, 2])), optimizer = tf.train.adam(0.05);
  const run = () => {
    let [velocity, pressure] = grid.project(start, tf.zeros([side, side, 1]), 24), moved = smoke;
    for (let i = 0; i < 16; i++) {
      moved = grid.advect(moved, velocity);
      [velocity, pressure] = grid.project(grid.advect(velocity, velocity), pressure, 12);
    }
    return moved;
  };
  await measure('gradients of the fluid through 16 steps, 96×96', 21, 1, () =>
    read(optimizer.minimize(() => run().squaredDifference(target).mean(), true, [start])));
  tf.dispose([target, smoke, start, grid.places, grid.inside]);
};

// Like examples/writer/model/writer.mbt, with the backbone of GPT-2 written out
const writer = async () => {
  const FEATURES = 192, HEADS = 6, CONTEXT = 128, BATCH = 32, LAYERS = 4;
  const text = async (name) => (await fetch('/' + name)).text();
  const list = (await text('examples/writer/model/writer.mbt')).match(/let sources[^=]*= \[([^\]]*)\]/)[1];
  const names = [...list.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  const all = [...(await Promise.all(names.map(text))).join('\n')];
  const codes = new Map([...new Set(all)].map((letter, i) => [letter, i]));
  const letters = tf.tensor1d(all.map((letter) => codes.get(letter)), 'int32');

  const weights = [];
  const weight = (x) => { const w = tf.variable(x); weights.push(w); return w; };
  const dense = (from, to) => [weight(tf.randomNormal([from, to], 0, 0.02)), weight(tf.zeros([to]))];
  const scale = () => [weight(tf.ones([FEATURES])), weight(tf.zeros([FEATURES]))];
  const embedding = weight(tf.randomNormal([codes.size, FEATURES], 0, 0.01));
  const positions = weight(tf.randomNormal([CONTEXT, FEATURES], 0, 0.02));
  const blocks = Array.from({ length: LAYERS }, () => ({
    norm1: scale(), heads: [0, 1, 2].map(() => dense(FEATURES, FEATURES)), out: dense(FEATURES, FEATURES),
    norm2: scale(), wide: dense(FEATURES, 4 * FEATURES), narrow: dense(4 * FEATURES, FEATURES),
  }));
  const last = scale();

  const apply = (x, [kernel, bias]) => x.matMul(kernel).add(bias);
  const normalize = (x, [gamma, beta]) => {
    const { mean, variance } = tf.moments(x, -1, true);
    return x.sub(mean).div(variance.add(1e-5).sqrt()).mul(gamma).add(beta);
  };
  const gelu = (x) =>
    x.mul(0.5).mul(x.add(x.pow(3).mul(0.044715)).mul(Math.sqrt(2 / Math.PI)).tanh().add(1));
  const later = tf.tidy(() => tf.scalar(1).sub(tf.linalg.bandPart(tf.ones([CONTEXT, CONTEXT]), -1, 0)).mul(-1e9));
  const scores = (texts) => {
    const flat = [BATCH * CONTEXT, FEATURES], full = [BATCH, CONTEXT, FEATURES];
    let x = embedding.gather(texts.flatten()).reshape(full).add(positions);
    for (const { norm1, heads, out, norm2, wide, narrow } of blocks) {
      const y = normalize(x, norm1).reshape(flat);
      const [query, key, value] = heads.map((w) =>
        apply(y, w).reshape([BATCH, CONTEXT, HEADS, FEATURES / HEADS]).transpose([0, 2, 1, 3]));
      const attention = query.matMul(key, false, true).mul(1 / Math.sqrt(FEATURES / HEADS)).add(later).softmax();
      const seen = attention.matMul(value).transpose([0, 2, 1, 3]).reshape(flat);
      x = x.add(apply(seen, out).reshape(full));
      x = x.add(apply(gelu(apply(normalize(x, norm2).reshape(flat), wide)), narrow).reshape(full));
    }
    return normalize(x, last).reshape(flat).matMul(embedding, false, true);
  };
  const optimizer = tf.train.adam(0.001, 0.9, 0.99);
  await measure('one training step of the GPT with 1.8M weights', 41, 1, () => read(tf.tidy(() => {
    const starts = Array.from({ length: BATCH }, () => Math.floor(Math.random() * (all.length - CONTEXT - 1)));
    const places = tf.tensor2d(starts, [BATCH, 1], 'int32').add(tf.range(0, CONTEXT, 1, 'int32'));
    const texts = letters.gather(places), next = letters.gather(places.add(tf.scalar(1, 'int32'))).flatten();
    return optimizer.minimize(
      () => scores(texts).logSoftmax().gather(next.expandDims(1), 1, 1).mean().neg(), true, weights);
  })));
};

// Classifies pictures with MobileNet v2, which was trained by Google.
const mobilenet = async () => {
  if (!parameter('model') || !'MobileNet v2'.includes(only)) return;
  const picture = (name) => tf.browser.fromPixels(document.getElementById(name))
    .resizeBilinear([224, 224]).div(255).expandDims();
  const start = performance.now();
  const model = await tfc.loadGraphModel(parameter('model'));
  for (const [i, name] of parameter('pictures').split(',').entries()) {
    const scores = tf.tidy(() => model.predict(picture(name)));
    const values = await scores.data();
    scores.dispose();
    if (i === 0) {
      console.log(`time|MobileNet v2, loading and first picture|${performance.now() - start}`);
    }
    console.log(`values|${name}|${values.join(',')}`);
  }
  const one = tf.tidy(() => picture('cat')), many = one.tile([32, 1, 1, 1]);
  const classify = (x) => read(tf.tidy(() => model.predict(x).sum()));
  await measure('MobileNet v2, one picture', 41, 1, () => classify(one));
  await measure('MobileNet v2, 32 pictures', 15, 1, () => classify(many));
  tf.dispose([one, many]);
  model.dispose();
};

(async () => {
  await tf.setBackend(parameter('backend') || 'webgpu');
  await tf.ready();
  await operations();
  await network();
  await fluid(256, 20, 15);
  await fluid(1024, 5, 11);
  await search();
  await writer();
  await mobilenet();
  console.log('Finished');
})();
