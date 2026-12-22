// Builds graphs the way tensorflowjs_converter writes them.
const types = { float32: 'DT_FLOAT', int32: 'DT_INT32', bool: 'DT_BOOL', string: 'DT_STRING', complex64: 'DT_COMPLEX64' };
const base64 = (s) => Buffer.from(s).toString('base64');

class Attr { constructor(value) { this.value = value; } }
const F = (x) => new Attr(Array.isArray(x) ? { list: { f: x } } : { f: x });
const T = (dtype) => new Attr({ type: types[dtype] || dtype });
const S = (shape) => new Attr({ shape: shape ? { dim: shape.map((d) => ({ size: String(d) })) } : { unknownRank: true } });
const Fn = (name) => new Attr({ func: { name } });
const attr = (v) => {
  if (v instanceof Attr) return v.value;
  if (typeof v === 'number') return { i: String(v) };
  if (typeof v === 'boolean') return { b: v };
  if (typeof v === 'string') return { s: base64(v) };
  if (!v.length) return { list: {} };
  return { list: typeof v[0] === 'string' ? { s: v.map(base64) } : { i: v.map(String) } };
};

class Builder {
  constructor() {
    this.nodes = [];
    this.weights = [];
    this.feeds = {};
    this.functions = [];
    this.extra = {};
  }
  op(op, inputs = [], attrs = {}, name = `${op}_${this.nodes.length}`) {
    const node = { name, op, input: inputs, attr: {} };
    for (const [k, v] of Object.entries(attrs)) node.attr[k] = attr(v);
    this.nodes.push(node);
    return name;
  }
  // An input of the model, with its value.
  input(x, name = `x${Object.keys(this.feeds).length}`) {
    this.feeds[name] = x;
    return this.op('Placeholder', [], { dtype: T(x.dtype), shape: S(x.shape) }, name);
  }
  weight(x, name = `w${this.weights.length}`, controls = []) {
    this.weights.push({ name, tensor: x });
    return this.op('Const', controls, { dtype: T(x.dtype) }, name);
  }
  // `f` gets a builder and the names of the arguments, and returns those of the results.
  func(name, args, f) {
    const b = new Builder();
    b.weights = this.weights;
    const names = args.map((_, i) => `arg${i}`);
    const results = f(b, ...names);
    this.functions.push({
      signature: {
        name,
        inputArg: args.map((dtype, i) => ({ name: names[i], type: types[dtype] || dtype })),
        outputArg: results.map((_, i) => ({ name: `result${i}`, type: 'DT_FLOAT' })),
      },
      nodeDef: b.nodes,
      ret: Object.fromEntries(results.map((r, i) => [`result${i}`, r])),
    });
    return Fn(name);
  }
  async artifacts(tf) {
    const { data, specs } = await tf.io.encodeWeights(this.weights);
    const topology = { node: this.nodes, versions: { producer: 1395 } };
    if (this.functions.length) topology.library = { function: this.functions };
    return { format: 'graph-model', modelTopology: topology, weightData: data, weightSpecs: specs, ...this.extra };
  }
}
module.exports = { Builder, F, T, S, Fn, types };
