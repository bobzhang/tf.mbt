// Graphs to run with tfjs and this port: [name, builder => names of the outputs, options].
//   async      tfjs can only run it with `executeAsync`
//   tolerance  where the default of 3e-6 is too strict
const { F, T, S } = require('./graph_builder.cjs');

module.exports = (tf, u, p, i) => {
  const cases = [];
  const add = (name, build, options = {}) => cases.push([name, build, options]);
  const ints = (values, shape) => tf.tensor(values, shape || [values.length], 'int32');
  const n = (value, dtype = 'int32') => tf.scalar(value, dtype);
  // A graph with a single node. The first inputs are placeholders, and those in `c` constants.
  const single = (op, xs, c = [], attrs = {}, { outputs = 1, name = '', ...options } = {}) =>
    add(op + (name && ` ${name}`), (b) => {
      const y = b.op(op, [...xs.map((x) => b.input(x)), ...c.map((x) => b.weight(x))], attrs);
      return Array.from({ length: outputs }, (_, k) => (k ? `${y}:${k}` : y));
    }, options);

  for (const op of ['Add', 'AddV2', 'BiasAdd', 'Sub', 'RealDiv', 'Div', 'Mul', 'Maximum', 'Minimum', 'SquaredDifference', 'Atan2'])
    single(op, [u([2, 3], 1), u([3], 2)]);
  single('FloorDiv', [u([2, 3], 1), p([3], 2)]);
  single('Mod', [u([2, 3], 1), p([3], 2)]);
  single('FloorMod', [i([2, 3], 9, 1), tf.add(i([3], 4, 2), 1)]);
  single('Pow', [p([2, 3], 1), u([3], 2)]);
  single('DivNoNan', [u([2, 3], 1), tf.tensor1d([1, 0, 2])]);
  single('AddN', [u([2, 3], 1), u([2, 3], 2), u([2, 3], 3)], [], { N: 3 });
  for (const op of ['Equal', 'NotEqual', 'Greater', 'GreaterEqual', 'Less', 'LessEqual'])
    single(op, [i([2, 3], 3, 1), i([3], 3, 2)]);
  const flags = (shape, seed) => i(shape, 2, seed).cast('bool');
  single('LogicalAnd', [flags([2, 3], 1), flags([2, 3], 2)]);
  single('LogicalOr', [flags([2, 3], 1), flags([2, 3], 2)]);
  single('LogicalNot', [flags([2, 3], 1)]);
  single('Select', [flags([2, 3], 1), u([2, 3], 2), u([2, 3], 3)]);
  single('SelectV2', [flags([2, 1], 1), u([2, 3], 2), u([3], 3)]);
  for (const op of ['Abs', 'Asinh', 'Atan', 'Ceil', 'Cos', 'Cosh', 'Elu', 'Erf', 'Exp', 'Expm1', 'Floor', 'IsFinite', 'IsInf', 'IsNan', 'LeakyRelu', 'Neg', 'Relu', 'Relu6', 'Round', 'Selu', 'Sigmoid', 'Sign', 'Sin', 'Sinh', 'Softplus', 'Square', 'Tan', 'Tanh', 'Softmax', 'LogSoftmax', 'OnesLike', 'ZerosLike', 'Identity', 'StopGradient', 'Snapshot', 'FakeQuantWithMinMaxVars', 'Shape', 'Size', 'Rank'])
    single(op, [u([2, 3], 1)]);
  for (const op of ['Log', 'Log1p', 'Sqrt', 'Rsqrt', 'Reciprocal']) single(op, [p([2, 3], 1)]);
  for (const op of ['Acos', 'Asin', 'Atanh']) single(op, [u([2, 3], 1).mul(0.4)]);
  single('Acosh', [p([2, 3], 1).add(1)]);
  single('LeakyRelu', [u([2, 3], 1)], [], { alpha: F(0.3) }, { name: 'alpha' });
  single('Prelu', [u([2, 3], 1)], [u([3], 2)]);
  single('ClipByValue', [u([2, 3], 1)], [tf.scalar(-0.5), tf.scalar(0.7)]);
  add('complex numbers', (b) => {
    const z = b.op('Complex', [b.input(u([2, 4], 1)), b.input(u([2, 4], 2))]);
    const [f, inverse] = [b.op('FFT', [z]), b.op('IFFT', [z])];
    return [b.op('ComplexAbs', [z]), ...[f, inverse].flatMap((x) => [b.op('Real', [x]), b.op('Imag', [x])])];
  }, { tolerance: 1e-5 });
  add('real Fourier transforms', (b) => {
    const f = b.op('RFFT', [b.input(u([2, 8], 1)), b.weight(ints([8]))]);
    return [b.op('Real', [f]), b.op('Imag', [f]), b.op('IRFFT', [f, b.weight(ints([8]))])];
  }, { tolerance: 1e-5 });

  // Creating tensors
  single('Fill', [], [ints([2, 3]), tf.scalar(1.5)], { T: T('float32') });
  single('Fill', [], [ints([2]), n(7)], { T: T('int32') }, { name: 'integers' });
  single('LinSpace', [], [tf.scalar(1), tf.scalar(2), n(5)]);
  single('OneHot', [ints([0, 2, 5, -1])], [n(3), tf.scalar(2), tf.scalar(-1)], { T: T('float32'), axis: -1 });
  single('Ones', [], [ints([2, 3])], { T: T('int32') });
  single('Zeros', [], [ints([2, 3])], { T: T('float32') });
  single('Range', [], [n(1), n(9), n(3)], { Tidx: T('int32') });
  single('Range', [], [tf.scalar(1), tf.scalar(2), tf.scalar(0.3)], { Tidx: T('float32') }, { name: 'floats' });

  // Reductions
  for (const op of ['Max', 'Mean', 'Min', 'Sum', 'Prod', 'EuclideanNorm']) {
    single(op, [u([2, 3, 2], 1)], [ints([1])], { keep_dims: true });
    single(op, [u([2, 3, 2], 1)], [ints([0, -1])], {}, { name: 'two axes' });
  }
  single('Sum', [u([2, 3], 1)], [ints([])], {}, { name: 'no axes' });
  single('All', [flags([3, 3], 1)], [ints([1])], { keep_dims: false });
  single('Any', [flags([3, 3], 2)], [ints([0])], { keep_dims: true });
  single('ArgMax', [u([2, 4], 1)], [n(1)]);
  single('ArgMin', [u([2, 4], 1)], [n(0)]);
  single('Cumsum', [u([2, 4], 1)], [n(1)], { exclusive: true, reverse: true });
  single('Cumprod', [u([2, 4], 1)], [n(0)], { exclusive: false, reverse: false });
  single('Bincount', [ints([1, 2, 1, 5])], [n(6), tf.tensor1d([])]);
  single('DenseBincount', [i([2, 5], 4, 1)], [n(4), u([2, 5], 2)]);
  single('DenseBincount', [i([2, 5], 4, 1)], [n(4), tf.tensor1d([])], { binary_output: true }, { name: 'binary' });

  // Matrices
  single('MatMul', [u([2, 3], 1), u([4, 3], 2)], [], { transpose_a: false, transpose_b: true });
  single('BatchMatMul', [u([2, 3, 4], 1), u([2, 3, 2], 2)], [], { adj_x: true, adj_y: false });
  single('BatchMatMulV2', [u([3, 4], 1), u([2, 5, 4], 2)], [], { adj_y: true });
  single('_FusedMatMul', [u([2, 3], 1)], [u([3, 4], 2), u([4], 3)], { num_args: 1, fused_ops: ['BiasAdd', 'Relu'] });
  single('_FusedMatMul', [u([2, 3], 1)], [u([3, 4], 2), u([4], 3), u([4], 4)], { num_args: 2, fused_ops: ['BiasAdd', 'Prelu'] }, { name: 'prelu' });
  single('_FusedMatMul', [u([2, 3], 1)], [u([4, 3], 2), u([4], 3)], { num_args: 1, fused_ops: ['BiasAdd', 'LeakyRelu'], leakyrelu_alpha: F(0.5), transpose_b: true }, { name: 'leaky relu' });
  single('Transpose', [u([2, 3, 4], 1)], [ints([2, 0, 1])]);
  single('Einsum', [u([2, 3], 1), u([3, 4], 2)], [], { equation: 'ij,jk->ki', N: 2 });
  single('MatrixBandPart', [u([4, 4], 1)], [n(1), n(1)]);

  // Neural networks
  const nhwc = { strides: [1, 1, 1, 1], padding: 'SAME', data_format: 'NHWC', dilations: [1, 1, 1, 1] };
  single('Conv1D', [u([2, 7, 3], 1)], [u([3, 3, 2], 2)], { stride: 2, padding: 'VALID', data_format: 'NWC', dilation: 1 });
  single('Conv2D', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 3], 2)], { ...nhwc, strides: [1, 2, 2, 1] });
  single('Conv2D', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 3], 2)], { ...nhwc, padding: 'EXPLICIT', explicit_paddings: [0, 0, 1, 2, 0, 1, 0, 0] }, { name: 'explicit padding' });
  single('Conv2D', [u([1, 5, 5, 2], 1)], [u([2, 2, 2, 3], 2)], { ...nhwc, padding: 'VALID', dilations: [1, 2, 2, 1] }, { name: 'dilated' });
  single('_FusedConv2D', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 3], 2), u([3], 3)], { ...nhwc, num_args: 1, fused_ops: ['BiasAdd', 'Relu6'] });
  single('_FusedConv2D', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 3], 2), u([3], 3), u([3], 4)], { ...nhwc, num_args: 2, fused_ops: ['BiasAdd', 'Prelu'] }, { name: 'prelu' });
  single('_FusedConv2D', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 3], 2), u([3], 3)], { ...nhwc, num_args: 1, fused_ops: ['BiasAdd'] }, { name: 'bias' });
  single('DepthwiseConv2dNative', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 2], 2)], nhwc);
  single('FusedDepthwiseConv2dNative', [u([1, 5, 5, 2], 1)], [u([3, 3, 2, 2], 2), u([4], 3)], { ...nhwc, num_args: 1, fused_ops: ['BiasAdd', 'Elu'] });
  add('Conv2DBackpropInput', (b) => [b.op('Conv2DBackpropInput', [b.weight(ints([1, 8, 8, 2])), b.weight(u([3, 3, 2, 3], 2)), b.input(u([1, 4, 4, 3], 1))], { ...nhwc, strides: [1, 2, 2, 1] })]);
  single('Conv3D', [u([1, 4, 4, 4, 2], 1)], [u([2, 2, 2, 2, 3], 2)], { strides: [1, 2, 2, 2, 1], padding: 'VALID', data_format: 'NDHWC', dilations: [1, 1, 1, 1, 1] });
  const pool = { ksize: [1, 2, 3, 1], strides: [1, 2, 1, 1], padding: 'SAME', data_format: 'NHWC' };
  single('AvgPool', [u([1, 5, 5, 2], 1)], [], pool);
  single('MaxPool', [u([1, 5, 5, 2], 1)], [], pool);
  single('MaxPoolWithArgmax', [u([2, 4, 4, 2], 1)], [], { ...pool, include_batch_in_index: true }, { outputs: 2 });
  const pool3d = { ksize: [1, 2, 2, 2, 1], strides: [1, 2, 2, 2, 1], padding: 'VALID', data_format: 'NDHWC' };
  single('AvgPool3D', [u([1, 4, 4, 4, 2], 1)], [], pool3d);
  single('MaxPool3D', [u([1, 4, 4, 4, 2], 1)], [], pool3d);
  single('Dilation2D', [u([1, 5, 5, 2], 1)], [u([2, 2, 2], 2)], { strides: [1, 1, 1, 1], rates: [1, 2, 2, 1], padding: 'SAME' });
  for (const op of ['FusedBatchNorm', 'FusedBatchNormV2', 'FusedBatchNormV3'])
    single(op, [u([1, 2, 2, 3], 1)], [p([3], 2), u([3], 3), u([3], 4), p([3], 5)], { epsilon: F(0.01), is_training: false });
  single('LRN', [u([1, 2, 2, 6], 1)], [], { depth_radius: 2, bias: F(1), alpha: F(0.5), beta: F(0.75) });

  // Slices
  add('Concat', (b) => [b.op('Concat', [b.weight(n(1)), b.input(u([2, 3], 1)), b.input(u([2, 1], 2))], { N: 2 })]);
  single('ConcatV2', [u([2, 3], 1), u([1, 3], 2)], [n(0)], { N: 2 });
  single('Gather', [u([4, 3], 1)], [ints([2, 0])]);
  single('GatherV2', [u([2, 4], 1)], [ints([2, 0, 0]), n(1)], { batch_dims: 0 });
  single('GatherV2', [u([2, 4], 1)], [ints([2, 0, 0, 3], [2, 2]), n(1)], { batch_dims: 1 }, { name: 'batches' });
  single('GatherNd', [u([2, 4], 1)], [ints([1, 2, 0, 3], [2, 2])]);
  single('Reverse', [u([2, 3], 1)], [tf.tensor1d([false, true], 'bool')]);
  single('ReverseV2', [u([2, 3], 1)], [ints([0, 1])]);
  single('Slice', [u([4, 4], 1)], [ints([1, 0]), ints([2, -1])]);
  single('StridedSlice', [u([4, 4, 2], 1)], [ints([3, 0]), ints([0, 1]), ints([-2, 1])], { begin_mask: 0, end_mask: 1, ellipsis_mask: 0, new_axis_mask: 0, shrink_axis_mask: 2 });
  single('Pack', [u([2, 3], 1), u([2, 3], 2)], [], { axis: 1, N: 2 });
  single('Unpack', [u([2, 3], 1)], [], { axis: 1, num: 3 }, { outputs: 3 });
  single('Tile', [u([2, 3], 1)], [ints([2, 1])]);
  add('Split', (b) => { const s = b.op('Split', [b.weight(n(1)), b.input(u([2, 4], 1))], { num_split: 2 }); return [`${s}:1`, s]; });
  single('SplitV', [u([2, 6], 1)], [ints([1, 2, 3]), n(1)], { num_split: 3 }, { outputs: 3 });
  single('ScatterNd', [ints([4, 1], [2, 1]), u([2, 2], 1)], [ints([5, 2])]);
  single('SparseToDense', [ints([0, 1, 2, 0], [2, 2])], [ints([3, 2]), u([2], 1), tf.scalar(7)]);
  single('TensorScatterUpdate', [u([4, 2], 1), ints([3, 1], [2, 1]), u([2, 2], 2)]);

  // Shapes and types
  single('Cast', [u([2, 3], 1)], [], { DstT: T('DT_INT64') });
  single('ExpandDims', [u([2, 3], 1)], [n(-1)]);
  single('MirrorPad', [u([2, 3], 1)], [ints([1, 0, 1, 2], [2, 2])], { mode: 'REFLECT' });
  single('MirrorPad', [u([2, 3], 1)], [ints([1, 0, 1, 2], [2, 2])], { mode: 'SYMMETRIC' }, { name: 'symmetric' });
  single('Pad', [u([2, 3], 1)], [ints([1, 0, 1, 2], [2, 2])]);
  single('PadV2', [u([2, 3], 1)], [ints([1, 0, 1, 2], [2, 2]), tf.scalar(4)]);
  single('Reshape', [u([2, 6], 1)], [ints([3, -1])]);
  single('EnsureShape', [u([2, 6], 1)], [ints([2, 6])]);
  single('Squeeze', [u([1, 3, 1], 1)], [], { squeeze_dims: [2] });
  single('Squeeze', [u([1, 3, 1], 1)], [], {}, { name: 'all' });
  single('SpaceToBatchND', [u([1, 4, 3, 1], 1)], [ints([2, 2]), ints([0, 0, 1, 0], [2, 2])]);
  single('BatchToSpaceND', [u([4, 2, 2, 1], 1)], [ints([2, 2]), ints([0, 0, 1, 0], [2, 2])]);
  single('DepthToSpace', [u([1, 2, 2, 8], 1)], [], { block_size: 2, data_format: 'NHWC' });
  single('BroadcastTo', [u([3, 1], 1)], [ints([2, 3, 2])]);
  single('BroadcastArgs', [ints([3, 1]), ints([2, 1, 4])]);
  single('IdentityN', [u([2], 1), u([3], 2)], [], {}, { outputs: 2 });
  add('ShapeN', (b) => { const s = b.op('ShapeN', [b.input(u([2], 1)), b.input(u([3, 1], 2))]); return [b.op('Cast', [s], { DstT: T('int32') }), b.op('Cast', [`${s}:1`], { DstT: T('int32') })]; });

  // Images
  for (const op of ['ResizeBilinear', 'ResizeNearestNeighbor']) {
    single(op, [u([1, 3, 3, 2], 1)], [ints([5, 4])], { align_corners: true });
    single(op, [u([1, 3, 3, 2], 1)], [ints([5, 4])], { align_corners: false, half_pixel_centers: true }, { name: 'half pixel centers' });
  }
  const boxes = tf.tensor2d([[0.1, 0.2, 0.8, 0.9], [0, 0, 1, 0.5]]);
  single('CropAndResize', [u([2, 5, 5, 2], 1), boxes], [ints([1, 0]), ints([3, 2])], { method: 'bilinear', extrapolation_value: F(0.5) });
  single('CropAndResize', [u([2, 5, 5, 2], 1), boxes], [ints([1, 0]), ints([3, 2])], { method: 'nearest' }, { name: 'nearest' });
  single('ImageProjectiveTransformV3', [u([1, 4, 4, 2], 1), tf.tensor2d([[1, 0.2, -0.5, 0.1, 0.9, 0.3, 0, 0]])], [ints([3, 5]), tf.scalar(0.5)], { interpolation: 'BILINEAR', fill_mode: 'REFLECT' });

  // Results of a size that depends on the values
  const nms = [tf.tensor2d([[0, 0, 1, 1], [0, 0.1, 1, 1.1], [0, -0.1, 1, 0.9], [0, 10, 1, 11], [0, 10.1, 1, 11.1]]), tf.tensor1d([0.9, 0.75, 0.6, 0.95, 0.5])];
  const lazy = { async: true };
  single('NonMaxSuppressionV2', nms, [n(3), tf.scalar(0.5)], {}, lazy);
  single('NonMaxSuppressionV3', nms, [n(3), tf.scalar(0.5), tf.scalar(0.92)], {}, lazy);
  single('NonMaxSuppressionV4', nms, [n(4), tf.scalar(0.5), tf.scalar(0)], { pad_to_max_output_size: true }, { outputs: 2, ...lazy });
  single('NonMaxSuppressionV5', nms, [n(4), tf.scalar(1), tf.scalar(0), tf.scalar(0.5)], {}, { outputs: 2, ...lazy });
  single('Where', [i([3, 3], 2, 1)], [], {}, lazy);
  single('ListDiff', [ints([1, 2, 3, 4, 5]), ints([1, 3, 9])], [], {}, { outputs: 2, ...lazy });
  single('LowerBound', [tf.tensor2d([[0, 3, 9, 9, 10]])], [tf.tensor2d([[0, 4, 9]])]);
  single('UpperBound', [tf.tensor2d([[0, 3, 9, 9, 10]])], [tf.tensor2d([[0, 4, 9]])]);
  single('TopKV2', [u([2, 5], 1)], [n(2)], { sorted: true }, { outputs: 2 });
  single('Unique', [i([8], 4, 1)], [], {}, { outputs: 2 });
  single('UniqueV2', [i([5, 2], 2, 1)], [ints([0])], {}, { outputs: 2 });

  // Sparse and ragged tensors, strings
  const sparse = [ints([0, 0, 1, 0, 1, 3, 1, 4, 3, 2, 3, 3], [6, 2]), u([6], 1)];
  single('SparseFillEmptyRows', sparse, [ints([5, 6]), tf.scalar(-1)], {}, { outputs: 4 });
  single('SparseReshape', [sparse[0]], [ints([5, 6]), ints([3, -1])], {}, { outputs: 2 });
  single('SparseSegmentMean', [u([3, 2], 1)], [ints([0, 1, 2]), ints([0, 0, 1])]);
  single('SparseSegmentSum', [u([3, 2], 1)], [ints([0, 1, 2]), ints([0, 0, 2])]);
  const words = tf.tensor1d(['Hello there', 'a b c', '']);
  single('StringToHashBucketFast', [words], [], { num_buckets: 1000 });
  single('StringSplit', [words], [tf.scalar(' ')], { skip_empty: true }, { outputs: 3 });
  single('StringNGrams', [tf.tensor1d(['a', 'b', 'c', 'd'])], [ints([0, 2, 4])], { separator: '|', ngram_widths: [1, 2], left_pad: 'lp', right_pad: 'rp', pad_width: -1, preserve_short_sequences: false }, { outputs: 2 });
  single('StaticRegexReplace', [words], [], { pattern: '[aeiou]+', rewrite: '_', replace_global: true });

  // Whole graphs
  add('diamond with control inputs', (b) => {
    const x = b.input(u([2, 3], 1));
    const none = b.op('NoOp', [`^${x}`]);
    const y = b.op('Mul', [x, x, `^${none}`]);
    const z = b.op('AddV2', [y, b.op('Neg', [y])]);
    return [b.op('AddV2', [z, b.op('Square', [y])]), z];
  });
  add('placeholder with default', (b) => {
    const d = b.op('PlaceholderWithDefault', [b.weight(u([2], 1))], { dtype: T('float32'), shape: S([2]) });
    return [b.op('AddV2', [d, b.input(u([2], 2))])];
  });
  add('small network', (b) => {
    let x = b.input(u([2, 8, 8, 1], 1));
    x = b.op('_FusedConv2D', [x, b.weight(u([3, 3, 1, 4], 2)), b.weight(u([4], 3))], { ...nhwc, num_args: 1, fused_ops: ['BiasAdd', 'Relu'] });
    x = b.op('MaxPool', [x], { ksize: [1, 2, 2, 1], strides: [1, 2, 2, 1], padding: 'SAME' });
    const shape = b.op('StridedSlice', [b.op('Shape', [x]), b.weight(ints([0])), b.weight(ints([1])), b.weight(ints([1]))], { shrink_axis_mask: 1 });
    x = b.op('Reshape', [x, b.op('Pack', [shape, b.weight(n(64))], { N: 2, axis: 0 })]);
    x = b.op('_FusedMatMul', [x, b.weight(u([64, 3], 4)), b.weight(u([3], 5))], { num_args: 1, fused_ops: ['BiasAdd'] });
    return [b.op('Softmax', [x])];
  }, { tolerance: 1e-5 });

  // Functions
  const branches = (b) => ({
    then_branch: b.func('double', ['float32', 'float32'], (f, x, y) => [`${f.op('AddV2', [x, x])}:z:0`, y]),
    else_branch: b.func('swap', ['float32', 'float32'], (f, x, y) => [`${f.op('Neg', [y])}:y:0`, `${f.op('Mul', [x, f.weight(tf.scalar(3), 'three')])}:z:0`]),
  });
  for (const value of [true, false]) {
    for (const op of ['If', 'StatelessIf']) {
      add(`${op} ${value}`, (b) => {
        const y = b.op(op, [b.input(n(value, 'bool')), b.input(u([2], 1)), b.input(u([2], 2))], branches(b));
        return [y, `${y}:1`];
      }, { async: true });
    }
  }
  const loop = (b) => ({
    cond: b.func('cond', ['int32', 'float32'], (f, k) => [`${f.op('Less', [k, f.weight(n(4), 'four')])}:z:0`]),
    body: b.func('body', ['int32', 'float32'], (f, k, x) => [`${f.op('AddV2', [k, f.weight(n(1), 'one')])}:z:0`, `${f.op('Sin', [f.op('AddV2', [x, x])])}:y:0`]),
  });
  for (const op of ['While', 'StatelessWhile']) {
    add(op, (b) => {
      const y = b.op(op, [b.input(ints([0], [])), b.input(u([3], 1))], loop(b));
      return [y, b.op('Neg', [`${y}:1`])];
    }, { async: true });
  }
  add('While without iterations', (b) => {
    const y = b.op('While', [b.input(n(9)), b.input(u([3], 1))], loop(b));
    return [y, `${y}:1`];
  }, { async: true });
  // Control flow of TensorFlow 1
  const condition = (value) => (b) => {
    const pred = b.input(n(value, 'bool'));
    const s = b.op('Switch', [b.input(u([2], 1)), pred]);
    const m = b.op('Merge', [b.op('Neg', [s]), b.op('Square', [`${s}:1`])], { N: 2 });
    return [b.op('AddV2', [m, b.weight(tf.scalar(1))])];
  };
  add('Switch and Merge true', condition(true), { async: true });
  add('Switch and Merge false', condition(false), { async: true });
  // while (k < limit) { x = f(x); k += 1; }
  const v1loop = (b, prefix, start, limit, x, body, controls = []) => {
    const frame = { frame_name: prefix };
    const k = `${prefix}/k`, v = `${prefix}/x`;
    b.op('Enter', [start, ...controls], frame, `${k}/enter`);
    b.op('Enter', [x, ...controls], frame, `${v}/enter`);
    b.op('Merge', [`${k}/enter`, `${k}/next`], { N: 2 }, `${k}/merge`);
    b.op('Merge', [`${v}/enter`, `${v}/next`], { N: 2 }, `${v}/merge`);
    const n4 = b.op('Enter', [limit, ...controls], { ...frame, is_constant: true }, `${prefix}/limit`);
    const go = b.op('LoopCond', [b.op('Less', [`${k}/merge`, n4], {}, `${prefix}/less`)], {}, `${prefix}/cond`);
    b.op('Switch', [`${k}/merge`, go], {}, `${k}/switch`);
    b.op('Switch', [`${v}/merge`, go], {}, `${v}/switch`);
    const now = b.op('Identity', [`${k}/switch:1`], {}, `${k}/identity`);
    const value = b.op('Identity', [`${v}/switch:1`], {}, `${v}/identity`);
    const one = b.weight(n(1), `${prefix}/one`, [`^${now}`]);
    b.op('NextIteration', [b.op('AddV2', [now, one], {}, `${prefix}/add`)], {}, `${k}/next`);
    b.op('NextIteration', [body(value, now)], {}, `${v}/next`);
    b.op('Exit', [`${k}/switch`], {}, `${k}/exit`);
    return b.op('Exit', [`${v}/switch`], {}, `${v}/exit`);
  };
  add('loop', (b) => {
    const exit = v1loop(b, 'loop', b.input(n(0)), b.weight(n(5)), b.input(u([3], 1)), (x) => b.op('Sin', [b.op('AddV2', [x, x])]));
    return [b.op('Neg', [exit]), 'loop/k/exit'];
  }, { async: true });
  add('loop without iterations', (b) => [v1loop(b, 'loop', b.input(n(9)), b.weight(n(5)), b.input(u([3], 1)), (x) => b.op('Sin', [x]))], { async: true });
  add('loop with a condition', (b) => {
    const exit = v1loop(b, 'loop', b.input(n(0)), b.weight(n(5)), b.input(u([3], 1)), (x, k) => {
      const two = b.weight(n(2), 'two', [`^${k}`]);
      const s = b.op('Switch', [x, b.op('Less', [k, two])]);
      return b.op('Merge', [b.op('Neg', [s]), b.op('Tanh', [b.op('AddV2', [`${s}:1`, `${s}:1`])])], { N: 2 });
    });
    return [exit];
  }, { async: true });
  add('loop with an array', (b) => {
    const attrs = { dtype: T('float32'), element_shape: S(null), dynamic_size: false, clear_after_read: true, identical_element_shapes: true, tensor_array_name: 'a' };
    const array = b.op('TensorArrayV3', [b.weight(n(3))], attrs);
    const all = b.input(u([3, 2], 1));
    const range = b.op('Range', [b.weight(n(0)), b.weight(n(3)), b.weight(n(1))], { Tidx: T('int32') });
    const filled = b.op('TensorArrayScatterV3', [array, range, all, `${array}:1`], { T: T('float32') });
    const handle = b.op('Enter', [array], { frame_name: 'loop', is_constant: true });
    const flow = b.op('Enter', [filled], { frame_name: 'loop', is_constant: true });
    const exit = v1loop(b, 'loop', b.input(n(0)), b.weight(n(3)), b.input(u([2], 2)), (x, k) =>
      b.op('Mul', [x, b.op('TensorArrayReadV3', [handle, k, flow], { dtype: T('float32') })]));
    return [exit];
  }, { async: true });

  // Lists and arrays
  const list = { element_dtype: T('float32') };
  const unknown = n(-1);
  add('tensor list', (b) => {
    const l = b.op('TensorListFromTensor', [b.input(u([4, 2], 1)), b.weight(ints([2]))], list);
    const at = (k) => b.op('TensorListGetItem', [l, b.weight(n(k)), b.weight(ints([2]))], list);
    return [at(2), b.op('TensorListLength', [l]), b.op('TensorListGather', [l, b.weight(ints([3, 0])), b.weight(ints([2]))], list), b.op('TensorListStack', [l, b.weight(ints([-1]))], { ...list, num_elements: -1 })];
  }, { async: true });
  add('growing tensor list', (b) => {
    const l = b.op('EmptyTensorList', [b.weight(ints([-1])), b.weight(unknown)], list);
    const l1 = b.op('TensorListPushBack', [l, b.input(u([2], 1))], list);
    const l2 = b.op('TensorListPushBack', [l1, b.input(u([2], 2))], list);
    return [b.op('TensorListStack', [l2, b.weight(ints([-1]))], { ...list, num_elements: 2 })];
  }, { async: true });
  add('TensorListScatterV2', (b) => {
    const l = b.op('TensorListScatterV2', [b.input(u([3, 2], 1)), b.weight(ints([2, 0, 1])), b.weight(ints([2])), b.weight(n(3))], list);
    return [b.op('TensorListStack', [l, b.weight(ints([2]))], { ...list, num_elements: 3 })];
  }, { async: true });
  add('TensorArray', (b) => {
    const attrs = { dtype: T('float32'), element_shape: S([1, 2]), dynamic_size: false, clear_after_read: false, identical_element_shapes: true, tensor_array_name: 'a' };
    const a = b.op('TensorArrayV3', [b.weight(n(3))], attrs);
    const flow = b.op('TensorArraySplitV3', [a, b.input(u([3, 2], 1)), b.weight(ints([1, 1, 1])), `${a}:1`], { T: T('float32') });
    return [
      b.op('TensorArrayGatherV3', [a, b.weight(ints([2, 0])), flow], { dtype: T('float32'), element_shape: S([1, 2]) }),
      b.op('TensorArraySizeV3', [a, flow]),
      b.op('TensorArrayConcatV3', [a, flow], { dtype: T('float32') }),
    ];
  }, { async: true });
  add('hash table', (b) => {
    const table = b.op('HashTableV2', [], { shared_name: 't', key_dtype: T('string'), value_dtype: T('int32') });
    const ready = b.op('LookupTableImportV2', [table, b.weight(tf.tensor1d(['a', 'b', 'c'])), b.weight(ints([5, 6, 7]))]);
    const ordered = b.op('Identity', [b.input(tf.tensor1d(['b', 'x', 'a'])), `^${ready}`]);
    return [b.op('LookupTableFindV2', [table, ordered, b.weight(n(-1))]), b.op('LookupTableSizeV2', [table, `^${ready}`])];
  }, { async: true });
  add('hash table with an initializer', (b) => {
    const signature = (key) => ({ [key]: { name: `${key}:0`, dtype: 'DT_RESOURCE', tensorShape: {}, resourceId: 66 } });
    const init = new b.constructor();
    init.weights = b.weights;
    init.op('HashTableV2', [], { shared_name: 't', key_dtype: T('int32'), value_dtype: T('float32') }, 'table');
    init.op('LookupTableImportV2', ['table', init.weight(ints([3, 5]), 'keys'), init.weight(tf.tensor1d([0.5, 0.25]), 'values')], {}, 'import');
    init.op('Identity', ['table', '^import'], {}, 'handle');
    const handle = b.op('Placeholder', [], { dtype: T('DT_RESOURCE'), shape: S([]) }, 'resource');
    const x = b.input(ints([5, 4, 3]), 'x');
    b.op('LookupTableFindV2', [handle, x, b.weight(tf.scalar(-1))], {}, 'found');
    b.extra = {
      signature: { inputs: { x: { name: 'x:0', dtype: 'DT_INT32', tensorShape: { dim: [{ size: '3' }] } }, ...signature('resource') }, outputs: { result: { name: 'found:0', dtype: 'DT_FLOAT' } } },
      modelInitializer: { node: init.nodes, versions: { producer: 1395 } },
      initializerSignature: { outputs: signature('handle') },
    };
    return ['found'];
  }, { async: true });

  // Models that were converted from TensorFlow, from the tests of tfjs
  const data = '../../.repos/tfjs/tfjs-converter/src/executor/test_data/';
  const { STRUCTURED_OUTPUTS_MODEL } = require(`${data}structured_outputs_model_loader.ts`);
  const { HASH_TABLE_MODEL_V2 } = require(`${data}hash_table_v2_model_loader.ts`);
  add('converted Keras model', (b) => {
    b.feeds = { input1: u([2, 1], 1), input2: u([2, 1], 2), 'input3:0': u([2, 1], 3) };
    return { artifacts: STRUCTURED_OUTPUTS_MODEL, outputs: ['Identity:0', 'Identity_1:0', 'Identity_2:0'] };
  });
  add('converted table', (b) => {
    b.feeds = { input: tf.tensor1d(['a', 'b', 'c']) };
    return { artifacts: HASH_TABLE_MODEL_V2, outputs: ['Identity:0'] };
  }, { async: true });
  return cases;
};
