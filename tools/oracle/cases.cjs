// Pairs of equivalent expressions: [name, tfjs, MoonBit].
//
// Shared helpers, defined for both languages:
//   u(shape, seed)   uniform numbers in [-2, 2)       p(shape, seed)   in [0.1, 2)
// A fourth element is the tolerance, where the default of 3e-6 is too strict.
//   i(shape, n, seed) integers in [0, n)              gr(f, xs)        gradients for a random dy
const unary = [
  ['abs'], ['acos', 'c'], ['acosh', 'g'], ['asin', 'c'], ['asinh'], ['atan'], ['atanh', 'c'], ['cos'], ['cosh'],
  ['elu'], ['erf'], ['exp'], ['expm1'], ['log', 'p'], ['log1p', 'p'], ['neg'], ['reciprocal', 'p'], ['relu'], ['relu6'],
  ['rsqrt', 'p'], ['selu'], ['sigmoid'], ['sin'], ['sinh'], ['softplus'], ['sqrt', 'p'], ['square'], ['tan'], ['tanh'],
  ['logSigmoid', 'u', 'log_sigmoid'],
];
const dom = {
  u: ['u([2,5],1)', 'u([2, 5], 1)'],
  p: ['p([2,5],1)', 'p([2, 5], 1)'],
  c: ['u([2,5],1).div(2.5)', 'u([2, 5], 1).div(2.5)'],
  g: ['p([2,5],1).add(1)', 'p([2, 5], 1).add(1.0)'],
};
const cases = [];
const add = (...c) => cases.push(c);
for (const [js, d = 'u', mbt = js] of unary) {
  add(js, `tf.${js}(${dom[d][0]})`, `${dom[d][1]}.${mbt}()`);
  add(`${js} grad`, `gr(([x])=>tf.${js}(x), [${dom[d][0]}])`, `gr(x => x[0].${mbt}(), [${dom[d][1]}])`);
}
for (const f of ['ceil', 'floor', 'round', 'sign']) add(f, `tf.${f}(tf.tensor([-1.5,-0.5,0,0.5,1.5,2.5,2.4]))`, `t([-1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 2.4]).${f}()`);
add('step', 'tf.step(u([6],2),0.5)', 'u([6], 2).step(alpha=0.5)');
add('leakyRelu', 'tf.leakyRelu(u([6],2),0.1)', 'u([6], 2).leaky_relu(alpha=0.1)');
add('leakyRelu grad', 'gr(([x])=>tf.leakyRelu(x,0.1),[u([6],2)])', 'gr(x => x[0].leaky_relu(alpha=0.1), [u([6], 2)])');
add('clipByValue', 'tf.clipByValue(u([6],2),-1,0.5)', 'u([6], 2).clip_by_value(-1, 0.5)');
add('clipByValue grad', 'gr(([x])=>tf.clipByValue(x,-1,0.5),[u([6],2)])', 'gr(x => x[0].clip_by_value(-1, 0.5), [u([6], 2)])');
add('isNaN/isInf/isFinite', '[tf.isNaN([NaN,1,Infinity]),tf.isInf([NaN,1,Infinity]),tf.isFinite([NaN,1,Infinity])]', '{\n    let x = t([0.0 / 0.0, 1.0, 1.0 / 0.0])\n    [x.is_nan(), x.is_inf(), x.is_finite()]\n  }');

const shapes = [['same', '[2,3]', '[2,3]'], ['scalar', '[2,3]', '[]'], ['row', '[2,3]', '[3]'], ['col', '[2,3]', '[2,1]'], ['both', '[2,1,3]', '[4,1]'], ['lead', '[1,3]', '[2,2,1]']];
const sp = (s) => s.replace(/,/g, ', ');
// MoonBit literals for nested arrays of floats
const fl = (js) => '@tf.tensor(' + js.replace(/-?\d+(\.\d+)?/g, (n) => (n.includes('.') ? n : n + '.0')).replace(/,/g, ', ') + ')';
for (const f of ['add', 'sub', 'mul', 'div', 'squaredDifference', 'maximum', 'minimum', 'atan2', 'mod']) {
  const m = f === 'squaredDifference' ? 'squared_difference' : f;
  for (const [n, a, b] of shapes) {
    add(`${f} ${n}`, `tf.${f}(u(${a},3),p(${b},4))`, `u(${sp(a)}, 3).${m}(p(${sp(b)}, 4))`);
    // tfjs forgets to undo broadcasting in some gradients
    if (n === 'same' || ['add', 'sub', 'mul', 'div', 'atan2', 'mod'].includes(f)) {
      add(`${f} ${n} grad`, `gr(([a,b])=>tf.${f}(a,b),[u(${a},3),p(${b},4)])`, `gr(x => x[0].${m}(x[1]), [u(${sp(a)}, 3), p(${sp(b)}, 4)])`);
    }
  }
}
add('pow', 'tf.pow(p([2,3],3),u([3],4))', 'p([2, 3], 3).pow(u([3], 4))');
add('pow grad', 'gr(([a,b])=>tf.pow(a,b),[p([2,3],3),u([3],4)])', 'gr(x => x[0].pow(x[1]), [p([2, 3], 3), u([3], 4)])');
add('prelu grad', 'gr(([a,b])=>tf.prelu(a,b),[u([2,3],3),u([3],4)])', 'gr(x => x[0].prelu(x[1]), [u([2, 3], 3), u([3], 4)])');
add('int arithmetic', '[tf.div(tf.tensor([-7,7,8],[3],"int32"),tf.scalar(2,"int32")),tf.mod(tf.tensor([-7,7,8],[3],"int32"),tf.scalar(3,"int32")),tf.mul(tf.tensor([-7,7,8],[3],"int32"),1.5),tf.floorDiv(tf.tensor([-7,7,8]),2)]',
  '{\n    let x = @tf.tensor([-7, 7, 8])\n    [x.div(2), x.mod(3), x.mul(1.5), x.cast(F32).floor_div(2.0)]\n  }');
for (const [f, m] of [['equal'], ['notEqual', 'not_equal'], ['less'], ['lessEqual', 'less_equal'], ['greater'], ['greaterEqual', 'greater_equal']])
  add(f, `tf.${f}(i([2,4],3,5),i([4],3,6))`, `i([2, 4], 3, 5).${m || f}(i([4], 3, 6))`);
for (const [f, m] of [['logicalAnd', 'logical_and'], ['logicalOr', 'logical_or'], ['logicalXor', 'logical_xor']])
  add(f, `tf.${f}(i([8],2,5).cast("bool"),i([8],2,6).cast("bool"))`, `i([8], 2, 5).${m}(i([8], 2, 6))`);
add('bitwiseAnd', 'tf.bitwiseAnd(i([8],16,5),i([8],16,6))', 'i([8], 16, 5).bitwise_and(i([8], 16, 6))');
add('where', 'tf.where(i([2,3],2,5).cast("bool"),u([2,3],1),u([2,3],2))', 'i([2, 3], 2, 5).where_(u([2, 3], 1), u([2, 3], 2))');
add('where grad', 'gr(([a,b])=>tf.where(i([2,3],2,5).cast("bool"),a,b),[u([2,3],1),u([2,3],2)])', 'gr(x => i([2, 3], 2, 5).where_(x[0], x[1]), [u([2, 3], 1), u([2, 3], 2)])');
add('addN', 'tf.addN([u([3],1),u([3],2),u([3],3)])', '@tf.add_n([u([3], 1), u([3], 2), u([3], 3)])');
add('divNoNan', 'tf.divNoNan([1,2,3],[0,2,0])', 't([1, 2, 3]).div_no_nan(t([0, 2, 0]))');

// Reductions
for (const f of ['sum', 'prod', 'mean', 'max', 'min']) {
  for (const [n, js, m] of [['all', '', ''], ['last', ',[-1]', 'axis=[-1]'], ['first', ',[0]', 'axis=[0]'], ['outer', ',[0,2]', 'axis=[0, 2]'], ['mid keep', ',[1],true', 'axis=[1], keep_dims=true']]) {
    add(`${f} ${n}`, `tf.${f}(u([2,3,4],7)${js})`, `u([2, 3, 4], 7).${f}(${m})`);
    // the gradient of prod crashes in tfjs, see gradients_test.mbt
    if (f !== 'prod' || n === 'none') add(`${f} ${n} grad`, `gr(([x])=>tf.${f}(x${js}),[u([2,3,4],7)])`, `gr(x => x[0].${f}(${m}), [u([2, 3, 4], 7)])`);
  }
}
add('sum int/bool', '[tf.sum(i([5],9,1)),tf.sum(i([5],2,1).cast("bool")),tf.mean(i([5],9,1))]', '[i([5], 9, 1).sum(), i([5], 2, 1).cast(Bool).sum(), i([5], 9, 1).mean()]');
add('all/any', '[tf.all(i([3,2],2,3).cast("bool"),1),tf.any(i([3,2],2,3).cast("bool"),1)]', '[i([3, 2], 2, 3).all(axis=[1]), i([3, 2], 2, 3).any(axis=[1])]');
add('argMax', '[tf.argMax(u([3,4],1),0),tf.argMax(u([3,4],1),-1),tf.argMin(u([3,4],1),1)]', '[u([3, 4], 1).arg_max(), u([3, 4], 1).arg_max(axis=-1), u([3, 4], 1).arg_min(axis=1)]');
for (const e of [false, true]) for (const r of [false, true]) for (const ax of [0, 1]) {
  add(`cumsum ${ax} ${e} ${r}`, `tf.cumsum(u([2,3,2],1),${ax},${e},${r})`, `u([2, 3, 2], 1).cumsum(axis=${ax}, exclusive=${e}, reverse=${r})`);
  add(`cumprod ${ax} ${e} ${r}`, `tf.cumprod(u([2,3,2],1),${ax},${e},${r})`, `u([2, 3, 2], 1).cumprod(axis=${ax}, exclusive=${e}, reverse=${r})`);
}
add('cumsum grad', 'gr(([x])=>tf.cumsum(x,2,true),[u([2,3,2],1)])', 'gr(x => x[0].cumsum(axis=2, exclusive=true), [u([2, 3, 2], 1)])');
add('logSumExp', '[tf.logSumExp(u([2,3],1)),tf.logSumExp(u([2,3],1),1),tf.logSumExp(u([2,3],1),0,true)]', '[\n    u([2, 3], 1).log_sum_exp(),\n    u([2, 3], 1).log_sum_exp(axis=[1]),\n    u([2, 3], 1).log_sum_exp(axis=[0], keep_dims=true),\n  ]');
add('logSumExp grad', 'gr(([x])=>tf.logSumExp(x,1),[u([2,3],1)])', 'gr(x => x[0].log_sum_exp(axis=[1]), [u([2, 3], 1)])');
add('moments', '(m=>[m.mean,m.variance])(tf.moments(u([2,3,2],1),[0,2]))', 'u([2, 3, 2], 1).moments(axis=[0, 2])');
for (const [o, m] of [['"euclidean"', 'Euclidean'], [1, 'L1'], ['Infinity', 'Inf'], ['-Infinity', 'NegInf']]) {
  add(`norm ${o}`, `[tf.norm(u([2,3],1),${o}),tf.norm(u([2,3],1),${o},1),tf.norm(u([2,3],1),${o},[0,1])]`, `[\n    u([2, 3], 1).norm(ord=${m}),\n    u([2, 3], 1).norm(ord=${m}, axis=[1]),\n    u([2, 3], 1).norm(ord=${m}, axis=[0, 1]),\n  ]`);
}
add('bincount', '[tf.bincount(i([9],5,1),[],6),tf.bincount(i([4],5,1),u([4],1),5),tf.denseBincount(i([2,5],5,1),[],5),tf.denseBincount(i([2,5],5,1),[],5,true)]',
  '[\n    i([9], 5, 1).bincount(6),\n    i([4], 5, 1).bincount(5, weights=u([4], 1)),\n    i([2, 5], 5, 1).bincount(5),\n    i([2, 5], 5, 1).bincount(5, binary_output=true),\n  ]');

// Arrays
const arr = [
  ['transpose', 'tf.transpose(X)', 'X.transpose()'],
  ['transpose perm', 'tf.transpose(X,[1,0,2])', 'X.transpose(perm=[1, 0, 2])'],
  ['slice', 'tf.slice(X,[0,1,1],[2,-1,2])', 'X.slice([0, 1, 1], [2, -1, 2])'],
  ['pad', 'tf.pad(X,[[1,0],[0,2],[1,1]])', 'X.pad([(1, 0), (0, 2), (1, 1)])'],
  ['pad value', 'tf.pad(X,[[1,0],[0,2],[1,1]],3)', 'X.pad([(1, 0), (0, 2), (1, 1)], value=3)'],
  ['tile', 'tf.tile(X,[2,1,3])', 'X.tile([2, 1, 3])'],
  ['reverse', 'tf.reverse(X,[0,2])', 'X.reverse(axis=[0, 2])'],
  ['gather 0', 'tf.gather(X,tf.tensor([1,0,1],[3],"int32"))', 'X.gather(@tf.tensor([1, 0, 1]))'],
  ['gather 1', 'tf.gather(X,tf.tensor([2,0,1,1],[4],"int32"),1)', 'X.gather(@tf.tensor([2, 0, 1, 1]), axis=1)'],
  ['gather 2', 'tf.gather(X,tf.tensor([3,0,0],[3],"int32"),2)', 'X.gather(@tf.tensor([3, 0, 0]), axis=2)'],
  ['expandDims/squeeze', 'tf.squeeze(tf.expandDims(X,1).mul(2),[1])', 'X.expand_dims(axis=1).mul(2.0).squeeze(axis=[1])'],
  ['concat', 'tf.concat([X,X.mul(2),X.square()],1)', '@tf.concat([X, X.mul(2.0), X.square()], axis=1)'],
  ['stack', 'tf.stack([X,X.square()],-1)', '@tf.stack([X, X.square()], axis=-1)'],
  ['unstack', 'tf.addN(tf.unstack(X,1))', '@tf.add_n(X.unstack(axis=1))'],
  ['split', '(s=>s[0].mul(s[1]))(tf.split(X,2,2))', '{\n    let s = X.split(2, axis=2)\n    s[0].mul(s[1])\n  }'],
  ['softmax', 'tf.softmax(X)', 'X.softmax()'],
  ['logSoftmax', 'tf.logSoftmax(X)', 'X.log_softmax()'],
  ['segmentSum', 'tf.unsortedSegmentSum(X.transpose([2,0,1]),tf.tensor([0,2,0,-1],[4],"int32"),3)', 'X.transpose(perm=[2, 0, 1]).unsorted_segment_sum(@tf.tensor([0, 2, 0, -1]), 3)'],
];
for (const [n, js, m] of arr) {
  add(n, js.replace(/X/g, 'u([2,3,4],9)'), m.replace(/X/g, 'u([2, 3, 4], 9)'));
  add(`${n} grad`, `gr(([x])=>${js.replace(/X/g, 'x')},[u([2,3,4],9)])`, `gr(x => ${m.replace(/X/g, 'x[0]')}, [u([2, 3, 4], 9)])`);
}
add('mirrorPad', '[tf.mirrorPad(u([2,3],1),[[1,1],[2,0]],"reflect"),tf.mirrorPad(u([2,3],1),[[2,1],[0,3]],"symmetric")]', '[\n    u([2, 3], 1).mirror_pad([(1, 1), (2, 0)]),\n    u([2, 3], 1).mirror_pad([(2, 1), (0, 3)], symmetric=true),\n  ]');
add('gather batch', 'tf.gather(u([2,3,2],1),tf.tensor([[2,0],[1,1]],[2,2],"int32"),1,1)', 'u([2, 3, 2], 1).gather(@tf.tensor([[2, 0], [1, 1]]), axis=1, batch_dims=1)');
add('gatherND', '[tf.gatherND(u([2,3,2],1),tf.tensor([[1,2],[0,0]],[2,2],"int32")),tf.gatherND(u([2,3,2],1),tf.tensor([1,2,1],[3],"int32"))]', '[\n    u([2, 3, 2], 1).gather_nd(@tf.tensor([[1, 2], [0, 0]])),\n    u([2, 3, 2], 1).gather_nd(@tf.tensor([1, 2, 1])),\n  ]');
add('scatterND', 'tf.scatterND(tf.tensor([[3],[1],[3]],[3,1],"int32"),u([3,2],1),[5,2])', '@tf.scatter_nd(@tf.tensor([[3], [1], [3]]), u([3, 2], 1), [5, 2])');
add('tensorScatterUpdate', 'tf.tensorScatterUpdate(u([4,2],1),tf.tensor([[3],[1]],[2,1],"int32"),u([2,2],2))', 'u([4, 2], 1).tensor_scatter_update(@tf.tensor([[3], [1]]), u([2, 2], 2))');
add('sparseToDense', '[tf.sparseToDense(tf.tensor([[0,1],[2,0]],[2,2],"int32"),u([2],1),[3,2],7),tf.sparseToDense(tf.tensor([1,3],[2],"int32"),tf.scalar(5),[5],1)]', '[\n    @tf.sparse_to_dense(@tf.tensor([[0, 1], [2, 0]]), u([2], 1), [3, 2], default_value=7),\n    @tf.sparse_to_dense(@tf.tensor([1, 3]), @tf.scalar(5), [5], default_value=1),\n  ]');
add('oneHot', '[tf.oneHot(tf.tensor([1,0,5],[3],"int32"),3),tf.oneHot(tf.tensor([[1],[0]],[2,1],"int32"),2,2,-1)]', '[\n    @tf.tensor([1, 0, 5]).one_hot(3),\n    @tf.tensor([[1], [0]]).one_hot(2, on=2, off=-1),\n  ]');
add('stridedSlice', '[tf.stridedSlice(X=u([4,5],1),[1,0],[4,5],[2,3]),tf.stridedSlice(X,[-1,4],[-5,0],[-2,-1]),tf.stridedSlice(X,[1,1],[2,9],[1,2],1,0),tf.stridedSlice(X,[1,1],[2,3],[1,1],0,0,0,0,1),tf.stridedSlice(X,[1,1],[2,3],[1,1],0,0,0,1),tf.stridedSlice(X,[0,1],[0,3],[1,1],0,0,1)]',
  '{\n    let x = u([4, 5], 1)\n    [\n      x.strided_slice([1, 0], [4, 5], strides=[2, 3]),\n      x.strided_slice([-1, 4], [-5, 0], strides=[-2, -1]),\n      x.strided_slice([1, 1], [2, 9], strides=[1, 2], begin_mask=1),\n      x.strided_slice([1, 1], [2, 3], shrink_axis_mask=1),\n      x.strided_slice([1, 1], [2, 3], new_axis_mask=1),\n      x.strided_slice([0, 1], [0, 3], ellipsis_mask=1),\n    ]\n  }');
add('topk', '(r=>[r.values,r.indices])(tf.topk(tf.tensor([[1,3,2,3],[4,0,4,4]]),3))', 't([1, 3, 2, 3, 4, 0, 4, 4]).reshape([2, 4]).topk(k=3)');
add('unique', '(r=>[r.values,r.indices])(tf.unique(i([8],4,2)))', 'i([8], 4, 2).unique()');
add('unique axis', '(r=>[r.values,r.indices])(tf.unique(tf.tensor([[1,0,1],[2,0,2]]),1))', 't([1, 0, 1, 2, 0, 2]).reshape([2, 3]).unique(axis=1)');
add('searchSorted', '[tf.lowerBound([[1,3,3,5],[0,1,2,3]],[[3,6],[-1,2]]),tf.upperBound([[1,3,3,5],[0,1,2,3]],[[3,6],[-1,2]])]', '{\n    let s = @tf.tensor([[1.0, 3.0, 3.0, 5.0], [0.0, 1.0, 2.0, 3.0]])\n    let v = @tf.tensor([[3.0, 6.0], [-1.0, 2.0]])\n    [@tf.lower_bound(s, v), @tf.upper_bound(s, v)]\n  }');
add('spaceToBatch', '[tf.spaceToBatchND(u([1,4,2,2],1),[2,2],[[0,0],[1,1]]),tf.batchToSpaceND(u([4,2,1,2],1),[2,2],[[1,0],[0,1]]),tf.depthToSpace(u([1,2,1,8],1),2)]', '[\n    u([1, 4, 2, 2], 1).space_to_batch_nd([2, 2], [(0, 0), (1, 1)]),\n    u([4, 2, 1, 2], 1).batch_to_space_nd([2, 2], [(1, 0), (0, 1)]),\n    u([1, 2, 1, 8], 1).depth_to_space(2),\n  ]');
add('confusionMatrix', 'tf.math.confusionMatrix(i([9],3,1),i([9],3,2),3)', '@tf.confusion_matrix(i([9], 3, 1), i([9], 3, 2), 3)');
add('creation', '[tf.linspace(0,1,7),tf.range(1,6,2),tf.range(3,0),tf.eye(2,3),tf.diag(tf.tensor([1,2])),tf.fill([2],3)]', '[\n    @tf.linspace(0, 1, 7),\n    @tf.range(1, 6, step=2),\n    @tf.range(3, 0),\n    @tf.eye(2, cols=3),\n    t([1, 2]).diag(),\n    @tf.fill([2], 3),\n  ]');
add('meshgrid', '[...tf.meshgrid([1,2,3],[4,5]),...tf.meshgrid([1,2,3],[4,5],{indexing:"ij"})]', '(\n    @tf.meshgrid(t([1, 2, 3]), t([4, 5])),\n    @tf.meshgrid(t([1, 2, 3]), t([4, 5]), ij=true),\n  )');

// Random numbers
add('random', '[tf.randomNormal([5],1,2,"float32",42),tf.truncatedNormal([8],0,1,"float32",7),tf.randomUniform([4],0,1,"float32",3),tf.randomUniform([4],0,9,"int32",3),tf.randomGamma([4],2,2,"float32",5),tf.randomGamma([4],0.5,1,"float32",5)]',
  '[\n    @tf.random_normal([5], mean=1, std_dev=2, seed=42),\n    @tf.truncated_normal([8], seed=7),\n    @tf.random_uniform([4], seed=3),\n    @tf.random_uniform([4], max=9, dtype=I32, seed=3),\n    @tf.random_gamma([4], 2, beta=2, seed=5),\n    @tf.random_gamma([4], 0.5, seed=5),\n  ]');
add('multinomial', 'tf.multinomial(u([2,4],1),6,5)', 'u([2, 4], 1).multinomial(6, seed=5)');
add('dropout', 'tf.dropout(tf.ones([3,4]),0.4,null,8)', '@tf.ones([3, 4]).dropout(0.4, seed=8)');

// Linear algebra
for (const ta of [false, true]) for (const tb of [false, true]) {
  const a = ta ? '[3,2]' : '[2,3]', b = tb ? '[5,3]' : '[3,5]';
  add(`matMul ${ta} ${tb}`, `tf.matMul(u(${a},1),u(${b},2),${ta},${tb})`, `u(${sp(a)}, 1).mat_mul(u(${sp(b)}, 2), transpose_a=${ta}, transpose_b=${tb})`);
  add(`matMul ${ta} ${tb} grad`, `gr(([a,b])=>tf.matMul(a,b,${ta},${tb}),[u(${a},1),u(${b},2)])`, `gr(\n    x => x[0].mat_mul(x[1], transpose_a=${ta}, transpose_b=${tb}),\n    [u(${sp(a)}, 1), u(${sp(b)}, 2)],\n  )`);
}
add('matMul batch', '[tf.matMul(u([2,2,3],1),u([2,3,4],2)),tf.matMul(u([1,1,2,3],1),u([2,3,3,4],2))]', '[\n    u([2, 2, 3], 1).mat_mul(u([2, 3, 4], 2)),\n    u([1, 1, 2, 3], 1).mat_mul(u([2, 3, 3, 4], 2)),\n  ]');
add('dot', '[tf.dot(u([3],1),u([3],2)),tf.dot(u([3],1),u([3,2],2)),tf.dot(u([2,3],1),u([3],2)),tf.outerProduct(u([2],1),u([3],2))]', '[\n    u([3], 1).dot(u([3], 2)),\n    u([3], 1).dot(u([3, 2], 2)),\n    u([2, 3], 1).dot(u([3], 2)),\n    u([2], 1).outer_product(u([3], 2)),\n  ]');
for (const [eq, s] of [['ij,jk->ik', '[2,3];[3,4]'], ['ij->', '[2,3]'], ['ij->ji', '[2,3]'], ['i,j->ij', '[2];[3]'], ['bij,bjk->bik', '[2,2,3];[2,3,2]'], ['ij,ij->i', '[2,3];[2,3]'], ['abcd,cde->abe', '[2,1,3,2];[3,2,4]']]) {
  const xs = s.split(';');
  add(`einsum ${eq}`, `tf.einsum("${eq}",${xs.map((x, k) => `u(${x},${k + 1})`).join(',')})`, `@tf.einsum("${eq}", [${xs.map((x, k) => `u(${sp(x)}, ${k + 1})`).join(', ')}])`);
}
add('bandPart', '[tf.linalg.bandPart(u([3,4],1),1,0),tf.linalg.bandPart(u([2,3,3],1),-1,1)]', '[u([3, 4], 1).band_part(1, 0), u([2, 3, 3], 1).band_part(-1, 1)]');
add('gramSchmidt', 'tf.linalg.gramSchmidt(u([2,3],1))', 'u([2, 3], 1).gram_schmidt()');
add('qr', '[...tf.linalg.qr(u([4,3],1)),...tf.linalg.qr(u([4,3],1),true),...tf.linalg.qr(u([2,3,3],2))]', '(\n    u([4, 3], 1).qr(),\n    u([4, 3], 1).qr(full_matrices=true),\n    u([2, 3, 3], 2).qr(),\n  )');

// Neural networks
const P = [['valid', '"valid"', 'Valid'], ['same', '"same"', 'Same'], ['num', '1', 'Num(1)'], ['explicit', '[[0,0],[1,0],[0,2],[0,0]]', 'Explicit([(1, 0), (0, 2)])']];
for (const [n, pj, pm] of P) for (const st of [1, 2]) {
  const c = `strides=[${st}], pad=${pm}`;
  add(`conv2d ${n} ${st}`, `tf.conv2d(u([2,5,6,2],1),u([3,3,2,3],2),${st},${pj})`, `u([2, 5, 6, 2], 1).conv2d(u([3, 3, 2, 3], 2), ${c})`);
  add(`conv2d ${n} ${st} grad`, `gr(([x,w])=>tf.conv2d(x,w,${st},${pj}),[u([1,5,6,2],1),u([3,3,2,2],2)])`, `gr(x => x[0].conv2d(x[1], ${c}), [\n    u([1, 5, 6, 2], 1),\n    u([3, 3, 2, 2], 2),\n  ])`);
  add(`depthwise ${n} ${st}`, `tf.depthwiseConv2d(u([1,5,5,2],1),u([3,2,2,2],2),${st},${pj === '1' ? '"same"' : pj})`, `u([1, 5, 5, 2], 1).depthwise_conv2d(u([3, 2, 2, 2], 2), strides=[${st}], pad=${pj === '1' ? 'Same' : pm})`);
  if (n !== 'num') add(`depthwise ${n} ${st} grad`, `gr(([x,w])=>tf.depthwiseConv2d(x,w,${st},${pj}),[u([1,5,5,2],1),u([3,2,2,2],2)])`, `gr(x => x[0].depthwise_conv2d(x[1], ${c}), [\n    u([1, 5, 5, 2], 1),\n    u([3, 2, 2, 2], 2),\n  ])`);
  add(`maxPool ${n} ${st}`, `tf.maxPool(u([2,5,6,2],1),3,${st},${pj})`, `u([2, 5, 6, 2], 1).max_pool([3], ${c})`);
  add(`maxPool ${n} ${st} grad`, `gr(([x])=>tf.maxPool(x,3,${st},${pj}),[u([1,5,6,2],1)])`, `gr(x => x[0].max_pool([3], ${c}), [u([1, 5, 6, 2], 1)])`);
  add(`avgPool ${n} ${st}`, `tf.avgPool(u([2,5,6,2],1),3,${st},${pj})`, `u([2, 5, 6, 2], 1).avg_pool([3], ${c})`);
}
add('avgPool grad', 'gr(([x])=>tf.avgPool(x,2,1,"valid"),[u([1,4,4,2],1)])', 'gr(x => x[0].avg_pool([2], strides=[1]), [u([1, 4, 4, 2], 1)])');
add('conv2d dilation', 'tf.conv2d(u([1,6,6,1],1),u([2,3,1,2],2),1,"same","NHWC",2)', 'u([1, 6, 6, 1], 1).conv2d(u([2, 3, 1, 2], 2), pad=Same, dilations=[2])');
add('conv2d NCHW', 'tf.conv2d(u([1,2,5,4],1),u([2,2,2,3],2),[2,1],"same","NCHW")', 'u([1, 2, 5, 4], 1).conv2d(u([2, 2, 2, 3], 2), strides=[2, 1], pad=Same, format=ChannelsFirst)');
add('conv2d rounding', '[tf.conv2d(u([5,5,1],1),u([2,2,1,1],2),2,0,"NHWC",1,"floor"),tf.maxPool(u([5,5,1],1),2,2,0,"floor")]', '[\n    u([5, 5, 1], 1).conv2d(u([2, 2, 1, 1], 2), strides=[2], pad=Num(0), rounding=Floor),\n    u([5, 5, 1], 1).max_pool([2], pad=Num(0), rounding=Floor),\n  ]');
add('conv1d', '[tf.conv1d(u([2,7,2],1),u([3,2,2],2),2,"same"),tf.conv1d(u([7,2],1),u([2,2,2],2),1,"valid","NWC",2)]', '[\n    u([2, 7, 2], 1).conv1d(u([3, 2, 2], 2), stride=2, pad=Same),\n    u([7, 2], 1).conv1d(u([2, 2, 2], 2), dilation=2),\n  ]');
add('conv2dTranspose', 'tf.conv2dTranspose(u([1,3,3,2],1),u([3,3,4,2],2),[1,6,6,4],2,"same")', 'u([1, 3, 3, 2], 1).conv2d_transpose(u([3, 3, 4, 2], 2), [1, 6, 6, 4], strides=[2], pad=Same)');
add('conv2dTranspose grad', 'gr(([x,w])=>tf.conv2dTranspose(x,w,[1,6,6,1],2,"same"),[u([1,3,3,2],1),u([3,3,1,2],2)])', 'gr(x => x[0].conv2d_transpose(x[1], [1, 6, 6, 1], strides=[2], pad=Same), [\n    u([1, 3, 3, 2], 1),\n    u([3, 3, 1, 2], 2),\n  ])');
add('separableConv2d', 'tf.separableConv2d(u([1,5,5,2],1),u([3,3,2,2],2),u([1,1,4,2],3),1,"same")', 'u([1, 5, 5, 2], 1).separable_conv2d(u([3, 3, 2, 2], 2), u([1, 1, 4, 2], 3), pad=Same)');
add('conv3d', '[tf.conv3d(u([1,3,4,4,1],1),u([2,2,2,1,2],2),1,"same"),tf.conv3d(u([1,4,4,4,1],1),u([2,2,2,1,1],2),2,"valid")]', '[\n    u([1, 3, 4, 4, 1], 1).conv3d(u([2, 2, 2, 1, 2], 2), pad=Same),\n    u([1, 4, 4, 4, 1], 1).conv3d(u([2, 2, 2, 1, 1], 2), strides=[2]),\n  ]');
add('conv3d grad', 'gr(([x,w])=>tf.conv3d(x,w,1,"same"),[u([1,3,3,3,1],1),u([2,2,2,1,2],2)])', 'gr(x => x[0].conv3d(x[1], pad=Same), [u([1, 3, 3, 3, 1], 1), u([2, 2, 2, 1, 2], 2)])');
add('conv3dTranspose', 'tf.conv3dTranspose(u([1,2,2,2,1],1),u([2,2,2,1,1],2),[1,4,4,4,1],2,"same")', 'u([1, 2, 2, 2, 1], 1).conv3d_transpose(u([2, 2, 2, 1, 1], 2), [1, 4, 4, 4, 1], strides=[2], pad=Same)');
add('pool3d', '[tf.maxPool3d(u([1,3,4,4,2],1),2,2,"same"),tf.avgPool3d(u([1,3,4,4,2],1),2,1,"same")]', '[\n    u([1, 3, 4, 4, 2], 1).max_pool3d([2], pad=Same),\n    u([1, 3, 4, 4, 2], 1).avg_pool3d([2], strides=[1], pad=Same),\n  ]');
add('pool dilation', '[tf.pool(u([1,6,6,1],1),2,"max","valid",2,1),tf.pool(u([1,6,6,1],1),2,"avg","valid",2,1)]', '[\n    u([1, 6, 6, 1], 1).max_pool([2], strides=[1], dilations=[2]),\n    u([1, 6, 6, 1], 1).avg_pool([2], strides=[1], dilations=[2]),\n  ]');
add('maxPoolWithArgmax', '(r=>[r.result,r.indexes])(tf.maxPoolWithArgmax(u([2,4,4,2],1),2,2,"valid",true))', 'u([2, 4, 4, 2], 1).max_pool_with_argmax([2], include_batch_in_index=true)');
add('dilation2d', 'tf.dilation2d(u([1,5,5,2],1),u([2,2,2],2),1,"same",2)', 'u([1, 5, 5, 2], 1).dilation2d(u([2, 2, 2], 2), pad=Same, dilations=[2])');
add('dilation2d grad', 'gr(([x,w])=>tf.dilation2d(x,w,1,"valid"),[u([1,4,4,2],1),u([2,2,2],2)])', 'gr(x => x[0].dilation2d(x[1]), [u([1, 4, 4, 2], 1), u([2, 2, 2], 2)])');
add('batchNorm', 'tf.batchNorm(u([2,2,2,3],1),u([3],2),p([3],3),u([3],4),u([3],5),0.01)', 'u([2, 2, 2, 3], 1).batch_norm(u([3], 2), p([3], 3), offset=u([3], 4), scale=u([3], 5), epsilon=0.01)');
add('batchNorm grad', 'gr(([x,m,v,o,s])=>tf.batchNorm(x,m,v,o,s,0.01),[u([2,2,2,3],1),u([3],2),p([3],3),u([3],4),u([3],5)])', 'gr(\n    x => x[0].batch_norm(x[1], x[2], offset=x[3], scale=x[4], epsilon=0.01),\n    [u([2, 2, 2, 3], 1), u([3], 2), p([3], 3), u([3], 4), u([3], 5)],\n  )');
add('lrn', 'tf.localResponseNormalization(u([1,2,2,6],1),2,1,0.5,0.75)', 'u([1, 2, 2, 6], 1).local_response_normalization(depth_radius=2, bias=1, alpha=0.5, beta=0.75)');
add('lrn grad', 'gr(([x])=>tf.localResponseNormalization(x,2,1,0.5,0.75),[u([1,2,2,6],1)])', 'gr(\n    x => x[0].local_response_normalization(depth_radius=2, bias=1, alpha=0.5, beta=0.75),\n    [u([1, 2, 2, 6], 1)],\n  )');
add('basicLSTMCell', 'tf.basicLSTMCell(1,u([5,8],1),u([8],2),u([2,3],3),u([2,2],4),u([2,2],5))', '@tf.basic_lstm_cell(1, u([5, 8], 1), u([8], 2), u([2, 3], 3), u([2, 2], 4), u([2, 2], 5))');
add('multiRNNCell', '(()=>{const cell=(k)=>(d,c,h)=>tf.basicLSTMCell(1,u([k===1?5:4,8],k),u([8],2),d,c,h);const [c,h]=tf.multiRNNCell([cell(1),cell(6)],u([2,3],3),[u([2,2],4),u([2,2],5)],[u([2,2],6),u([2,2],7)]);return [...c,...h];})()',
  '{\n    let cell = k => (d, c, h) => {\n      @tf.basic_lstm_cell(1, u([if k == 1 { 5 } else { 4 }, 8], k), u([8], 2), d, c, h)\n    }\n    let (c, h) = @tf.multi_rnn_cell([cell(1), cell(6)], u([2, 3], 3), [u([2, 2], 4), u([2, 2], 5)], [u([2, 2], 6), u([2, 2], 7)])\n    c + h\n  }');
add('movingAverage', '[tf.movingAverage(u([3],1),u([3],2),0.6,3),tf.movingAverage(u([3],1),u([3],2),0.6,null,false)]', '[\n    @tf.moving_average(u([3], 1), u([3], 2), 0.6, step=3),\n    @tf.moving_average(u([3], 1), u([3], 2), 0.6),\n  ]');

// Losses
const L = { absoluteDifference: 'absolute_difference', meanSquaredError: 'mean_squared_error', hingeLoss: 'hinge_loss', huberLoss: 'huber_loss', sigmoidCrossEntropy: 'sigmoid_cross_entropy' };
for (const [j, m] of Object.entries(L)) {
  add(j, `[tf.losses.${j}(p([2,3],1),u([2,3],2)),tf.losses.${j}(p([2,3],1),u([2,3],2),i([2,3],3,1))]`, `[\n    @tf.${m}(p([2, 3], 1), u([2, 3], 2)),\n    @tf.${m}(p([2, 3], 1), u([2, 3], 2), weights=i([2, 3], 3, 1)),\n  ]`);
  add(`${j} grad`, `gr(([a])=>tf.losses.${j}(p([2,3],1),a),[u([2,3],2)])`, `gr(x => @tf.${m}(p([2, 3], 1), x[0]), [u([2, 3], 2)])`);
}
for (const [j, m] of [['NONE', 'NoReduction'], ['MEAN', 'Mean'], ['SUM', 'Sum'], ['SUM_BY_NONZERO_WEIGHTS', 'SumByNonzeroWeights']])
  add(`reduction ${j}`, `tf.losses.computeWeightedLoss(u([3,2],1),i([3,1],3,4).cast("float32"),tf.Reduction.${j})`, `@tf.compute_weighted_loss(u([3, 2], 1), weights=i([3, 1], 3, 4).cast(F32), reduction=${m})`);
add('logLoss', 'tf.losses.logLoss(i([4],2,1).cast("float32"),p([4],2).div(2))', '@tf.log_loss(i([4], 2, 1).cast(F32), p([4], 2).div(2.0))');
add('cosineDistance', 'tf.losses.cosineDistance(u([2,3],1),u([2,3],2),1)', '@tf.cosine_distance(u([2, 3], 1), u([2, 3], 2), 1)');
add('softmaxCrossEntropy', '[tf.losses.softmaxCrossEntropy(tf.oneHot(i([3],4,1),4),u([3,4],2)),tf.losses.softmaxCrossEntropy(tf.oneHot(i([3],4,1),4),u([3,4],2),null,0.2)]', '[\n    @tf.softmax_cross_entropy(i([3], 4, 1).one_hot(4), u([3, 4], 2)),\n    @tf.softmax_cross_entropy(i([3], 4, 1).one_hot(4), u([3, 4], 2), label_smoothing=0.2),\n  ]');
add('softmaxCrossEntropy grad', 'gr(([a])=>tf.losses.softmaxCrossEntropy(tf.oneHot(i([3],4,1),4).cast("float32"),a),[u([3,4],2)])', 'gr(x => @tf.softmax_cross_entropy(i([3], 4, 1).one_hot(4), x[0]), [u([3, 4], 2)])');

// Images
for (const [f, m] of [['resizeBilinear', 'resize_bilinear'], ['resizeNearestNeighbor', 'resize_nearest_neighbor']]) {
  for (const [s, o, mo] of [['[5,4]', '', ''], ['[2,2]', '', ''], ['[5,4]', ',true', ', align_corners=true'], ['[5,4]', ',false,true', ', half_pixel_centers=true']]) {
    const mb = `(${sp(s).slice(1, -1)})${mo}`;
    add(`${f} ${s}${o}`, `tf.image.${f}(u([2,3,3,2],1),${s}${o})`, `u([2, 3, 3, 2], 1).${m}(${mb})`);
    if (!o.includes('false')) add(`${f} ${s}${o} grad`, `gr(([x])=>tf.image.${f}(x,${s}${o}),[u([1,3,3,2],1)])`, `gr(x => x[0].${m}(${mb}), [u([1, 3, 3, 2], 1)])`);
  }
}
for (const [j, m] of [['bilinear', 'Bilinear'], ['nearest', 'Nearest']])
  add(`cropAndResize ${j}`, `tf.image.cropAndResize(u([2,4,4,1],1),[[0,0,1,1],[0.2,0.1,0.7,1.2],[0.9,0.8,0.1,0.2]],tf.tensor([0,1,1],[3],"int32"),[3,2],"${j}",9)`, `u([2, 4, 4, 1], 1).crop_and_resize(\n    ${fl('[[0,0,1,1],[0.2,0.1,0.7,1.2],[0.9,0.8,0.1,0.2]]')},\n    @tf.tensor([0, 1, 1]),\n    (3, 2),\n    interpolation=${m},\n    extrapolation_value=9,\n  )`);
add('flipLeftRight', 'tf.image.flipLeftRight(u([1,2,3,2],1))', 'u([1, 2, 3, 2], 1).flip_left_right()');
add('rotate', '[tf.image.rotateWithOffset(u([1,4,4,3],1),0.6),tf.image.rotateWithOffset(u([1,4,4,3],1),-1,[1,2,3],[0.25,0.75])]', '[\n    u([1, 4, 4, 3], 1).rotate_with_offset(0.6),\n    u([1, 4, 4, 3], 1).rotate_with_offset(-1, fill=[1, 2, 3], center=(0.25, 0.75)),\n  ]');
// No coordinate may be a whole number, up to rounding: results jump there.
for (const fm of ['constant', 'reflect', 'wrap', 'nearest']) for (const it of ['nearest', 'bilinear'])
  add(`transform ${fm} ${it}`, `tf.image.transform(u([1,4,4,1],1),[[1.3,0.2,-1.4,-0.1,0.9,-2.2,0.01,0]],"${it}","${fm}",7,[5,5])`, `u([1, 4, 4, 1], 1).transform(\n    ${fl('[[1.3,0.2,-1.4,-0.1,0.9,-2.2,0.01,0]]')},\n    interpolation=${it === 'nearest' ? 'Nearest' : 'Bilinear'},\n    fill_mode=${fm[0].toUpperCase() + fm.slice(1)},\n    fill_value=7,\n    size=(5, 5),\n  )`);
const B = '[[0,0,1,1],[0,0.1,1,1.1],[0,-0.1,1,0.9],[0,10,1,11],[0,10.1,1,11.1],[0,100,1,101]]', S = '[0.9,0.75,0.6,0.95,0.5,0.3]';
const Bm = fl(B);
add('nonMaxSuppression', `tf.image.nonMaxSuppression(${B},${S},4,0.5,0.1)`, `@tf.non_max_suppression(${Bm}, t(${sp(S)}), 4, iou_threshold=0.5, score_threshold=0.1)`);
add('nonMaxSuppressionWithScore', `(r=>[r.selectedIndices,r.selectedScores])(tf.image.nonMaxSuppressionWithScore(${B},${S},6,1,0,0.5))`, `@tf.non_max_suppression_with_score(\n    ${Bm},\n    t(${sp(S)}),\n    6,\n    iou_threshold=1,\n    score_threshold=0,\n    soft_nms_sigma=0.5,\n  )`);
add('nonMaxSuppressionPadded', `(r=>[r.selectedIndices,r.validOutputs])(tf.image.nonMaxSuppressionPadded(${B},${S},5,0.5,0,true))`, `@tf.non_max_suppression_padded(${Bm}, t(${sp(S)}), 5, iou_threshold=0.5, score_threshold=0)`);
add('grayscale', '[tf.image.rgbToGrayscale(p([2,2,3],1)),tf.image.grayscaleToRGB(u([2,2,1],1))]', '[p([2, 2, 3], 1).rgb_to_grayscale(), u([2, 2, 1], 1).grayscale_to_rgb()]');
add('threshold', '[tf.image.threshold(i([4,4,3],256,1).cast("float32"),"binary",false,0.4),tf.image.threshold(i([4,4,1],256,1).cast("float32"),"binary",true,0.6)]', '[\n    i([4, 4, 3], 256, 1).cast(F32).threshold(value=0.4),\n    i([4, 4, 1], 256, 1).cast(F32).threshold(value=0.6, inverted=true),\n  ]');

// Signal
add('fft', '(c=>[tf.real(c),tf.imag(c)])(tf.fft(tf.complex(u([2,8],1),u([2,8],2))))', '{\n    let c = @tf.complex(u([2, 8], 1), u([2, 8], 2)).fft()\n    [c.real(), c.imag()]\n  }');
add('fft odd', '(c=>[tf.real(c),tf.imag(c)])(tf.fft(tf.complex(u([5],1),u([5],2))))', '{\n    let c = @tf.complex(u([5], 1), u([5], 2)).fft()\n    [c.real(), c.imag()]\n  }');
add('ifft', '(c=>[tf.real(c),tf.imag(c)])(tf.ifft(tf.complex(u([2,4],1),u([2,4],2))))', '{\n    let c = @tf.complex(u([2, 4], 1), u([2, 4], 2)).ifft()\n    [c.real(), c.imag()]\n  }');
add('rfft', '(c=>[tf.real(c),tf.imag(c)])(tf.rfft(u([2,8],1)))', '{\n    let c = u([2, 8], 1).rfft()\n    [c.real(), c.imag()]\n  }');
add('irfft', 'tf.irfft(tf.rfft(u([2,8],1)))', 'u([2, 8], 1).rfft().irfft()');
add('stft', '(c=>[tf.real(c),tf.imag(c)])(tf.signal.stft(u([12],1),4,2))', '{\n    let c = u([12], 1).stft(4, 2)\n    [c.real(), c.imag()]\n  }');
add('frame', '[tf.signal.frame(u([7],1),3,2),tf.signal.frame(u([7],1),3,2,true,5),tf.signal.hannWindow(6),tf.signal.hammingWindow(5)]', '[\n    u([7], 1).frame(3, 2),\n    u([7], 1).frame(3, 2, pad_end=true, pad_value=5),\n    @tf.hann_window(6),\n    @tf.hamming_window(5),\n  ]');
add('complex mul', '(c=>[tf.real(c),tf.imag(c),tf.abs(c)])(tf.mul(tf.complex(u([3],1),u([3],2)),tf.complex(u([3],3),u([3],4))))', '{\n    let c = @tf.complex(u([3], 1), u([3], 2)).mul(@tf.complex(u([3], 3), u([3], 4)))\n    [c.real(), c.imag(), c.abs()]\n  }');

// Sparse
add('sparseFillEmptyRows', '(r=>[r.outputIndices,r.outputValues,r.emptyRowIndicator,r.reverseIndexMap])(tf.sparse.sparseFillEmptyRows([[0,0],[1,0],[1,3],[1,4],[3,2],[3,3]],[0,10,13,14,32,33],[5,6],-1))', '{\n    let r = @tf.sparse_fill_empty_rows(\n      @tf.tensor([[0, 0], [1, 0], [1, 3], [1, 4], [3, 2], [3, 3]]),\n      t([0, 10, 13, 14, 32, 33]),\n      @tf.tensor([5, 6]),\n      @tf.scalar(-1),\n    )\n    [r.indices, r.values, r.empty_row_indicator, r.reverse_index_map]\n  }');
add('sparseReshape', '(r=>[r.outputIndices,r.outputShape])(tf.sparse.sparseReshape([[0,0,0],[0,0,1],[0,1,0],[1,0,0],[1,2,3]],[2,3,6],[9,-1]))', '@tf.sparse_reshape(\n    @tf.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 2, 3]]),\n    @tf.tensor([2, 3, 6]),\n    @tf.tensor([9, -1]),\n  )');
add('sparseSegment', '[tf.sparse.sparseSegmentSum(u([3,2],1),tf.tensor([0,1,2],[3],"int32"),tf.tensor([0,0,2],[3],"int32")),tf.sparse.sparseSegmentMean(u([3,2],1),tf.tensor([0,1,2],[3],"int32"),tf.tensor([0,0,1],[3],"int32"))]', '[\n    @tf.sparse_segment_sum(u([3, 2], 1), @tf.tensor([0, 1, 2]), @tf.tensor([0, 0, 2])),\n    @tf.sparse_segment_mean(u([3, 2], 1), @tf.tensor([0, 1, 2]), @tf.tensor([0, 0, 1])),\n  ]');

// Optimizers: five steps on a small regression, starting from the same variable
for (const [n, js, m, tol] of [
  ['sgd', 'tf.train.sgd(0.1)', '@tf.sgd(0.1)'],
  ['momentum', 'tf.train.momentum(0.1,0.9)', '@tf.momentum(0.1, 0.9)'],
  ['nesterov', 'tf.train.momentum(0.1,0.9,true)', '@tf.momentum(0.1, 0.9, nesterov=true)'],
  ['adagrad', 'tf.train.adagrad(0.1)', '@tf.adagrad(0.1)'],
  ['adadelta', 'tf.train.adadelta(0.5)', '@tf.adadelta(learning_rate=0.5)'],
  // tfjs rounds beta^t to 32 bits
  ['adam', 'tf.train.adam(0.1)', '@tf.adam(learning_rate=0.1)', 2e-5],
  ['adamax', 'tf.train.adamax(0.1,0.9,0.999,1e-7,0.1)', '@tf.adamax(learning_rate=0.1, decay=0.1)'],
  ['rmsprop', 'tf.train.rmsprop(0.1,0.9,0.5)', '@tf.rmsprop(0.1, momentum=0.5)'],
  // The sign of epsilon differs, because tfjs has the wrong one.
  ['rmsprop centered', 'tf.train.rmsprop(0.1,0.9,0,1e-12,true)', '@tf.rmsprop(0.1, epsilon=1.0e-12, centered=true)'],
]) add(`optimizer ${n}`, `optimize(${js})`, `optimize(${m})`, tol);

// Strings
const ngrams = (name, data, splits, args, js) => {
  const { separator = '|', widths = [1, 2], left = 'LP', right = 'RP', pad = -1, short = false } = args;
  add(`string_n_grams ${name}`,
    `(r=>[r.nGrams,r.nGramsSplits])(tf.string.stringNGrams(tf.tensor1d(${JSON.stringify(data)},'string'),tf.tensor1d(${JSON.stringify(splits)},'int32'),${JSON.stringify(separator)},${JSON.stringify(widths)},${JSON.stringify(left)},${JSON.stringify(right)},${pad},${short}))`,
    `@tf.string_n_grams(@tf.string_tensor(${JSON.stringify(data)}), @tf.tensor(${JSON.stringify(splits)}), separator=${JSON.stringify(separator)}, widths=${JSON.stringify(widths)}, left_pad=${JSON.stringify(left)}, right_pad=${JSON.stringify(right)}, pad_width=${pad}, preserve_short=${short})`);
};
const letters = ['a', 'b', 'c', 'd', 'e', 'f'];
ngrams('padded', letters, [0, 4, 6], {});
ngrams('wide', letters, [0, 1, 6], { widths: [3, 5] });
ngrams('one pad', letters, [0, 4, 6], { widths: [5], pad: 1 });
ngrams('no pad', letters, [0, 4, 6], { widths: [3], pad: 0 });
ngrams('no pad, short', letters, [0, 4, 6], { widths: [3], pad: 0, short: true });
ngrams('one pad, short', letters, [0, 1, 1, 6], { widths: [6], pad: 1, short: true });
ngrams('several, short', letters, [0, 4, 6], { widths: [3, 4], pad: 0, short: true, separator: '' });
ngrams('empty rows', letters, [0, 0, 4, 4, 6], { widths: [2], pad: 0 });
ngrams('empty rows, padded', letters, [0, 0, 6], { widths: [3], left: 'L', right: 'R' });
const split = (name, input, delimiter, skip) => add(`string_split ${name}`,
  `(r=>[r.indices,r.values,r.shape])(tf.string.stringSplit(${JSON.stringify(input)},${JSON.stringify(delimiter)},${skip}))`,
  `@tf.string_tensor(${JSON.stringify(input)}).string_split(${JSON.stringify(delimiter)}, skip_empty=${skip})`);
split('words', ['hello world', 'a b  c', '', ' x '], ' ', true);
split('words, keep empty', ['hello world', 'a b  c', '', ' x '], ' ', false);
split('several delimiters', ['a,b;c', ';;d', 'e'], ',;', true);
split('several delimiters, keep empty', ['a,b;c', ';;d', 'e'], ',;', false);
split('characters', ['abc', '', 'de'], '', true);
const texts = ['', ...[1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 193].map((n) => 'The quick brown fox jumps over the lazy dog. '.repeat(5).slice(0, n)), 'Grüße, 世界 🌍'];
for (const n of [3, 10, 2147483647]) add(`string_to_hash_bucket_fast ${n}`, `tf.string.stringToHashBucketFast(${JSON.stringify(texts)},${n})`, `@tf.string_tensor(${JSON.stringify(texts)}).string_to_hash_bucket_fast(${n})`);
const replace = (name, pattern, js, mbt, all = true) => add(`regex_replace ${name}`,
  `tf.string.staticRegexReplace(['this   spacing    is  wrong','ab12cd345','','Aa-bB_c'],${JSON.stringify(pattern)},${JSON.stringify(js)},${all})`,
  `@tf.string_tensor(["this   spacing    is  wrong", "ab12cd345", "", "Aa-bB_c"]).regex_replace(${JSON.stringify(pattern)}, ${JSON.stringify(mbt)}, all=${all})`);
replace('all', ' +', ' ', ' ');
replace('first', ' +', ' ', ' ', false);
replace('groups', '([a-z]+)([0-9]+)', '<$2$1$&>', '<\\2\\1\\0>');
replace('punctuation', '[^a-zA-Z0-9\\s]', '', '');
replace('empty match', 'x*', '.', '.');
replace('classes', '[\\d-]+|\\W[^\\D]*', '#', '#');
replace('not a space', '\\S{2,3}', '#', '#');
replace('hexadecimal', '\\x61|[\\x62-\\x64]', '', '');
replace('escaped punctuation', '\\-|\\_|c\\b', '', '');
replace('anchors', '^(.)(.*)$', '$2$1', '\\2\\1');
replace('alternatives', '(\\d)|(\\s)', '[$1]', '[\\1]');

// Ragged tensors
add('ragged_range', '(r=>[r.rtNestedSplits,r.rtDenseValues])(tf.raggedRange(tf.tensor1d([0,5,8,5],"int32"),tf.tensor1d([8,7,8,1],"int32"),tf.tensor1d([2,1,1,-1],"int32")))', '@tf.ragged_range(@tf.tensor([0, 5, 8, 5]), @tf.tensor([8, 7, 8, 1]), @tf.tensor([2, 1, 1, -1]))');
add('ragged_range floats', '(r=>[r.rtNestedSplits,r.rtDenseValues])(tf.raggedRange(tf.scalar(0.5),tf.tensor1d([1.5,0,3]),tf.scalar(0.4)))', '@tf.ragged_range(@tf.scalar(0.5), t([1.5, 0, 3]), @tf.scalar(0.4))');
const gather = (name, splits, values, indices, rank) => add(`ragged gather ${name}`,
  `(r=>[...r.outputNestedSplits,r.outputDenseValues])(tf.raggedGather([${splits.map((s) => `tf.tensor1d(${JSON.stringify(s)},"int32")`)}],${values[0]},${indices[0]},${rank}))`,
  `@tf.Ragged::{ splits: [${splits.map((s) => `@tf.tensor(${JSON.stringify(s)})`)}], values: ${values[1]} }.gather(${indices[1]})`);
const flat = ['tf.tensor1d([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9])', 't([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])'];
const id = (a, shape) => [`tf.tensor(${JSON.stringify(a)},${JSON.stringify(shape)},"int32")`, `@tf.tensor(${JSON.stringify(a)}, shape=${JSON.stringify(shape)})`];
gather('rows', [[0, 3, 3, 7, 9]], flat, id([2, 1, 0, 3, 2], [5]), 1);
gather('matrix of rows', [[0, 3, 3, 7, 9]], flat, id([2, 1, 0, 3], [2, 2]), 2);
gather('two dimensions', [[0, 3, 3, 5], [0, 2, 2, 3, 5, 9]], flat, id([2, 1, 0, 0], [4]), 2);
gather('two dimensions, matrix', [[0, 3, 3, 5], [0, 2, 2, 3, 5, 9]], flat, id([2, 1, 0, 0, 1, 2], [3, 2]), 3);
gather('scalar', [[0, 3, 3, 5], [0, 2, 2, 3, 5, 9]], flat, id([2], []), 1);
gather('rows of vectors', [[0, 1, 4]], ['u([4,3],1)', 'u([4, 3], 1)'], id([1, 1, 0], [3]), 1);
const partition = { FIRST_DIM_SIZE: 'FirstDimSize', VALUE_ROWIDS: 'ValueRowIds', ROW_SPLITS: 'RowSplits' };
const dense = (name, shape, values, def, partitions) => add(`ragged_to_dense ${name}`,
  `tf.raggedTensorToTensor(tf.tensor1d(${JSON.stringify(shape)},"int32"),${values[0]},${def[0]},[${partitions.map(([k, v]) => (k === 'FIRST_DIM_SIZE' ? `tf.scalar(${v},"int32")` : `tf.tensor1d(${JSON.stringify(v)},"int32")`))}],${JSON.stringify(partitions.map((p) => p[0]))})`,
  `@tf.ragged_to_dense(${values[1]}, [${partitions.map(([k, v]) => `(${partition[k]}, @tf.tensor(${JSON.stringify(v)}))`)}], shape=${JSON.stringify(shape)}, default_value=${def[1]})`);
const zero = ['tf.scalar(1.5)', '@tf.scalar(1.5)'];
const ids = [['FIRST_DIM_SIZE', 4], ['VALUE_ROWIDS', [0, 0, 0, 2, 2, 2, 2, 3, 3]]];
dense('row ids', [4, 4], flat, zero, ids);
dense('cropped', [3, 2], flat, zero, ids);
dense('enlarged', [5, 6], flat, zero, ids);
dense('row splits', [-1, -1], flat, zero, [['ROW_SPLITS', [0, 3, 3, 7, 9]]]);
dense('two dimensions', [-1, -1, -1], flat, zero, [['ROW_SPLITS', [0, 3, 3, 5]], ['ROW_SPLITS', [0, 2, 2, 3, 5, 9]]]);
dense('two dimensions, cropped', [4, 2, 3], flat, zero, [['FIRST_DIM_SIZE', 3], ['VALUE_ROWIDS', [0, 0, 0, 2, 2]], ['VALUE_ROWIDS', [0, 0, 2, 3, 3, 4, 4, 4, 4]]]);

module.exports = cases;
