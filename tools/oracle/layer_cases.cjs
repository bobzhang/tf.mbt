// Pairs of equivalent models: [name, tfjs, MoonBit].
//
// Shared helpers, besides those of cases.cjs:
//   g(seed), o(seed)             glorot_uniform and orthogonal initializers with a seed
//   run(shape, layers)           the output of a sequential model for u([3, ...shape], 1)
//   train(shape, layers, y, ...) losses and metrics of training, evaluation, and the final prediction
const cases = [];
const add = (...c) => cases.push(c);
const layer = (name, shape, js, mbt) =>
  add(name, `run([${shape}],[${js}])`, `run([${shape.join(', ')}], [${mbt}])`);
const act = [['elu', 'Elu'], ['relu', 'Relu'], ['relu6', 'Relu6'], ['selu', 'Selu'], ['sigmoid', 'Sigmoid'], ['hardSigmoid', 'HardSigmoid'], ['softplus', 'Softplus'], ['softsign', 'Softsign'], ['tanh', 'Tanh'], ['softmax', 'Softmax'], ['logSoftmax', 'LogSoftmax'], ['swish', 'Swish'], ['mish', 'Mish'], ['gelu', 'Gelu']];
for (const [j, m] of act) layer(`activation ${j}`, [4], `L.activation({activation:"${j}"})`, `@layers.activation(${m})`);
layer('dense', [4], 'L.dense({units:3,activation:"tanh",kernelInitializer:g(1),biasInitializer:"ones"})', '@layers.dense(3, activation=Tanh, kernel_initializer=g(1), bias_initializer=@layers.ones())');
layer('dense 3D', [2, 4], 'L.dense({units:3,useBias:false,kernelInitializer:g(1)})', '@layers.dense(3, use_bias=false, kernel_initializer=g(1))');
layer('orthogonal', [4], 'L.dense({units:2,kernelInitializer:o(5)}),L.dense({units:3,kernelInitializer:o(6)})', '@layers.dense(2, kernel_initializer=o(5)), @layers.dense(3, kernel_initializer=o(6))');
for (const [j, m] of [['glorotNormal', 'glorot_normal'], ['heNormal', 'he_normal'], ['heUniform', 'he_uniform'], ['leCunNormal', 'lecun_normal'], ['leCunUniform', 'lecun_uniform']])
  layer(`initializer ${j}`, [4], `L.dense({units:3,kernelInitializer:tf.initializers.${j}({seed:3})})`, `@layers.dense(3, kernel_initializer=@layers.${m}(seed=3))`);
layer('shapes', [2, 3], 'L.permute({dims:[2,1]}),L.reshape({targetShape:[2,3]}),L.flatten(),L.repeatVector({n:2})', '@layers.permute([2, 1]), @layers.reshape([2, 3]), @layers.flatten(), @layers.repeat_vector(2)');
layer('advanced activations', [4], 'L.leakyReLU(),L.elu(),L.reLU({maxValue:1}),L.prelu({alphaInitializer:"ones"}),L.thresholdedReLU({theta:0.3}),L.softmax()', '@layers.leaky_relu(), @layers.elu(), @layers.relu(max_value=1), @layers.prelu(alpha_initializer=@layers.ones()), @layers.thresholded_relu(theta=0.3), @layers.softmax()');
layer('embedding', [4], 'L.reLU(),L.embedding({inputDim:3,outputDim:2,embeddingsInitializer:g(1)})', '@layers.relu(), @layers.embedding(3, 2, initializer=g(1))');
layer('conv2d', [7, 7, 2], 'L.conv2d({filters:3,kernelSize:3,padding:"same",strides:2,activation:"relu",kernelInitializer:g(1)}),L.conv2d({filters:2,kernelSize:[2,3],kernelInitializer:g(2)})', '@layers.conv2d(3, [3], pad=Same, strides=[2], activation=Relu, kernel_initializer=g(1)), @layers.conv2d(2, [2, 3], kernel_initializer=g(2))');
layer('conv1d', [7, 2], 'L.conv1d({filters:3,kernelSize:3,dilationRate:2,kernelInitializer:g(1)}),L.maxPooling1d({poolSize:2}),L.globalAveragePooling1d({})', '@layers.conv1d(3, 3, dilation=2, kernel_initializer=g(1)), @layers.max_pooling1d(), @layers.global_average_pooling1d()');
layer('conv3d', [4, 4, 4, 1], 'L.conv3d({filters:2,kernelSize:2,kernelInitializer:g(1)}),L.maxPooling3d({poolSize:[2,2,2],strides:[1,1,1]})', '@layers.conv3d(2, [2], kernel_initializer=g(1)), @layers.max_pooling3d(strides=[1])');
for (const [j, m] of [['same', 'Same'], ['valid', 'Valid']])
  layer(`conv2dTranspose ${j}`, [3, 3, 2], `L.conv2dTranspose({filters:2,kernelSize:3,strides:2,padding:"${j}",kernelInitializer:g(1)})`, `@layers.conv2d_transpose(2, [3], strides=[2], pad=${m}, kernel_initializer=g(1))`);
// tfjs uses the depthwise initializer for the pointwise kernel, too
layer('depthwise', [5, 5, 2], 'L.depthwiseConv2d({kernelSize:3,depthMultiplier:2,depthwiseInitializer:g(1)}),L.separableConv2d({filters:3,kernelSize:2,depthwiseInitializer:g(2),pointwiseInitializer:g(2)})', '@layers.depthwise_conv2d([3], depth_multiplier=2, depthwise_initializer=g(1)), @layers.separable_conv2d(3, [2], depthwise_initializer=g(2), pointwise_initializer=g(2))');
layer('pooling', [6, 6, 2], 'L.maxPooling2d({poolSize:3,strides:1,padding:"same"}),L.averagePooling2d({poolSize:2}),L.globalMaxPooling2d({})', '@layers.max_pooling2d(pool_size=[3], strides=[1], pad=Same), @layers.average_pooling2d(), @layers.global_max_pooling2d()');
layer('resizing', [3, 3, 1], 'L.zeroPadding2d({padding:[[1,0],[0,2]]}),L.cropping2D({cropping:[[1,1],[0,1]]}),L.upSampling2d({size:[2,3]})', '@layers.zero_padding2d(rows=(1, 0), columns=(0, 2)), @layers.cropping2d(rows=(1, 1), columns=(0, 1)), @layers.up_sampling2d(size=(2, 3))');
layer('batchNormalization inference', [4], 'L.batchNormalization({gammaInitializer:g(1),betaInitializer:g(2)})', '@layers.batch_normalization(gamma_initializer=g(1), beta_initializer=g(2))');
layer('layerNormalization', [2, 4], 'L.layerNormalization({gammaInitializer:g(1),betaInitializer:g(2)})', '@layers.layer_normalization(gamma_initializer=g(1), beta_initializer=g(2))');
const rnn = [['simpleRNN', 'simple_rnn'], ['gru', 'gru'], ['lstm', 'lstm']];
for (const [j, m] of rnn) {
  const init = 'kernelInitializer:g(1),recurrentInitializer:o(2),biasInitializer:g(3)', mi = 'kernel_initializer=g(1), recurrent_initializer=o(2), bias_initializer=g(3)';
  layer(j, [4, 2], `L.${j}({units:3,${init}})`, `@layers.${m}(3, ${mi})`);
  layer(`${j} sequences`, [4, 2], `L.${j}({units:3,returnSequences:true,goBackwards:true,${init}})`, `@layers.${m}(3, return_sequences=true, go_backwards=true, ${mi})`);
  for (const seq of [false, true]) layer(`bidirectional ${j} ${seq}`, [4, 2], `L.bidirectional({layer:L.${j}({units:3,returnSequences:${seq},${init}}),mergeMode:"concat"})`, `@layers.bidirectional(back => @layers.${m}(3, go_backwards=back, return_sequences=${seq}, ${mi}))`);
}
layer('timeDistributed', [4, 2], 'L.timeDistributed({layer:L.dense({units:3,kernelInitializer:g(1)})})', '@layers.time_distributed(@layers.dense(3, kernel_initializer=g(1)))');

for (const [j, m] of [['add', 'add()'], ['multiply', 'multiply()'], ['average', 'average()'], ['maximum', 'maximum()'], ['minimum', 'minimum()'], ['concatenate', 'concatenate()']])
  add(`merge ${j}`, `merge([[2,3],[2,3]],L.${j}())`, `merge([[2, 3], [2, 3]], @layers.${m})`);
for (const [a, b, ax] of [['4', '4', [1, 1]], ['2,3', '4,3', [2, 2]], ['2,3', '2,4', [1, 1]], ['2,3', '2', [1, 1]]])
  for (const n of [false, true])
    add(`dot ${a} ${b} ${ax} ${n}`, `merge([[${a}],[${b}]],L.dot({axes:[${ax}],normalize:${n}}))`, `merge([[${a}], [${b}]], @layers.dot((${ax}), normalize=${n}))`);

const D = (u, s, a) => [`L.dense({units:${u},activation:"${a.toLowerCase()}",kernelInitializer:g(${s})})`, `@layers.dense(${u}, activation=${a}, kernel_initializer=g(${s}))`];
const train = (name, shape, layers, y, opt, loss, metrics, more = ['', '']) =>
  add(`fit ${name}`, `train([${shape}],[${layers.map((l) => l[0])}],${y[0]},${opt[0]},${loss[0]},[${metrics.map((m) => `"${m[0]}"`)}]${more[0]})`,
    `train(\n    [${shape.join(', ')}],\n    [${layers.map((l) => l[1]).join(', ')}],\n    ${y[1]},\n    ${opt[1]},\n    ${loss[1]},\n    [${metrics.map((m) => m[1]).join(', ')}],${more[1]}\n  )`, 2e-5);
const SGD = ['tf.train.sgd(0.1)', '@tf.sgd(0.1)'];
const prob = ['tf.softmax(u([10,2],7))', 'u([10, 2], 7).softmax()'], real = ['u([10,2],7)', 'u([10, 2], 7)'], bin = ['i([10,2],2,7).cast("float32")', 'i([10, 2], 2, 7).cast(F32)'];
for (const [j, m, y, a] of [
  ['meanSquaredError', 'MeanSquaredError', real, 'Linear'], ['meanAbsoluteError', 'MeanAbsoluteError', real, 'Linear'], ['meanAbsolutePercentageError', 'MeanAbsolutePercentageError', prob, 'Sigmoid'],
  ['meanSquaredLogarithmicError', 'MeanSquaredLogarithmicError', prob, 'Sigmoid'], ['hinge', 'Hinge', real, 'Tanh'], ['squaredHinge', 'SquaredHinge', real, 'Tanh'], ['categoricalHinge', 'CategoricalHinge', prob, 'Tanh'],
  ['logcosh', 'LogCosh', real, 'Linear'], ['categoricalCrossentropy', 'CategoricalCrossentropy', prob, 'Softmax'], ['binaryCrossentropy', 'BinaryCrossentropy', bin, 'Sigmoid'],
  ['kullbackLeiblerDivergence', 'KullbackLeiblerDivergence', prob, 'Softmax'], ['poisson', 'Poisson', prob, 'Sigmoid'], ['cosineProximity', 'CosineProximity', real, 'Linear'],
]) train(j, [3], [D(4, 1, 'Tanh'), D(2, 2, a)], y, SGD, [`"${j}"`, m], []);
train('accuracy categorical', [3], [D(2, 2, 'Softmax')], ['tf.oneHot(i([10],2,7),2).cast("float32")', 'i([10], 2, 7).one_hot(2).cast(F32)'], SGD, ['"categoricalCrossentropy"', 'CategoricalCrossentropy'], [['accuracy', 'Accuracy']]);
train('accuracy sparse', [3], [D(4, 1, 'Relu'), D(3, 2, 'Softmax')], ['i([10,1],3,7).cast("float32")', 'i([10, 1], 3, 7).cast(F32)'], ['tf.train.momentum(0.1,0.9)', '@tf.momentum(0.1, 0.9)'], ['"sparseCategoricalCrossentropy"', 'SparseCategoricalCrossentropy'], [['accuracy', 'Accuracy']]);
train('accuracy binary', [3], [D(1, 2, 'Sigmoid')], ['i([10,1],2,7).cast("float32")', 'i([10, 1], 2, 7).cast(F32)'], SGD, ['"binaryCrossentropy"', 'BinaryCrossentropy'], [['accuracy', 'Accuracy'], ['mse', 'LossMetric("mse", MeanSquaredError)']]);
train('batchNormalization', [3], [D(4, 1, 'Linear'), ['L.batchNormalization({momentum:0.8})', '@layers.batch_normalization(momentum=0.8)'], D(2, 2, 'Tanh')], real, SGD, ['"meanSquaredError"', 'MeanSquaredError'], []);
train('regularizers', [3], [['L.dense({units:2,kernelInitializer:g(2),kernelRegularizer:tf.regularizers.l1l2({l1:0.02,l2:0.03}),biasRegularizer:tf.regularizers.l2({l2:0.1})})',
  '@layers.dense(\n        2,\n        kernel_initializer=g(2),\n        kernel_regularizer=@layers.l1_l2(l1=0.02, l2=0.03),\n        bias_regularizer=@layers.l2(rate=0.1),\n      )']], real, SGD, ['"meanSquaredError"', 'MeanSquaredError'], []);
train('lstm', [4, 2], [['L.lstm({units:3,kernelInitializer:g(1),recurrentInitializer:o(2)})', '@layers.lstm(3, kernel_initializer=g(1), recurrent_initializer=o(2))'], D(2, 2, 'Linear')], real, SGD, ['"meanSquaredError"', 'MeanSquaredError'], []);
train('convolution', [6, 6, 1], [['L.conv2d({filters:3,kernelSize:3,activation:"relu",kernelInitializer:g(1)})', '@layers.conv2d(3, [3], activation=Relu, kernel_initializer=g(1))'], ['L.maxPooling2d({poolSize:2})', '@layers.max_pooling2d()'], ['L.flatten()', '@layers.flatten()'], D(2, 2, 'Softmax')], prob, SGD, ['"categoricalCrossentropy"', 'CategoricalCrossentropy'], []);

// Preprocessing. The layers work on images without a batch, too.
const direct = (name, js, input, mbt, inputs) => add(name, `${js}.apply(${input})`, `@layers.${mbt}.call(${inputs}, training=true)`);
const image = (s, k = 1) => [`u([${s}],${k})`, `[u([${s.join(', ')}], ${k})]`];
for (const [mode, m] of [['bilinear', 'Bilinear'], ['nearest', 'Nearest']]) {
  direct(`resizing ${mode}`, `L.resizing({height:5,width:4,interpolation:"${mode}"})`, image([2, 3, 6, 2])[0], `resizing(5, 4, interpolation=${m})`, image([2, 3, 6, 2])[1]);
  direct(`resizing ${mode} without corners`, `L.resizing({height:5,width:4,interpolation:"${mode}",cropToAspectRatio:true})`, image([3, 6, 2])[0], `resizing(5, 4, interpolation=${m}, align_corners=false)`, image([3, 6, 2])[1]);
  direct(`randomWidth ${mode}`, `L.randomWidth({factor:[-0.4,0.9],interpolation:"${mode}",seed:3})`, image([2, 3, 6, 2])[0], `random_width((-0.4, 0.9), interpolation=${m}, seed=3)`, image([2, 3, 6, 2])[1]);
}
for (const [h, w] of [[4, 3], [3, 3], [2, 5], [8, 7], [10, 9], [9, 5]])
  direct(`centerCrop ${h} ${w}`, `L.centerCrop({height:${h},width:${w}})`, image([2, 8, 7, 2])[0], `center_crop(${h}, ${w})`, image([2, 8, 7, 2])[1]);
direct('centerCrop image', 'L.centerCrop({height:2,width:2})', 'i([4,5,1],9,1)', 'center_crop(2, 2)', '[i([4, 5, 1], 9, 1)]');
for (const [mode, m] of [['oneHot', 'OneHot'], ['multiHot', 'MultiHot'], ['count', 'Count']]) {
  // tfjs counts here, although the values should be 0 or 1.
  if (mode !== 'multiHot') direct(`categoryEncoding ${mode}`, `L.categoryEncoding({numTokens:5,outputMode:"${mode}"})`, 'i([6],5,1)', `category_encoding(5, output_mode=${m})`, '[i([6], 5, 1)]');
  const s = mode === 'oneHot' ? [4, 1] : [4, 3];
  direct(`categoryEncoding ${mode} batch`, `L.categoryEncoding({numTokens:5,outputMode:"${mode}"})`, `i([${s}],5,1).cast("float32")`, `category_encoding(5, output_mode=${m})`, `[i([${s.join(', ')}], 5, 1).cast(F32)]`);
}
add('categoryEncoding weights', 'L.categoryEncoding({numTokens:5,outputMode:"count"}).apply(i([4,3],5,1),{countWeights:u([4,3],2)})', '@layers.category_encoding(5, output_mode=Count).call([\n    i([4, 3], 5, 1),\n    u([4, 3], 2),\n  ])');

// Attention and transformers
for (const [eq, input, out, bias] of [
  ['ab,bc->ac', [3], [4], null], ['ab,bc->ac', [3], [4], 'c'], ['abc,cd->abd', [4, 3], [null, 5], 'd'], ['abc,cde->abde', [4, 3], [null, 2, 5], 'de'],
  ['abc,cde->abde', [4, 3], [null, 2, 5], 'd'], ['abcd,cde->abe', [2, 3, 4], [null, 5], 'e'], ['abc,bcd->ad', [4, 3], [5], 'd'],
]) {
  const [js, mbt] = bias && bias.length > 1 ? ['g(2)', 'g(2)'] : ['"ones"', '@layers.ones()'];
  layer(`einsumDense ${eq} ${bias}`, input,
    `new EinsumDense({equation:"${eq}",outputShape:${JSON.stringify(out)},biasAxes:${JSON.stringify(bias)},activation:"tanh",kernelInitializer:g(1),biasInitializer:${js}})`,
    `@layers.einsum_dense("${eq}", [${out.map((d) => d ?? -1).join(', ')}], ${bias ? `bias_axes="${bias}", ` : ''}activation=Tanh, kernel_initializer=g(1), bias_initializer=${mbt})`);
}
const attention = (name, args, margs, shapes, kwargs = '', extra = '') =>
  add(`multiHeadAttention ${name}`,
    `(()=>{const [query,value,key]=[${shapes.map((s, k) => `u([${s}],${k + 1})`)}];
      return new MultiHeadAttention({kernelInitializer:g(1),biasInitializer:"ones",${args}}).callAndReturnAttentionScores(query,{value,key,${kwargs}});})()`,
    `@layers.multi_head_attention(${margs}, return_attention_scores=true, kernel_initializer=g(1), bias_initializer=@layers.ones()).call_multi([${shapes.map((s, k) => `u([${s.join(', ')}], ${k + 1})`).join(', ')}${extra}])`, 1e-5);
const q3 = [2, 5, 6], v3 = [2, 4, 6];
attention('basic', 'numHeads:2,keyDim:3', '2, 3', [q3, v3]);
attention('one position', 'numHeads:3,keyDim:2', '3, 2', [[1, 1, 6], [1, 4, 6]]);
attention('key', 'numHeads:2,keyDim:3,valueDim:4,useBias:false', '2, 3, value_dim=4, use_bias=false', [q3, v3, [2, 4, 3]]);
attention('output shape', 'numHeads:2,keyDim:3,outputShape:[3,2]', '2, 3, output_shape=[3, 2]', [q3, v3]);
attention('causal', 'numHeads:2,keyDim:3', '2, 3, use_causal_mask=true', [q3, v3], 'useCausalMask:true');
attention('mask', 'numHeads:2,keyDim:3', '2, 3, attention_mask=true', [q3, v3], 'attentionMask:i([2,5,4],2,9)', ', i([2, 5, 4], 2, 9)');
attention('masks', 'numHeads:2,keyDim:3', '2, 3, attention_mask=true, use_causal_mask=true', [q3, v3], 'attentionMask:i([2,5,4],2,9),useCausalMask:true', ', i([2, 5, 4], 2, 9)');
attention('images', 'numHeads:2,keyDim:3', '2, 3', [[2, 3, 2, 4], [2, 2, 3, 4]]);
attention('one axis', 'numHeads:2,keyDim:3,attentionAxes:[2]', '2, 3, attention_axes=[2]', [[2, 3, 2, 4], [2, 3, 4, 4]]);
attention('axes', 'numHeads:2,keyDim:3,attentionAxes:[1,3]', '2, 3, attention_axes=[1, 3]', [[2, 2, 3, 2, 4], [2, 3, 3, 1, 4]]);
layer('positionEmbedding', [3, 4], 'new PositionEmbedding({sequenceLength:5,initializer:g(1)})', '@layers.position_embedding(5, initializer=g(1))');
add('positionEmbedding start', 'new PositionEmbedding({sequenceLength:5,initializer:g(1)}).apply(u([2,3,4],1),{startIndex:2})', '@layers.position_embedding(5, initializer=g(1), start_index=2).call([\n    u([2, 3, 4], 1),\n  ])');
for (const first of [false, true]) for (const [mask, js, mbt, extra] of [
  ['', '{useCausalMask:true}', '', ''], ['without mask', '{}', ', use_causal_mask=false', ''],
  ['padding', '{decoderPaddingMask:i([2,4],2,9)}', ', use_causal_mask=false, padding_mask=true', ', i([2, 4], 2, 9)'],
  ['masks', '{decoderPaddingMask:i([2,4],2,9),decoderAttentionMask:i([2,4,4],2,8),useCausalMask:true}', ', padding_mask=true, attention_mask=true', ', i([2, 4], 2, 9), i([2, 4, 4], 2, 8)'],
])
  add(`transformerDecoder ${first} ${mask}`, `decoder({intermediateDim:5,numHeads:2,activation:"gelu",normalizeFirst:${first},layerNormEpsilon:0.01},[2,4,6]).apply(u([2,4,6],1),${js})`,
    `decoder(@layers.TransformerDecoder::new(5, 2, activation=Gelu, normalize_first=${first}, layer_norm_epsilon=0.01${mbt}), [u([2, 4, 6], 1)${extra}])`, 1e-5);
// Small results of sums with much larger terms.
add('transformerDecoder steps', 'steps({intermediateDim:5,numHeads:2,normalizeFirst:true},[2,4,6])', 'steps(@layers.TransformerDecoder::new(5, 2, normalize_first=true), [2, 4, 6])', 3e-5);
const classWeight = [',{classWeight:{0:0.5,1:2,2:3}}', '\n    class_weights=[{ 0: 0.5, 1: 2, 2: 3 }],'];
train('class weights', [3], [D(4, 1, 'Tanh'), D(3, 2, 'Softmax')], ['tf.oneHot(i([10],3,7),3).cast("float32")', 'i([10], 3, 7).one_hot(3).cast(F32)'], SGD, ['"categoricalCrossentropy"', 'CategoricalCrossentropy'], [['accuracy', 'Accuracy']], classWeight);
train('class weights of probabilities', [3], [D(3, 2, 'Softmax')], ['tf.softmax(u([10,3],7))', 'u([10, 3], 7).softmax()'], SGD, ['"kullbackLeiblerDivergence"', 'KullbackLeiblerDivergence'], [], classWeight);
train('class weights of numbers', [3], [D(3, 2, 'Softmax')], ['i([10,1],3,7).cast("float32")', 'i([10, 1], 3, 7).cast(F32)'], SGD, ['"sparseCategoricalCrossentropy"', 'SparseCategoricalCrossentropy'], [], classWeight);
for (const [js, mbt] of [
  ['', ''], ['patience:2', 'patience=2'], ['patience:3,minDelta:0.4', 'patience=3, min_delta=0.4'], ['patience:2,mode:"max"', 'patience=2, goal=Largest'], ['patience:2,minDelta:-0.3,mode:"max"', 'patience=2, min_delta=-0.3, goal=Largest'],
  ['patience:2,monitor:"val_acc"', 'patience=2, monitor="val_acc"'], ['patience:2,monitor:"val_acc",mode:"min"', 'patience=2, monitor="val_acc", goal=Smallest'], ['patience:3,baseline:-1.2', 'patience=3, baseline=-1.2'],
]) for (const seed of [1, 2, 3])
  add(`earlyStopping ${js.replace(/"/g, '')} ${seed}`, `stops({${js}},u([12],${seed}))`, `stops(@layers.early_stopping(${mbt}), ${js.includes('val_acc') ? '"val_acc"' : '"val_loss"'}, u([12], ${seed}))`);
module.exports = cases;
