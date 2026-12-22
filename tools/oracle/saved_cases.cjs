// Models that tfjs saves and the port loads: [name, tfjs code for the model].
// `chain(shape, layers, more)` is a sequential model.
const cases = [];
const add = (...c) => cases.push(c);
const init = 'kernelInitializer:g(1),biasInitializer:g(9)';
add('dense and options', `chain([4],[
  L.dense({units:3,activation:"relu",${init},kernelRegularizer:L2.l1l2({l1:0.1,l2:0.2}),biasRegularizer:L2.l2({l2:0.3}),kernelConstraint:C.maxNorm({maxValue:3,axis:0}),biasConstraint:C.nonNeg()}),
  L.batchNormalization({momentum:0.9,epsilon:0.01,gammaInitializer:g(2),betaInitializer:g(3),movingVarianceInitializer:tf.initializers.constant({value:2}),gammaConstraint:C.unitNorm({axis:0})}),
  L.dropout({rate:0.3,seed:3,noiseShape:[null,3]}),L.gaussianNoise({stddev:0.1}),L.gaussianDropout({rate:0.1}),L.alphaDropout({rate:0.1}),
  L.dense({units:2,activation:"logSoftmax",useBias:false,trainable:false,kernelInitializer:tf.initializers.randomUniform({minval:-1,maxval:1,seed:4}),kernelConstraint:C.minMaxNorm({minValue:0.1,maxValue:0.9,rate:0.5,axis:0})})])`);
add('activations', `chain([4],["elu","relu6","selu","hardSigmoid","softplus","softsign","swish","mish","gelu","gelu_new"].map((activation)=>L.activation({activation})))`);
add('advanced activations', `chain([2,4],[L.leakyReLU({alpha:0.2}),L.elu({}),L.reLU({maxValue:1.5}),L.prelu({alphaInitializer:"ones",sharedAxes:[1]}),L.thresholdedReLU({theta:0.1}),L.softmax({axis:-1}),L.layerNormalization({epsilon:0.01,gammaInitializer:g(1)})])`);
add('shapes', `chain([2,3],[L.permute({dims:[2,1]}),L.reshape({targetShape:[2,3]}),L.spatialDropout1d({rate:0.1,seed:1}),L.reshape({targetShape:[3,2]}),L.flatten(),L.repeatVector({n:2}),L.rescaling({scale:2,offset:1})])`);
add('conv2d', `chain([9,9,2],[
  L.zeroPadding2d({padding:[[1,0],[0,2]]}),L.conv2d({filters:3,kernelSize:3,padding:"same",strides:2,activation:"tanh",${init}}),
  L.conv2dTranspose({filters:2,kernelSize:3,strides:2,padding:"same",${init}}),L.cropping2D({cropping:[[1,1],[0,1]]}),
  L.depthwiseConv2d({kernelSize:3,depthMultiplier:2,depthwiseInitializer:g(4),padding:"same"}),L.maxPooling2d({poolSize:2,strides:1}),
  L.separableConv2d({filters:3,kernelSize:2,depthwiseInitializer:g(2)}),L.upSampling2d({size:[2,3]}),L.averagePooling2d({poolSize:[2,3]}),L.globalAveragePooling2d({})])`);
add('conv2d channels first', `chain([2,9,8],[
  L.zeroPadding2d({padding:[[1,0],[0,2]],dataFormat:"channelsFirst"}),L.conv2d({filters:3,kernelSize:3,dilationRate:2,activation:"tanh",dataFormat:"channelsFirst",${init}}),
  L.conv2dTranspose({filters:2,kernelSize:2,strides:2,dataFormat:"channelsFirst",${init}}),L.cropping2D({cropping:[[1,0],[0,1]],dataFormat:"channelsFirst"}),
  L.maxPooling2d({poolSize:2,strides:1,dataFormat:"channelsFirst"}),L.averagePooling2d({poolSize:2,dataFormat:"channelsFirst"}),L.upSampling2d({size:[2,1],dataFormat:"channelsFirst"}),L.flatten({dataFormat:"channelsFirst"})])`);
add('global pooling channels first', `chain([2,5,4],[L.globalMaxPooling2d({dataFormat:"channelsFirst"})])`);
add('conv1d', `chain([9,2],[L.conv1d({filters:3,kernelSize:3,padding:"same",activation:"relu",${init}}),L.maxPooling1d({poolSize:2}),L.averagePooling1d({poolSize:2,strides:1}),L.globalMaxPooling1d({})])`);
add('conv1d average', `chain([9,2],[L.conv1d({filters:3,kernelSize:3,dilationRate:2,${init}}),L.globalAveragePooling1d({})])`);
add('conv3d', `chain([4,4,4,1],[L.conv3d({filters:2,kernelSize:2,${init}}),L.maxPooling3d({poolSize:2,strides:1}),L.averagePooling3d({poolSize:[1,2,2]}),L.conv3dTranspose({filters:1,kernelSize:2,strides:2,${init}})])`);
const rnnInit = 'kernelInitializer:g(1),recurrentInitializer:o(2),biasInitializer:g(3)';
for (const r of ['simpleRNN', 'gru', 'lstm']) {
  add(`${r}`, `chain([4,2],[L.${r}({units:3,returnSequences:true,goBackwards:true,dropout:0.1,recurrentDropout:0.1,${rnnInit}}),L.${r}({units:2,recurrentConstraint:"unitNorm",${rnnInit}})])`);
  add(`${r} masked`, `chain([5,2],[L.masking({maskValue:0}),L.dense({units:2,${init}}),L.${r}({units:3,returnSequences:true,${rnnInit}}),L.${r}({units:2,goBackwards:true,${rnnInit}})],{input:gap})`);
  add(`${r} state`, `(()=>{const x=layers.input({shape:[4,2]}),z=layers.input({shape:[3,2]});
    const [y,...s]=L.${r}({units:3,returnState:true,${rnnInit}}).apply(x);
    const w=L.${r}({units:3,returnSequences:true,${rnnInit}}).apply([z,...s]);return layers.model({inputs:[x,z],outputs:[y,w,s[s.length-1]]});})()`);
  add(`${r} stateful`, `chain(null,[L.${r}({units:3,stateful:true,batchInputShape:[2,4,2],${rnnInit}})],{calls:2})`);
  for (const mergeMode of ['concat', 'sum', 'mul', 'ave'])
    add(`bidirectional ${r} ${mergeMode}`, `chain([4,2],[L.bidirectional({layer:L.${r}({units:3,returnSequences:${mergeMode !== 'sum'},${rnnInit}}),mergeMode:"${mergeMode}"})])`);
}
add('bidirectional separate', `(()=>{const x=layers.input({shape:[4,2]});return layers.model({inputs:x,outputs:L.bidirectional({layer:L.gru({units:3,returnSequences:true,returnState:true,${rnnInit}}),mergeMode:null}).apply(x)});})()`);
add('bidirectional masked', `chain([5,2],[L.masking({maskValue:0}),L.bidirectional({layer:L.lstm({units:3,returnSequences:true,${rnnInit}}),mergeMode:"concat"})],{input:gap})`);
add('stacked cells', `chain([4,2],[L.rnn({cell:[L.simpleRNNCell({units:3,${rnnInit}}),L.gruCell({units:4,${rnnInit}}),L.lstmCell({units:2,unitForgetBias:true,${rnnInit}})],returnSequences:true}),L.rnn({cell:L.lstmCell({units:2,${rnnInit}})})])`);
add('stacked cells state', `(()=>{const x=layers.input({shape:[4,2]});return layers.model({inputs:x,outputs:L.rnn({cell:[L.gruCell({units:4,${rnnInit}}),L.lstmCell({units:2,${rnnInit}})],returnState:true}).apply(x)});})()`);
add('convLstm2d', `chain([3,6,5,2],[L.convLstm2d({filters:2,kernelSize:3,returnSequences:true,padding:"same",${rnnInit}}),L.convLstm2d({filters:3,kernelSize:[2,3],strides:2,${rnnInit}})])`);
add('convLstm2d channels first', `(()=>{const x=layers.input({shape:[3,2,6,5]});return layers.model({inputs:x,outputs:L.convLstm2d({filters:3,kernelSize:3,returnSequences:true,returnState:true,dataFormat:"channelsFirst",${rnnInit}}).apply(x)});})()`);
add('timeDistributed', `chain([4,3,2],[L.timeDistributed({layer:L.conv1d({filters:2,kernelSize:2,${init}})}),L.timeDistributed({layer:L.flatten()})])`);
add('embedding with mask', `chain([5],[L.reLU({}),L.embedding({inputDim:3,outputDim:2,maskZero:true,embeddingsInitializer:g(1)}),L.lstm({units:2,${rnnInit}})])`);
add('merges', `(()=>{const a=layers.input({shape:[2,3]}),b=layers.input({shape:[2,3]}),c=layers.input({shape:[3]});
  const m=["add","multiply","average","maximum","minimum"].map((k)=>L[k]().apply([a,b]));
  const all=L.concatenate({axis:1}).apply(m);
  return layers.model({inputs:[a,b,c],outputs:[all,L.dot({axes:[2,2],normalize:true}).apply([a,b]),L.dot({axes:-1}).apply([a,b]),L.add().apply([a,c])]});})()`);
add('shared layers', `(()=>{const a=layers.input({shape:[3]}),b=layers.input({shape:[3]});const d=L.dense({units:3,${init}});
  const y=d.apply(d.apply(a)),z=d.apply(b);return layers.model({inputs:[a,b],outputs:[L.concatenate().apply([y,z]),z]});})()`);
add('nested models', `(()=>{const inner=chain([3],[L.dense({units:2,${init}})]).model;const x=layers.input({shape:[3]}),y=layers.input({shape:[3]});
  const f=layers.model({inputs:[x,y],outputs:L.add().apply([L.dense({units:2,${init}}).apply(x),inner.apply(y)])});
  const a=layers.input({shape:[3]});return layers.model({inputs:a,outputs:L.add().apply([L.dense({units:2,${init}}).apply(a),f.apply([a,a])])});})()`);
// Models that are saved after some training, together with the state of the optimizer.
const optimizers = [
  'sgd(0.1)', 'momentum(0.05,0.9,true)', 'adagrad(0.1)', 'adadelta(0.1)', 'adam(0.01)',
  'rmsprop(0.01,0.9,0.5)',
];
module.exports = { cases, optimizers };
