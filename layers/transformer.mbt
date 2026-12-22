///|
/// Learned vectors for the positions in a sequence. The input has the shape
/// `[.., positions, features]` and is only used for its shape; the output is to be added
/// to it. `sequence_length` is the largest number of positions, and the first one of the
/// input is `start_index`.
pub fn position_embedding(
  sequence_length : Int32,
  initializer~ : Initializer = glorot_uniform(),
  start_index~ : Int32 = 0,
) -> Layer {
  Layer::new(
    "position_embedding",
    (layer, shapes) => {
      let shape = one_shape(layer, shapes)
      let n = shape.length()
      guard n >= 2 &&
        start_index >= 0 &&
        start_index + shape[n - 2] <= sequence_length else {
        raise ShapeMismatch(
          "Layer \{layer.name} has \{sequence_length} positions, which are not enough for the input \{show_shape(shape)}",
        )
      }
      layer.add_weight(
        "embeddings",
        [sequence_length, shape[n - 1]],
        initializer,
      )
      shape
    },
    (layer, xs, _) => {
      let shape = xs[0].shape
      let positions = shape[shape.length() - 2]
      layer
      .weight("embeddings")
      .narrow(0, start=start_index, end=start_index + positions)
      .broadcast_to(shape)
    },
  )
  .saved_as("PositionEmbedding", () => {
    "sequence_length": sequence_length,
    "initializer": initializer.json(),
  })
  .with_arguments(_ => {
    ([], if start_index > 0 { { "start_index": start_index } } else { Map([]) })
  })
}

///|
/// The options of a transformer block that matter after its layers are made.
priv struct Block {
  num_heads : Int32
  dropout : Double
  normalize_first : Bool
  kernel_initializer : Initializer
  bias_initializer : Initializer
}

///|
fn Block::attention(self : Block, features : Int32) -> Attention {
  let size = features / self.num_heads
  {
    num_heads: self.num_heads,
    key_dim: size,
    value_dim: size,
    dropout: self.dropout,
    use_bias: true,
    output_shape: None,
    axes: None,
    kernel_initializer: self.kernel_initializer,
    bias_initializer: self.bias_initializer,
    kernel_regularizer: None,
    bias_regularizer: None,
    kernel_constraint: None,
    bias_constraint: None,
  }
}

///|
/// Attention, its normalization, two dense layers and their normalization.
fn Block::parts(layer : Layer) -> (Layer, Layer, Layer, Layer, Layer) {
  let parts = layer.children
  (parts[0], parts[1], parts[2], parts[3], parts[4])
}

///|
/// Applies the block. The keys and values that positions attend to are those of `x`,
/// or what `remember` makes of them.
fn Block::run(
  self : Block,
  layer : Layer,
  x : @tf.Tensor,
  mask : @tf.Tensor?,
  training : Bool,
  remember : (@tf.Tensor, @tf.Tensor) -> (@tf.Tensor, @tf.Tensor) raise @tf.TfError,
) -> @tf.Tensor raise @tf.TfError {
  let (attention, norm1, dense1, dense2, norm2) = Block::parts(layer)
  let (to_query, to_key, to_value, to_output) = projections(attention)
  // A part of the block with everything that surrounds it.
  let residual = (
    x : @tf.Tensor,
    norm : Layer,
    f : (@tf.Tensor) -> @tf.Tensor raise @tf.TfError,
  ) => {
    let y = f(if self.normalize_first { norm.call([x]) } else { x })
    let y = if training && self.dropout > 0 {
      y.dropout(self.dropout)
    } else {
      y
    }
    let y = y.add(x)
    if self.normalize_first {
      y
    } else {
      norm.call([y])
    }
  }
  let x = residual(x, norm1, x => {
    let (key, value) = remember(to_key.call([x]), to_value.call([x]))
    let (y, _) = self
      .attention(x.shape[2])
      .attend(to_query.call([x]), key, value, mask, training)
    to_output.call([y])
  })
  residual(x, norm2, x => dense2.call([dense1.call([x])]))
}

///|
/// A block of a transformer that generates sequences: self-attention followed by two
/// dense layers, each with a residual connection, dropout and normalization.
pub struct TransformerDecoder {
  /// The block as a layer of a model.
  layer : Layer
  priv block : Block
  /// The number of inputs.
  priv inputs : Int32
}

///|
/// A block of a transformer decoder without cross-attention.
///
/// `intermediate_dim` is the size of the first dense layer. With `normalize_first`,
/// inputs are normalized instead of outputs. Unless `use_causal_mask` is false, no
/// position sees later ones. For `Layer::apply_all`, the layer can have more inputs:
///
/// - with `padding_mask`, a mask of shape `[batch, positions]` that is 0 for padding,
/// - with `attention_mask`, then a mask of shape `[batch, positions, positions]`.
///
/// Use `TransformerDecoder::step` to generate sequences one position after the other.
pub fn TransformerDecoder::new(
  intermediate_dim : Int32,
  num_heads : Int32,
  dropout~ : Double = 0,
  activation~ : Activation = Relu,
  layer_norm_epsilon~ : Double = 1.0e-5,
  kernel_initializer~ : Initializer = glorot_uniform(),
  bias_initializer~ : Initializer = zeros(),
  normalize_first~ : Bool = false,
  use_causal_mask~ : Bool = true,
  padding_mask~ : Bool = false,
  attention_mask~ : Bool = false,
) -> TransformerDecoder {
  let expected = 1 +
    (if padding_mask { 1 } else { 0 }) +
    (if attention_mask { 1 } else { 0 })
  let block = {
    num_heads,
    dropout,
    normalize_first,
    kernel_initializer,
    bias_initializer,
  }
  let layer = Layer::multi(
    "transformer_decoder",
    children=[],
    (layer, shapes) => {
      guard shapes.length() == expected else {
        raise InvalidArgument(
          "Layer \{layer.name} expects \{expected} input(s), but got \{shapes.length()}",
        )
      }
      let shape = ranked(layer, shapes[:1].to_owned(), 3)
      let features = shape[2]
      if layer.children.is_empty() {
        let dense = (units, activation, name) => {
          dense(units, activation~, kernel_initializer~, bias_initializer~).named(
            name,
          )
        }
        let norm = name => {
          layer_normalization(epsilon=layer_norm_epsilon).named(name)
        }
        layer.children.append([
          Layer::new(
            "attention",
            (_, _) => [],
            (_, xs, _) => xs[0],
            name="self_attention",
          ),
          norm("self_attention_layer_norm"),
          dense(intermediate_dim, activation, "feedforward_intermediate_dense"),
          dense(features, Linear, "feedforward_output_dense"),
          norm("feedforward_layer_norm"),
        ])
      }
      let (attention, norm1, dense1, dense2, norm2) = Block::parts(layer)
      block.attention(features).infer(attention, shape, shape, shape) |> ignore
      (norm1.infer)(norm1, [shape]) |> ignore
      (dense1.infer)(dense1, [shape]) |> ignore
      (dense2.infer)(dense2, [[shape[0], shape[1], intermediate_dim]]) |> ignore
      (norm2.infer)(norm2, [shape]) |> ignore
      [shape]
    },
    (layer, xs, context) => {
      let x = xs[0]
      let n = x.shape[1]
      let mut mask = if use_causal_mask {
        Some(causal_mask(n, n))
      } else {
        None
      }
      let padding = if padding_mask { Some(xs[1]) } else { context.masks[0] }
      if padding is Some(m) {
        mask = combine_masks(mask, m.expand_dims(axis=1))
      }
      if attention_mask {
        mask = combine_masks(mask, xs[expected - 1])
      }
      [
        block.run(layer, x, mask, context.training, (key, value) => (key, value)),
      ]
    },
    masking=KeepMask,
    arguments=_ => {
      let names = []
      if padding_mask {
        names.push("decoder_padding_mask")
      }
      if attention_mask {
        names.push("decoder_attention_mask")
      }
      (names, { "use_causal_mask": use_causal_mask })
    },
    class_name="TransformerDecoder",
    config=() => {
      "intermediate_dim": intermediate_dim,
      "num_heads": num_heads,
      "dropout": dropout,
      "activation": activation.json(),
      "layer_norm_epsilon": layer_norm_epsilon,
      "kernel_initializer": kernel_initializer.json(),
      "bias_initializer": bias_initializer.json(),
      "normalize_first": normalize_first,
    },
  )
  { layer, block, inputs: expected, }
}

///|
/// Memory for `TransformerDecoder::step`: the keys and values of all positions, zero at
/// first. Its shape is `[batch, 2, length, heads, features / heads]`.
pub fn TransformerDecoder::cache(
  self : TransformerDecoder,
  batch : Int32,
  length : Int32,
  features : Int32,
) -> @tf.Tensor raise @tf.TfError {
  let { num_heads, .. } = self.block
  @tf.zeros([batch, 2, length, num_heads, features / num_heads])
}

///|
/// Applies the block to the next positions of a sequence. `x` has the shape
/// `[batch, new positions, features]`, and `index` is where its first position is in the
/// sequence. Earlier positions need not be computed again, because `cache` contains what
/// is to be known of them.
///
/// Returns the output for the new positions and the cache with them. The results are the
/// same as for the whole sequence at once with a causal mask.
pub fn TransformerDecoder::step(
  self : TransformerDecoder,
  x : @tf.Tensor,
  cache : @tf.Tensor,
  index : Int32,
) -> (@tf.Tensor, @tf.Tensor) raise @tf.TfError {
  guard x.rank() == 3 && cache.rank() == 5 && cache.shape[1] == 2 else {
    raise ShapeMismatch(
      "expected [batch, positions, features] and a cache made by TransformerDecoder::cache, but got \{show_shape(x.shape)} and \{show_shape(cache.shape)}",
    )
  }
  let (n, length) = (x.shape[1], cache.shape[2])
  guard index >= 0 && index + n <= length else {
    raise InvalidArgument(
      "the cache has \{length} positions, but \{index + n} are needed",
    )
  }
  (self.layer.infer)(self.layer, Array::make(self.inputs, x.shape)) |> ignore
  @tf.tidy(() => {
    let mut updated = cache
    let y = self.block.run(
      self.layer,
      x,
      Some(causal_mask(n, length, start=index)),
      false,
      (key, value) => {
        updated = @tf.concat(
          [
            cache.narrow(2, start=0, end=index),
            @tf.stack([key, value], axis=1),
            cache.narrow(2, start=index + n, end=length),
          ],
          axis=2,
        )
        (
          updated.narrow(1, start=0, end=1).squeeze(axis=[1]),
          updated.narrow(1, start=1, end=2).squeeze(axis=[1]),
        )
      },
    )
    (y, updated)
  })
}
