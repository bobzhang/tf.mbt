///|
const END_OF_TEXT = "<|endoftext|>"

///|
/// The tokenizer of GPT-2, for the vocabulary and merges published with it.
pub fn gpt2_tokenizer(
  vocabulary : Map[String, Int32],
  merges : Array[String],
) -> BytePairTokenizer raise @tf.TfError {
  BytePairTokenizer::new(vocabulary, merges, unsplittable_tokens=[END_OF_TEXT])
}

///|
/// Makes the inputs of `gpt2_backbone` out of texts.
pub struct Gpt2Preprocessor {
  tokenizer : BytePairTokenizer
  sequence_length : Int32
  priv start : Int32?
  priv end : Int32?
}

///|
/// Texts start and end with the token `<|endoftext|>`, unless `add_start_token` or
/// `add_end_token` are false.
pub fn Gpt2Preprocessor::new(
  tokenizer : BytePairTokenizer,
  sequence_length~ : Int32 = 1024,
  add_start_token~ : Bool = true,
  add_end_token~ : Bool = true,
) -> Gpt2Preprocessor raise @tf.TfError {
  guard tokenizer.token_to_id(END_OF_TEXT) is Some(id) else {
    raise InvalidArgument(
      "Cannot find token '\{END_OF_TEXT}' in the provided 'vocabulary'",
    )
  }
  {
    tokenizer,
    sequence_length,
    start: if add_start_token {
      Some(id)
    } else {
      None
    },
    end: if add_end_token {
      Some(id)
    } else {
      None
    },
  }
}

///|
/// The tokens of the texts and a mask that is false for padding, both of shape
/// `[texts, sequence length]`.
pub fn Gpt2Preprocessor::call(
  self : Gpt2Preprocessor,
  texts : Array[String],
  sequence_length~ : Int32 = self.sequence_length,
) -> (@tf.Tensor, @tf.Tensor) raise @tf.TfError {
  let (ids, mask) = pack(
    texts.map(text => self.tokenizer.encode(text)),
    sequence_length,
    pad=0,
    start?=self.start,
    end?=self.end,
  )
  let shape = [texts.length(), sequence_length]
  (
    @tf.tensor(ids.flatten(), shape~, dtype=I32),
    @tf.tensor(mask.flatten(), shape~),
  )
}

///|
/// The network of GPT-2 without a head: a vector for every token, computed from the
/// tokens up to it. Its inputs are those of `Gpt2Preprocessor`, `token_ids` and
/// `padding_mask`; the output has the shape `[batch, tokens, hidden_dim]`.
///
/// As in the original, the activation is `GeluNew`, while tfjs has `Gelu`.
///
/// The smallest published model has a vocabulary of 50257 tokens, 12 layers, 12 heads,
/// 768 hidden and 3072 intermediate dimensions.
pub fn gpt2_backbone(
  vocabulary_size~ : Int32,
  num_layers~ : Int32,
  num_heads~ : Int32,
  hidden_dim~ : Int32,
  intermediate_dim~ : Int32,
  dropout~ : Double = 0.1,
  max_sequence_length~ : Int32 = 1024,
) -> @layers.Model raise @tf.TfError {
  let token_ids = @layers.input([-1], name="token_ids", dtype=I32)
  let padding_mask = @layers.input([-1], name="padding_mask", dtype=Bool)
  let tokens = @layers.embedding(
      vocabulary_size,
      hidden_dim,
      initializer=@layers.random_normal(std_dev=0.01),
    )
    .named("token_embedding")
    .apply(token_ids)
  let positions = @layers.position_embedding(
      max_sequence_length,
      initializer=@layers.random_normal(std_dev=0.02),
    )
    .named("position_embedding")
    .apply(tokens)
  let mut x = @layers.add()
    .named("embeddings_add")
    .apply_all([tokens, positions])
  x = @layers.dropout(dropout).named("embeddings_dropout").apply(x)
  for i in 0..<num_layers {
    let block = @layers.TransformerDecoder::new(
      intermediate_dim,
      num_heads,
      dropout~,
      activation=GeluNew,
      kernel_initializer=@layers.random_normal(std_dev=0.02),
      normalize_first=true,
      padding_mask=true,
    )
    x = block.layer.named("transformer_layer_\{i}").apply_all([x, padding_mask])
  }
  let y = @layers.layer_normalization(epsilon=1.0e-5)
    .named("layer_norm")
    .apply(x)
  @layers.model([token_ids, padding_mask], [y], name="gpt2_backbone")
}
