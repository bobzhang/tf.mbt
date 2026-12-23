// Saving the weights and the tokenizer of GPT-2 as they are used for writing: packed, and in
// the files that `io` has for models.

///|
/// Everything that is needed to write texts, to be saved with a handler of the package `io`.
/// Tensors are read from the backend, which blocks the page if that is a GPU.
pub fn Gpt2Weights::to_artifacts(
  self : Gpt2Weights,
  tokenizer : BytePairTokenizer,
) -> @io.ModelArtifacts raise @tf.TfError {
  let tensors = self.vectors().map(v => (v.0, v.1.value()))
  for m in self.matrices() {
    match m {
      (name, Floats(x)) => tensors.push(("\{name}.weight", x.value()))
      (name, Packed(x)) => {
        let (words, scales) = x.parts()
        tensors.push(("\{name}.words", words))
        tensors.push(("\{name}.scales", scales))
      }
    }
  }
  let (weight_data, weight_specs) = @io.encode_weights(tensors)
  let { bits, token_bits, group, } = self.precision
  let (intermediate, _) = self.blocks[0].dense1.kernel.size()
  let tokens = Array::makei(self.vocabulary_size(), id => {
    tokenizer.id_to_token(id).unwrap_or("")
  })
  {
    format: FORMAT,
    topology: {
      "num_layers": self.blocks.length(),
      "num_heads": self.num_heads,
      "intermediate_dim": intermediate,
      "bits": bits,
      "token_bits": token_bits,
      "group": group,
    },
    weight_specs,
    weight_data,
    extra: {
      "userDefinedMetadata": {
        "tokens": Json::array(tokens.map(t => Json::string(t))),
        "merges": Json::array(tokenizer.merges.map(m => Json::string(m))),
      },
    },
  }
}

///|
const FORMAT = "gpt2-packed"

///|
fn texts(json : Json, key : String) -> Array[String] raise @tf.TfError {
  guard json is Object(map) && map.get(key) is Some(Array(items)) else {
    raise InvalidArgument("the saved model has no \{key}")
  }
  items.map(item => {
    guard item is String(text) else {
      raise @tf.TfError::InvalidArgument("one of the \{key} is not a text")
    }
    text
  })
}

///|
/// Restores what `Gpt2Weights::to_artifacts` has made.
pub fn gpt2_from_artifacts(
  artifacts : @io.ModelArtifacts,
) -> (Gpt2Weights, BytePairTokenizer) raise @tf.TfError {
  guard artifacts.format == FORMAT && artifacts.topology is Object(options) else {
    raise InvalidArgument(
      "expected a model with the format \{FORMAT}, not \{artifacts.format}",
    )
  }
  let option = (key : String) => {
    guard options.get(key) is Some(Number(n, ..)) && n >= 1 else {
      raise @tf.TfError::InvalidArgument("the saved model has no valid \{key}")
    }
    n.to_int()
  }
  let precision = Precision::{
    bits: option("bits"),
    token_bits: option("token_bits"),
    group: option("group"),
  }
  let (num_layers, num_heads) = (option("num_layers"), option("num_heads"))
  let intermediate = option("intermediate_dim")
  let tensors = @io.decode_weights(
    artifacts.weight_data,
    artifacts.weight_specs,
  )
  // The variables have their own handles on the data.
  defer tensors.values().each(x => x.dispose())
  let constant = (name : String) => {
    guard tensors.get(name) is Some(x) else {
      raise @tf.TfError::InvalidArgument(
        "the saved model has no weight \{name}",
      )
    }
    @tf.variable(x, trainable=false)
  }
  let positions = constant("wpe.weight")
  let features = positions.shape()[1]
  let matrix = (name : String, columns : Int32, bits : Int32) => {
    if bits == 32 {
      return Floats(constant("\{name}.weight"))
    }
    let words = tensors.get("\{name}.words")
    let scales = tensors.get("\{name}.scales")
    guard (words, scales) is (Some(words), Some(scales)) else {
      raise @tf.TfError::InvalidArgument(
        "the saved model has no weight \{name}",
      )
    }
    Packed(
      @tf.PackedMatrix::from_parts(
        words,
        scales,
        columns~,
        bits~,
        group=precision.group,
      ),
    )
  }
  let norm = (name : String) => Norm::{
    gamma: constant("\{name}.weight"),
    beta: constant("\{name}.bias"),
  }
  let projection = (name : String, columns : Int32) => Projection::{
    kernel: matrix(name, columns, precision.bits),
    bias: constant("\{name}.bias"),
  }
  let weights = {
    num_heads,
    precision,
    tokens: matrix("wte", features, precision.token_bits),
    positions,
    blocks: Array::makei(num_layers, i => {
      norm1: norm("h.\{i}.ln_1"),
      query: projection("h.\{i}.attn.query", features),
      key: projection("h.\{i}.attn.key", features),
      value: projection("h.\{i}.attn.value", features),
      output: projection("h.\{i}.attn.c_proj", features),
      norm2: norm("h.\{i}.ln_2"),
      dense1: projection("h.\{i}.mlp.c_fc", features),
      dense2: projection("h.\{i}.mlp.c_proj", intermediate),
    }),
    norm: norm("ln_f"),
  }
  let metadata = artifacts.extra
    .get("userDefinedMetadata")
    .unwrap_or(Json::null())
  let vocabulary = Map([])
  for id, token in texts(metadata, "tokens") {
    vocabulary[token] = id
  }
  (weights, gpt2_tokenizer(vocabulary, texts(metadata, "merges")))
}
