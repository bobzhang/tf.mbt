// Writing texts with GPT-2, one token after the other. This computes the same as
// `gpt2_backbone`, but only for texts that are finished up to the next token: what later
// tokens need to know of earlier ones stays in memory, and the weights can take 4 or 8 bits.

///|
/// The matrix of a dense layer or an embedding. It has a row for every output or token.
pub(all) enum Matrix {
  Floats(@tf.Variable)
  Packed(@tf.PackedMatrix)
}

///|
/// The products of the rows of `x` and those of the matrix.
fn Matrix::apply(self : Matrix, x : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  match self {
    Floats(m) => x.mat_mul(m.value(), transpose_b=true)
    Packed(m) => x.mat_mul_packed(m)
  }
}

///|
fn Matrix::gather(
  self : Matrix,
  ids : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  match self {
    Floats(m) => m.value().gather(ids)
    Packed(m) => m.gather(ids)
  }
}

///|
/// The numbers of rows and columns.
fn Matrix::size(self : Matrix) -> (Int32, Int32) {
  match self {
    Floats(m) => (m.shape()[0], m.shape()[1])
    Packed(m) => (m.rows, m.columns)
  }
}

///|
fn Matrix::byte_size(self : Matrix) -> Int32 {
  match self {
    Floats(m) => m.value().size() * 4
    Packed(m) => m.byte_size()
  }
}

///|
fn Matrix::dispose(self : Matrix) -> Unit {
  match self {
    Floats(m) => m.dispose()
    Packed(m) => m.dispose()
  }
}

///|
/// How many bits the matrices of a network get, see `@tf.PackedMatrix`.
pub(all) struct Precision {
  /// 4 or 8 for dense layers, or 32 to keep floats
  bits : Int32
  /// The same for the embedding of the tokens, which also decides about the next token
  token_bits : Int32
  /// How many elements share a scale
  group : Int32
}

///|
/// A product and the addition of a bias.
priv struct Projection {
  kernel : Matrix
  bias : @tf.Variable
}

///|
fn Projection::apply(
  self : Projection,
  x : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  self.kernel.apply(x).add(self.bias.value())
}

///|
priv struct Norm {
  gamma : @tf.Variable
  beta : @tf.Variable
}

///|
fn Norm::apply(self : Norm, x : @tf.Tensor) -> @tf.Tensor raise @tf.TfError {
  let (mean, variance) = x.moments(axis=[-1], keep_dims=true)
  x
  .sub(mean)
  .mul(variance.add(1.0e-5).rsqrt())
  .mul(self.gamma.value())
  .add(self.beta.value())
}

///|
priv struct Gpt2Block {
  norm1 : Norm
  query : Projection
  key : Projection
  value : Projection
  output : Projection
  norm2 : Norm
  dense1 : Projection
  dense2 : Projection
}

///|
/// The weights of GPT-2, for `Gpt2Writer`.
struct Gpt2Weights {
  num_heads : Int32
  precision : Precision
  tokens : Matrix
  positions : @tf.Variable
  blocks : Array[Gpt2Block]
  norm : Norm
}

///|
/// Takes the weights from tensors with the names that they have in the published files, such
/// as `h.0.attn.c_attn.weight`. The tensors can be disposed afterwards.
///
/// With a `precision`, matrices are packed on the host.
pub fn Gpt2Weights::new(
  tensor : (String) -> @tf.Tensor raise @tf.TfError,
  num_layers~ : Int32,
  num_heads~ : Int32,
  precision~ : Precision = { bits: 32, token_bits: 32, group: 32, },
) -> Gpt2Weights raise @tf.TfError {
  let { bits, token_bits, group, } = precision
  let constant = (x : @tf.Tensor) => @tf.variable(x, trainable=false)
  let matrix = (x : @tf.Tensor, bits : Int32) => {
    if bits == 32 {
      Floats(constant(x))
    } else {
      Packed(@tf.PackedMatrix::new(x, bits~, group~))
    }
  }
  let norm = (name : String) => Norm::{
    gamma: constant(tensor("\{name}.weight")),
    beta: constant(tensor("\{name}.bias")),
  }
  // The files have a column for every output. Part `i` of `parts` has the same number of
  // outputs as the others.
  let projection = (name : String, i : Int32, parts : Int32) => {
    let (kernel, bias) = (tensor("\{name}.weight"), tensor("\{name}.bias"))
    let n = bias.size() / parts
    Projection::{
      kernel: matrix(
        kernel.narrow(1, start=i * n, end=(i + 1) * n).transpose(),
        bits,
      ),
      bias: constant(bias.narrow(0, start=i * n, end=(i + 1) * n)),
    }
  }
  let mut result : Gpt2Weights? = None
  @tf.tidy(() => {
    let tokens = tensor("wte.weight")
    guard tokens.shape is [_, features] &&
      num_heads > 0 &&
      features % num_heads == 0 else {
      raise @tf.TfError::InvalidArgument(
        "\{num_heads} heads do not fit an embedding of shape \{@kernel.show_shape(tokens.shape)}",
      )
    }
    result = Some({
      num_heads,
      precision,
      tokens: matrix(tokens, token_bits),
      positions: constant(tensor("wpe.weight")),
      blocks: Array::makei(num_layers, i => {
        // Later weights would keep all earlier tensors otherwise.
        let mut block : Gpt2Block? = None
        @tf.tidy(() => {
          block = Some({
            norm1: norm("h.\{i}.ln_1"),
            query: projection("h.\{i}.attn.c_attn", 0, 3),
            key: projection("h.\{i}.attn.c_attn", 1, 3),
            value: projection("h.\{i}.attn.c_attn", 2, 3),
            output: projection("h.\{i}.attn.c_proj", 0, 1),
            norm2: norm("h.\{i}.ln_2"),
            dense1: projection("h.\{i}.mlp.c_fc", 0, 1),
            dense2: projection("h.\{i}.mlp.c_proj", 0, 1),
          })
        })
        block.unwrap()
      }),
      norm: norm("ln_f"),
    })
  })
  result.unwrap()
}

///|
/// Copies the weights of a model made by `gpt2_backbone`.
pub fn Gpt2Weights::from_backbone(
  model : @layers.Model,
  precision? : Precision,
) -> Gpt2Weights raise @tf.TfError {
  let weights = model.named_weights()
  let get = (name : String) => {
    guard weights.get(name) is Some(w) else {
      raise @tf.TfError::InvalidArgument("the model has no weight \{name}")
    }
    w.variable.value()
  }
  let mut num_layers = 0
  while weights.contains(
          "transformer_layer_\{num_layers}/self_attention/query/kernel",
        ) {
    num_layers += 1
  }
  guard num_layers > 0 else {
    raise InvalidArgument("the model was not made by gpt2_backbone")
  }
  let query = get("transformer_layer_0/self_attention/query/kernel")
  let features = query.shape[0]
  Gpt2Weights::new(
    name => {
      let (path, last) = match name.rev_find(".") {
        Some(i) => (name[:i].to_owned(), name[i + 1:].to_owned())
        None => (name, "")
      }
      let kind = if last == "weight" { "kernel" } else { "bias" }
      let norm = (layer : String) => {
        get("\{layer}/\{if last == "weight" { "gamma" } else { "beta" }}")
      }
      match path {
        "wte" => return get("token_embedding/embeddings")
        "wpe" => return get("position_embedding/embeddings")
        "ln_f" => return norm("layer_norm")
        _ => ()
      }
      let parts = path.split(".").map(s => s.to_owned()).collect()
      let layer = "transformer_layer_\{parts[1]}"
      match parts[2:].to_owned().join(".") {
        "ln_1" => norm("\{layer}/self_attention_layer_norm")
        "ln_2" => norm("\{layer}/feedforward_layer_norm")
        "mlp.c_fc" => get("\{layer}/feedforward_intermediate_dense/\{kind}")
        "mlp.c_proj" => get("\{layer}/feedforward_output_dense/\{kind}")
        "attn.c_proj" => {
          let x = get("\{layer}/self_attention/attention_output/\{kind}")
          if kind == "kernel" {
            x.reshape([features, features])
          } else {
            x
          }
        }
        _ => {
          let x = ["query", "key", "value"].map(part => {
            let x = get("\{layer}/self_attention/\{part}/\{kind}")
            if kind == "kernel" {
              x.reshape([features, features])
            } else {
              x.reshape([features])
            }
          })
          @tf.concat(x, axis=-1)
        }
      }
    },
    num_layers~,
    num_heads=query.shape[1],
    precision?,
  )
}

///|
/// The number of tokens the network knows positions for.
pub fn Gpt2Weights::max_length(self : Gpt2Weights) -> Int32 {
  self.positions.shape()[0]
}

///|
/// The number of different tokens.
pub fn Gpt2Weights::vocabulary_size(self : Gpt2Weights) -> Int32 {
  self.tokens.size().0
}

///|
fn Gpt2Block::projections(self : Gpt2Block) -> Array[(String, Projection)] {
  [
    ("attn.query", self.query),
    ("attn.key", self.key),
    ("attn.value", self.value),
    ("attn.c_proj", self.output),
    ("mlp.c_fc", self.dense1),
    ("mlp.c_proj", self.dense2),
  ]
}

///|
/// The names and values of everything that can be packed.
fn Gpt2Weights::matrices(self : Gpt2Weights) -> Array[(String, Matrix)] {
  let all = [("wte", self.tokens)]
  for i, b in self.blocks {
    for p in b.projections() {
      all.push(("h.\{i}.\{p.0}", p.1.kernel))
    }
  }
  all
}

///|
/// The names and values of all weights that are always floats.
fn Gpt2Weights::vectors(self : Gpt2Weights) -> Array[(String, @tf.Variable)] {
  let all = [("wpe.weight", self.positions)]
  let add = (name : String, norm : Norm) => {
    all.push(("\{name}.weight", norm.gamma))
    all.push(("\{name}.bias", norm.beta))
  }
  add("ln_f", self.norm)
  for i, b in self.blocks {
    add("h.\{i}.ln_1", b.norm1)
    add("h.\{i}.ln_2", b.norm2)
    for p in b.projections() {
      all.push(("h.\{i}.\{p.0}.bias", p.1.bias))
    }
  }
  all
}

///|
/// The number of weights.
pub fn Gpt2Weights::size(self : Gpt2Weights) -> Int32 {
  self.matrices().fold(init=0, (n, m) => n + m.1.size().0 * m.1.size().1) +
  self.vectors().fold(init=0, (n, v) => n + v.1.value().size())
}

///|
/// The number of bytes that the weights take.
pub fn Gpt2Weights::byte_size(self : Gpt2Weights) -> Int32 {
  self.matrices().fold(init=0, (n, m) => n + m.1.byte_size()) +
  self.vectors().fold(init=0, (n, v) => n + v.1.value().size() * 4)
}

///|
pub fn Gpt2Weights::dispose(self : Gpt2Weights) -> Unit {
  self.matrices().each(m => m.1.dispose())
  self.vectors().each(v => v.1.dispose())
}

///|
/// A text that GPT-2 is writing, or rather what the network has to know of it: the keys and
/// values of all tokens so far.
pub struct Gpt2Writer {
  weights : Gpt2Weights
  /// How many tokens there is room for
  capacity : Int32
  /// How many tokens the network has seen
  mut length : Int32
  /// For every block, the keys and values, of shape `[heads, capacity, features / heads]`.
  /// What is after `length` does not matter.
  priv caches : Array[(@tf.Variable, @tf.Variable)]
  /// 0, 1, 2, ...
  priv places : @tf.Variable
}

///|
/// Starts an empty text that can have up to `capacity` tokens, by default as many as the
/// network has positions. The last position of the published GPT-2 models was never trained,
/// because no token came after it. For these, use one less.
pub fn Gpt2Writer::new(
  weights : Gpt2Weights,
  capacity~ : Int32 = weights.max_length(),
) -> Gpt2Writer raise @tf.TfError {
  guard capacity > 0 && capacity <= weights.max_length() else {
    raise InvalidArgument(
      "the network has \{weights.max_length()} positions, which does not allow \{capacity} tokens",
    )
  }
  let { num_heads, blocks, .. } = weights
  let (_, features) = weights.tokens.size()
  // The variables must be the only owners of their memory to be changed in place.
  let constant = (x : @tf.Tensor) => {
    let v = @tf.variable(x, trainable=false)
    x.dispose()
    v
  }
  let cache = () => {
    constant(@tf.zeros([num_heads, capacity, features / num_heads]))
  }
  {
    weights,
    capacity,
    length: 0,
    caches: blocks.map(_ => (cache(), cache())),
    places: constant(@tf.range(0, capacity.to_double())),
  }
}

///|
/// So many tokens are read at once. More would not be faster, but take more memory: every
/// token looks at the whole cache.
const TOGETHER : Int32 = 128

///|
/// Continues the text with these tokens, a vector of integers. Returns a number for every
/// token of the vocabulary: the higher, the more likely it is the next one.
pub fn Gpt2Writer::read(
  self : Gpt2Writer,
  ids : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  guard ids.shape is [n] && n > 0 else {
    raise ShapeMismatch(
      "expected a vector of tokens, but got \{@kernel.show_shape(ids.shape)}",
    )
  }
  guard n <= self.capacity - self.length else {
    raise InvalidArgument(
      "there is room for \{self.capacity} tokens, but \{self.length + n} are needed",
    )
  }
  let { weights, .. } = self
  @tf.tidy(() => {
    let mut from = 0
    while n - from > TOGETHER {
      @tf.tidy(() => {
        self.advance(ids.narrow(0, start=from, end=from + TOGETHER)) |> ignore
      })
      from += TOGETHER
    }
    let x = self.advance(ids.narrow(0, start=from, end=n))
    let last = x.narrow(0, start=n - from - 1, end=n - from)
    weights.tokens.apply(weights.norm.apply(last)).reshape([-1])
  })
}

///|
/// Adds tokens to the cache. Returns what the last block makes of them.
fn Gpt2Writer::advance(
  self : Gpt2Writer,
  ids : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  let { weights, length: start, places, .. } = self
  let n = ids.size()
  let mut x = weights.tokens
    .gather(ids)
    .add(weights.positions.value().narrow(0, start~, end=start + n))
  // No token knows later ones, nor what is in the memory after them.
  let last = if n == 1 {
    @tf.scalar(start.to_double())
  } else {
    @tf.range(start.to_double(), (start + n).to_double()).reshape([n, 1])
  }
  let hidden = places.value().greater(last)
  for i, block in weights.blocks {
    let normal = block.norm1.apply(x)
    x = x.add(self.attend(block, self.caches[i], normal, hidden))
    let normal = block.norm2.apply(x)
    let wide = @layers.Activation::GeluNew.apply(block.dense1.apply(normal))
    x = x.add(block.dense2.apply(wide))
  }
  self.length += n
  x
}

///|
/// Self-attention with everything so far, after adding the keys and values of the new
/// tokens to the cache.
fn Gpt2Writer::attend(
  self : Gpt2Writer,
  block : Gpt2Block,
  cache : (@tf.Variable, @tf.Variable),
  x : @tf.Tensor,
  hidden : @tf.Tensor,
) -> @tf.Tensor raise @tf.TfError {
  let (n, features) = (x.shape[0], x.shape[1])
  let heads = self.weights.num_heads
  let size = features / heads
  let split = (p : Projection) => {
    p.apply(x).reshape([n, heads, size]).transpose(perm=[1, 0, 2])
  }
  let (keys, values) = cache
  keys.write([0, self.length, 0], split(block.key))
  values.write([0, self.length, 0], split(block.value))
  let query = split(block.query).mul(1.0 / size.to_double().sqrt())
  let scores = query.mat_mul(keys.value(), transpose_b=true)
  let y = hidden.where_(-1.0e9, scores).softmax().mat_mul(values.value())
  block.output.apply(y.transpose(perm=[1, 0, 2]).reshape([n, features]))
}

///|
/// Forgets all tokens but the first `length`, to continue from there in another way.
pub fn Gpt2Writer::rewind(
  self : Gpt2Writer,
  length : Int32,
) -> Unit raise @tf.TfError {
  guard length >= 0 && length <= self.length else {
    raise InvalidArgument("the text has \{self.length} tokens, not \{length}")
  }
  self.length = length
}

///|
/// Frees the memory of the text, but not the weights.
pub fn Gpt2Writer::dispose(self : Gpt2Writer) -> Unit {
  for c in self.caches {
    c.0.dispose()
    c.1.dispose()
  }
  self.places.dispose()
}

///|
/// Makes tokens less likely that were used recently. Small models tend to repeat themselves
/// without this. The result of `Gpt2Writer::read` goes in, and then into `choose_token`.
///
/// Every time that a token occurs in the vector `recent` takes `penalty` off its score. The
/// ratio of its probability to that of others becomes smaller by the factor `exp(penalty)`.
pub fn discourage(
  scores : @tf.Tensor,
  recent : @tf.Tensor,
  penalty~ : Double = 0.3,
) -> @tf.Tensor raise @tf.TfError {
  guard scores.rank() == 1 && recent.rank() == 1 else {
    raise InvalidArgument("the scores and the recent tokens must be vectors")
  }
  @tf.tidy(() => {
    let penalties = @tf.fill(recent.shape, penalty)
    // This adds up what goes to the same place.
    scores.sub(
      @tf.scatter_nd(recent.expand_dims(axis=1), penalties, scores.shape),
    )
  })
}

///|
/// Makes it less likely that a text repeats itself word for word. Takes `penalty` off the
/// score of a token for every time that it followed the last `length` tokens before.
/// `tokens` is a vector with the text so far, or its last part.
///
/// Unlike `discourage`, this leaves alone what every text repeats, such as commas, and can
/// therefore look back further.
pub fn discourage_phrases(
  scores : @tf.Tensor,
  tokens : @tf.Tensor,
  length~ : Int32 = 3,
  penalty~ : Double = 3,
) -> @tf.Tensor raise @tf.TfError {
  guard scores.rank() == 1 && tokens.rank() == 1 && length > 0 else {
    raise InvalidArgument(
      "the scores and the tokens must be vectors, and length positive",
    )
  }
  let places = tokens.size() - length
  if places <= 0 {
    return scores.clone()
  }
  @tf.tidy(() => {
    // Whether the phrase that starts at each place is the same as the last one
    let mut same = @tf.ones([places])
    for i in 0..<length {
      let one = tokens.slice([i], [places])
      let last = tokens.slice([places + i], [1])
      same = same.mul(one.equal(last).cast(F32))
    }
    let next = tokens.slice([length], [places]).expand_dims(axis=1)
    scores.sub(@tf.scatter_nd(next, same.mul(penalty), scores.shape))
  })
}

///|
/// Picks the next token, given the result of `Gpt2Writer::read`. The result is a vector with
/// one integer, which can be read by `Gpt2Writer::read` before the host knows it.
///
/// The higher the `temperature`, the less likely tokens get chosen; with 0, it is always the
/// likeliest one. Tokens are out of the question if their probability is less than `min_p`
/// times that of the likeliest one.
pub fn choose_token(
  scores : @tf.Tensor,
  temperature~ : Double = 0.8,
  min_p~ : Double = 0.05,
  seed? : Int32,
) -> @tf.Tensor raise @tf.TfError {
  guard temperature >= 0 && min_p >= 0 && min_p <= 1 else {
    raise InvalidArgument(
      "temperature must not be negative, and min_p must be between 0 and 1",
    )
  }
  @tf.tidy(() => {
    let scores = scores.reshape([1, -1])
    if temperature == 0 {
      return scores.arg_max(axis=1)
    }
    // Adding random numbers with the distribution of Gumbel and taking the largest sum is the
    // same as picking with the probabilities that softmax would give.
    let noise = @tf.random_uniform(scores.shape, min=1.0e-7, max=1, seed?)
      .log()
      .neg()
      .log()
      .neg()
    let sums = scores.div(temperature).add(noise)
    let sums = if min_p > 0 {
      let least = scores.max(axis=[1], keep_dims=true).add(@math.ln(min_p))
      scores.less(least).where_(-1.0e30, sums)
    } else {
      sums
    }
    sums.arg_max(axis=1)
  })
}
