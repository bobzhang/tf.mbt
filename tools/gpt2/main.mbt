// Makes the files that examples/llm loads out of a published model with the structure of
// GPT-2, with fewer bits for each weight:
//
//     moon run --release --target native tools/gpt2 -- from to [bits] [token bits] [group]
//
// The directory `from` needs the files config.json, model.safetensors, vocab.json and
// merges.txt from Hugging Face. With `random` instead of a directory, the weights are random
// and have the size of DistilGPT-2, which is enough to try the page and to measure it.

///|
struct Source {
  tensor : (String) -> @tf.Tensor raise @tf.TfError
  num_layers : Int32
  num_heads : Int32
  tokenizer : @nlp.BytePairTokenizer
}

///|
async fn read_json(path : String) -> Json {
  @json.parse(@utf8.decode(@fs.read_binary(path)))
}

///|
async fn published(directory : String) -> Source {
  guard read_json("\{directory}/config.json")
    is { "n_head": Number(heads, ..), "n_layer": Number(layers, ..), .. } else {
    fail("config.json does not describe a GPT-2")
  }
  guard read_json("\{directory}/vocab.json") is Object(tokens) else {
    fail("vocab.json is not an object")
  }
  let vocabulary = Map([])
  for token, id in tokens {
    guard id is Number(id, ..) else { fail("token \{token} has no number") }
    vocabulary[token] = id.to_int()
  }
  let merges = @utf8.decode(@fs.read_binary("\{directory}/merges.txt"))
    .split("\n")
    .map(line => line.to_owned())
    .filter(line => line != "" && !line.has_prefix("#version"))
    .collect()
  let file = @io.Safetensors::new(
    @fs.read_binary("\{directory}/model.safetensors"),
  )
  let names = file.names()
  {
    // Some files have the names of the network with a head.
    tensor: name => {
      let long = "transformer.\{name}"
      file.tensor(if names.contains(long) { long } else { name })
    },
    num_layers: layers.to_int(),
    num_heads: heads.to_int(),
    tokenizer: @nlp.gpt2_tokenizer(vocabulary, merges),
  }
}

///|
/// Random weights, and tokens that are letters and made-up words.
fn random() -> Source raise {
  let (vocabulary_size, n) = (50257, 768)
  let vocabulary = Map([])
  let add = (token : String) => {
    if vocabulary.length() < vocabulary_size - 1 && !vocabulary.contains(token) {
      vocabulary[token] = vocabulary.length()
    }
  }
  for c in 0x21..<0x7f {
    add(c.unsafe_to_char().to_string())
  }
  add("Ġ")
  add("Ċ")
  let syllables = []
  for a in "bdfghklmnprstvwz" {
    for b in "aeiou" {
      syllables.push("\{a}\{b}")
    }
  }
  for a in ["", ..syllables] {
    for b in syllables {
      for c in ["", "n", "r", "s", "t", "l", "m", "k"] {
        add("Ġ\{a}\{b}\{c}")
      }
    }
  }
  vocabulary["<|endoftext|>"] = vocabulary_size - 1
  let mut seed = 0
  {
    tensor: name => {
      let shape = match name {
        "wte.weight" => [vocabulary_size, n]
        "wpe.weight" => [1024, n]
        _ => {
          let outputs = if name.contains("c_attn") {
            3 * n
          } else if name.contains("c_fc") {
            4 * n
          } else {
            n
          }
          let inputs = if name.contains("mlp.c_proj") { 4 * n } else { n }
          if name.has_suffix("bias") || name.contains("ln_") {
            [outputs]
          } else {
            [inputs, outputs]
          }
        }
      }
      seed += 1
      @tf.random_normal(shape, std_dev=0.1, seed~)
    },
    num_layers: 6,
    num_heads: 12,
    tokenizer: @nlp.gpt2_tokenizer(vocabulary, []),
  }
}

///|
async fn main {
  let args = @env.args()[1:].to_owned()
  guard args.length() >= 2 else {
    println("usage: tools/gpt2 (from | random) to [bits] [token bits] [group]")
    return
  }
  let number = (i : Int32, default : Int32) => {
    if i < args.length() {
      @string.parse_int(args[i])
    } else {
      default
    }
  }
  let precision = @nlp.Precision::{
    bits: number(2, 4),
    token_bits: number(3, 8),
    group: number(4, 32),
  }
  let source = if args[0] == "random" { random() } else { published(args[0]) }
  let weights = @nlp.Gpt2Weights::new(
    source.tensor,
    num_layers=source.num_layers,
    num_heads=source.num_heads,
    precision~,
  )
  let to = args[1]
  @fs.mkdir(to, permission=0o755) catch {
    // It exists, or writing fails below.
    _ => ()
  }
  @io.files("\{to}/model.json").save(weights.to_artifacts(source.tokenizer))
  let megabytes = weights.byte_size().to_double() / 1.0e6
  println("\{weights.size()} weights take \{megabytes} MB now")
}
