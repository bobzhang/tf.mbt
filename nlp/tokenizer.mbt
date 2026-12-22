///|
/// Splits texts into tokens and gives them numbers, by byte-pair encoding as in GPT-2.
///
/// Words are taken apart into bytes, and pairs of parts are merged as long as they are
/// among the known merges, the most important ones first. In the vocabulary and the
/// merges, all bytes are printable characters: a space is `Ġ` and a line feed is `Ċ`.
pub struct BytePairTokenizer {
  /// The numbers of the tokens.
  vocabulary : Map[String, Int32]
  /// Two parts with a space in between, in the order of their importance.
  merges : Array[String]
  priv tokens : Map[Int32, String]
  priv ranks : Map[String, Int32]
  /// Longer ones first.
  priv unsplittable : Array[String]
  priv add_prefix_space : Bool
  priv sequence_length : Int32?
  /// Results for words that occurred before.
  priv cache : Map[String, Array[Int32]]
}

///|
/// The character for each byte.
let byte_chars : FixedArray[Char] = {
  let mut others = 0
  FixedArray::makei(256, b => {
    if b is (0x21..<=0x7e | 0xa1..<=0xac | 0xae..<=0xff) {
      b.unsafe_to_char()
    } else {
      others += 1
      (255 + others).unsafe_to_char()
    }
  })
}

///|
let char_bytes : Map[Char, Byte] = {
  let bytes = Map([])
  for b, c in byte_chars {
    bytes[c] = b.to_byte()
  }
  bytes
}

///|
/// `unsplittable_tokens` are parts of the text that stand for themselves, such as
/// `<|endoftext|>`; they have to be in the vocabulary as they are. With
/// `add_prefix_space`, texts are encoded as if there was a space in front of them. With
/// `sequence_length`, `tokenize` cuts longer sequences and fills up shorter ones with 0.
pub fn BytePairTokenizer::new(
  vocabulary : Map[String, Int32],
  merges : Array[String],
  sequence_length? : Int32,
  add_prefix_space~ : Bool = false,
  unsplittable_tokens~ : Array[String] = [],
) -> BytePairTokenizer raise @tf.TfError {
  let tokens = Map([])
  for token, id in vocabulary {
    tokens[id] = token
  }
  let ranks = Map([])
  for i, pair in merges {
    ranks[pair] = i
  }
  for token in unsplittable_tokens {
    guard token != "" && vocabulary.contains(token) else {
      raise InvalidArgument(
        "Cannot find token '\{token}' in the provided 'vocabulary'",
      )
    }
  }
  let unsplittable = unsplittable_tokens.copy()
  unsplittable.sort_by((a, b) => b.length() - a.length())
  {
    vocabulary,
    merges,
    tokens,
    ranks,
    unsplittable,
    add_prefix_space,
    sequence_length,
    cache: Map([]),
  }
}

///|
/// The number of a token, if it is in the vocabulary.
pub fn BytePairTokenizer::token_to_id(
  self : BytePairTokenizer,
  token : String,
) -> Int32? {
  self.vocabulary.get(token)
}

///|
/// The token with a number.
pub fn BytePairTokenizer::id_to_token(
  self : BytePairTokenizer,
  id : Int32,
) -> String? {
  self.tokens.get(id)
}

///|
fn BytePairTokenizer::encode_word(
  self : BytePairTokenizer,
  word : String,
) -> Array[Int32] {
  if self.cache.get(word) is Some(ids) {
    return ids
  }
  let parts = []
  for b in @utf8.encode(word) {
    parts.push(byte_chars[b.to_int()].to_string())
  }
  while true {
    let mut best = -1
    let mut best_rank = self.merges.length()
    for i in 0..<(parts.length() - 1) {
      if self.ranks.get("\{parts[i]} \{parts[i + 1]}") is Some(rank) &&
        rank < best_rank {
        best = i
        best_rank = rank
      }
    }
    guard best >= 0 else { break }
    parts[best] = parts[best] + parts[best + 1]
    parts.remove(best + 1) |> ignore
  }
  let ids = parts.map(part => self.vocabulary.get_or_default(part, -1))
  // Texts contain most words again and again, but there is no limit to the others.
  if self.cache.length() < 100000 {
    self.cache[word] = ids
  }
  ids
}

///|
/// The numbers of the tokens of a text. Tokens that are not in the vocabulary get -1.
pub fn BytePairTokenizer::encode(
  self : BytePairTokenizer,
  text : String,
) -> Array[Int32] {
  let ids = []
  let add = (text : StringView) => {
    for word in split_words(text) {
      ids.append(self.encode_word(word))
    }
  }
  let text = if self.add_prefix_space { " " + text } else { text }
  let mut rest = text[:]
  // The next unsplittable token is the first one, and the longest of these.
  while true {
    let mut next : (Int32, String)? = None
    for token in self.unsplittable {
      if rest.find(token) is Some(at) &&
        !(next is Some((first, _)) && first <= at) {
        next = Some((at, token))
      }
    }
    guard next is Some((at, token)) else { break }
    add(rest[:at])
    ids.push(self.vocabulary[token])
    rest = rest[at + token.length():]
  }
  add(rest)
  ids
}

///|
/// The text for tokens. Numbers without a token are left out, and bytes that are not
/// valid UTF-8, for example because a character was cut, become `\u{fffd}`.
pub fn BytePairTokenizer::decode(
  self : BytePairTokenizer,
  ids : ArrayView[Int32],
) -> String {
  let bytes : Array[Byte] = []
  for id in ids {
    guard self.tokens.get(id) is Some(token) else { continue }
    if self.unsplittable.contains(token) {
      bytes.append(@utf8.encode(token).to_array())
      continue
    }
    for c in token {
      match char_bytes.get(c) {
        Some(b) => bytes.push(b)
        None => bytes.append(@utf8.encode(c.to_string()).to_array())
      }
    }
  }
  @utf8.decode_lossy(Bytes::from_array(bytes))
}

///|
/// `encode` for all strings in a tensor, with one tensor for each of them.
pub fn BytePairTokenizer::tokenize(
  self : BytePairTokenizer,
  texts : @tf.Tensor,
) -> Array[@tf.Tensor] raise @tf.TfError {
  texts
  .strings()
  .map(text => {
    let ids = self.encode(text)
    if self.sequence_length is Some(length) {
      @tf.tensor(fit(ids, length, 0), dtype=I32)
    } else {
      @tf.tensor(ids, dtype=I32)
    }
  })
}

///|
/// `decode` for tensors, with one text for each of them.
pub fn BytePairTokenizer::detokenize(
  self : BytePairTokenizer,
  ids : Array[@tf.Tensor],
) -> @tf.Tensor raise @tf.TfError {
  @tf.string_tensor(ids.map(x => self.decode(x.ints())))
}

///|
/// Cuts or fills up a sequence.
fn[T] fit(xs : Array[T], length : Int32, pad : T) -> Array[T] {
  Array::makei(length, i => if i < xs.length() { xs[i] } else { pad })
}

///|
/// Brings sequences to the same length: adds `start` and `end`, cuts what is too long
/// and fills up with `pad`. If a sequence is cut, `end` is still there.
///
/// Returns the sequences and masks that are false for the padding.
pub fn[T] pack(
  xs : Array[Array[T]],
  length : Int32,
  pad~ : T,
  start? : T,
  end? : T,
) -> (Array[Array[T]], Array[Array[Bool]]) raise @tf.TfError {
  guard length > 0 else {
    raise InvalidArgument("length must be positive, but got \{length}")
  }
  let rows = xs.map(x => {
    let row = []
    if start is Some(s) {
      row.push(s)
    }
    row.append(x)
    if end is Some(e) {
      row.truncate(length - 1)
      row.push(e)
    }
    row
  })
  (
    rows.map(row => fit(row, length, pad)),
    rows.map(row => Array::makei(length, i => i < row.length())),
  )
}
