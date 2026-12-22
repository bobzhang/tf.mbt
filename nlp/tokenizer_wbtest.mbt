///|
/// Bytes, merged pairs and the end of texts, as in the vocabulary of GPT-2.
fn golden_tokenizer() -> BytePairTokenizer raise {
  let vocabulary = Map([])
  for c in byte_chars {
    vocabulary[c.to_string()] = vocabulary.length()
  }
  for pair in golden_merges {
    vocabulary[pair.replace(old=" ", new="")] = vocabulary.length()
  }
  vocabulary[END_OF_TEXT] = vocabulary.length()
  gpt2_tokenizer(vocabulary, golden_merges)
}

///|
test "texts are split and encoded as by GPT-2" {
  let tokenizer = golden_tokenizer()
  for entry in golden_texts {
    let (text, words, ids) = entry
    assert_eq(split_words(text), words)
    // The second time, words come from the cache.
    for _ in 0..<2 {
      assert_eq(tokenizer.encode(text), ids)
    }
    assert_eq(tokenizer.decode(ids), text)
  }
}

///|
test "characters have the right kinds" {
  let kinds = "a1 _é٣½\u{3000}𝒳-".to_array().map(kind_of)
  let expected : Array[Kind] = [
    Letter,
    Digit,
    Space,
    Other,
    Letter,
    Digit,
    Digit,
    Space,
    Letter,
    Other,
  ]
  assert_true(kinds == expected)
}
