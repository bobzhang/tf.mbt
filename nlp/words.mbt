///|
/// Whether one of the ranges, a list of first and last numbers, contains the character.
fn in_ranges(c : Char, ranges : FixedArray[Int32]) -> Bool {
  let c = c.to_int()
  let mut low = 0
  let mut high = ranges.length() / 2
  // The last range that starts at or before the character is in [low, high).
  while high - low > 1 {
    let middle = (low + high) / 2
    if ranges[2 * middle] <= c {
      low = middle
    } else {
      high = middle
    }
  }
  ranges[2 * low] <= c && c <= ranges[2 * low + 1]
}

///|
fn is_space(c : Char) -> Bool {
  c
  is ('\t'..<='\r'
  | ' '
  | '\u{85}'
  | '\u{a0}'
  | '\u{1680}'
  | '\u{2000}'..<='\u{200a}'
  | '\u{2028}'
  | '\u{2029}'
  | '\u{202f}'
  | '\u{205f}'
  | '\u{3000}')
}

///|
#derive(Eq)
priv enum Kind {
  Space
  Letter
  Digit
  Other
}

///|
fn kind_of(c : Char) -> Kind {
  if is_space(c) {
    Space
  } else if in_ranges(c, letter_ranges) {
    Letter
  } else if in_ranges(c, number_ranges) {
    Digit
  } else {
    Other
  }
}

///|
/// Splits a text into the parts that are encoded separately. These are the matches of
///
/// ```text
/// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
/// ```
fn split_words(text : StringView) -> Array[String] {
  let chars = text.to_owned().to_array()
  let n = chars.length()
  let words = []
  let mut i = 0
  while i < n {
    let end = match chars[i:] {
      ['\'', 's' | 't' | 'm' | 'd', ..] => i + 2
      ['\'', 'r' | 'v', 'e', ..] | ['\'', 'l', 'l', ..] => i + 3
      rest => {
        // A space belongs to the word after it.
        let mut end = match rest {
          [' ', next, ..] if !is_space(next) => i + 1
          _ => i
        }
        let kind = kind_of(chars[end])
        while end < n && kind_of(chars[end]) == kind {
          end += 1
        }
        if kind is Space && end < n && end - i > 1 {
          // The last one may belong to the next word.
          end -= 1
        }
        end
      }
    }
    words.push(String::from_array(chars[i:end].to_owned()))
    i = end
  }
  words
}
