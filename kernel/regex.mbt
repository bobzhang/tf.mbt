// TensorFlow uses the regular expressions of RE2. Those of MoonBit are similar, but
// have no shorthands for classes, and require escapes in more places.

///|
/// The content of a character class for `\d`, `\s`, `\w` and their complements.
fn shorthand(c : Char) -> String? {
  match c {
    'd' => Some("0-9")
    'D' => Some("\\u{0}-\\/\\:-\\u{10ffff}")
    's' => Some("\\t\\n\\f\\r ")
    'S' => Some("\\u{0}-\\u{8}\\u{b}\\u{e}-\\u{1f}!-\\u{10ffff}")
    'w' => Some("0-9A-Za-z_")
    'W' => Some("\\u{0}-\\/\\:-@\\[-\\^`\\{-\\u{10ffff}")
    _ => None
  }
}

///|
fn is_hex(c : Char) -> Bool {
  c is ('0'..<='9' | 'a'..<='f' | 'A'..<='F')
}

///|
/// Translates the escape sequence at the start of `rest`, which is after a backslash.
/// Returns the translation and the length of the sequence.
fn escape(rest : ArrayView[Char], in_class : Bool) -> (String, Int32) {
  match rest {
    ['x', '{', .. digits] => {
      let mut n = 0
      while n < digits.length() && is_hex(digits[n]) {
        n += 1
      }
      ("\\u{" + String::from_array(digits[:n]) + "}", n + 3)
    }
    ['x', a, b, ..] if is_hex(a) && is_hex(b) => ("\\u{\{a}\{b}}", 3)
    ['a', ..] => ("\\u{7}", 1)
    ['A', ..] if !in_class => ("^", 1)
    ['z', ..] if !in_class => ("$", 1)
    [c, ..] if shorthand(c) is Some(class) =>
      (if in_class { class } else { "[\{class}]" }, 1)
    ['-' | ':' | '&' as c, ..] =>
      (if in_class { "\\\{c}" } else { c.to_string() }, 1)
    [
      '^'
      | '$'
      | '\\'
      | '.'
      | '*'
      | '+'
      | '?'
      | '('
      | ')'
      | '['
      | ']'
      | '{'
      | '}'
      | '|'
      | '/'
      | '"' as c,
      ..,
    ] => ("\\\{c}", 1)
    // RE2 allows to escape any punctuation.
    ['!'..<='~' as c, ..] if !(c is ('0'..<='9' | 'a'..<='z' | 'A'..<='Z')) =>
      (c.to_string(), 1)
    [c, ..] => ("\\\{c}", 1)
    [] => ("\\", 0)
  }
}

///|
/// The length of a quantifier like `{2,3}`, or 0 if there is none.
fn repeat_length(rest : ArrayView[Char]) -> Int32 {
  let mut i = 1
  let mut digits = 0
  while i < rest.length() && rest[i] is ('0'..<='9') {
    i += 1
    digits += 1
  }
  if digits > 0 && i < rest.length() && rest[i] == ',' {
    i += 1
    while i < rest.length() && rest[i] is ('0'..<='9') {
      i += 1
    }
  }
  if digits > 0 && i < rest.length() && rest[i] == '}' {
    i + 1
  } else {
    0
  }
}

///|
fn translate_regex(pattern : String) -> String {
  let chars = pattern.iter().collect()
  let out = StringBuilder()
  let mut i = 0
  let mut in_class = false
  // Closes the groups around everything that follows a `(?i)`.
  let mut closing = ""
  while i < chars.length() {
    let rest = chars[i:]
    let (text, length) = match rest {
      ['\\', .. rest] => {
        let (text, n) = escape(rest, in_class)
        (text, n + 1)
      }
      ['[', ':', ..] if in_class => {
        let mut end = 2
        while end < rest.length() && rest[end] != ']' {
          end += 1
        }
        let end = Int32::min(end + 1, rest.length())
        (String::from_array(rest[:end]), end)
      }
      [']', ..] if in_class => {
        in_class = false
        ("]", 1)
      }
      // A dash stands for itself if it is not between two characters.
      ['-', ']', ..] if in_class => ("\\-", 1)
      ['-', ..] if in_class => ("-", 1)
      ['[' | '&' | ':' as c, ..] if in_class => ("\\\{c}", 1)
      [c, ..] if in_class => (c.to_string(), 1)
      ['[', .. inner] => {
        in_class = true
        let (start, inner, n) = match inner {
          ['^', .. inner] => ("[^", inner, 2)
          _ => ("[", inner, 1)
        }
        match inner {
          [']' | '-' as c, ..] => (start + "\\\{c}", n + 1)
          _ => (start, n)
        }
      }
      // It matches everything but line breaks.
      ['.', ..] => ("[^\\n]", 1)
      ['(', '?', 'P', '<', ..] => ("(?<", 4)
      ['(', '?', 'i', ')', ..] if i == 0 => {
        closing = ")"
        ("(?i:", 4)
      }
      ['{', ..] =>
        match repeat_length(rest) {
          0 => ("\\{", 1)
          n => (String::from_array(rest[:n]), n)
        }
      [']', ..] => ("\\]", 1)
      ['}', ..] => ("\\}", 1)
      [c, ..] => (c.to_string(), 1)
      [] => ("", 1)
    }
    out.write_string(text)
    i += length
  }
  out.write_string(closing)
  out.to_string()
}
