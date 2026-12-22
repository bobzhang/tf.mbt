// Operations on strings.

///|
/// The result of `string_n_grams`: a ragged tensor.
pub(all) struct NGrams {
  n_grams : Tensor
  splits : Tensor
}

///|
pub impl TensorContainer for NGrams with fn tensors(self) {
  [self.n_grams, self.splits]
}

///|
/// Joins every run of `widths` consecutive tokens. The tokens of sequence `i` are
/// `data[splits[i]:splits[i + 1]]`.
///
/// Sequences are padded with `pad_width` (by default, as many as possible) tokens on
/// both sides, but never with `width` or more. With `preserve_short`, sequences that
/// are too short for any n-gram result in a single one with all their tokens.
pub fn string_n_grams(
  data : Tensor,
  splits : Tensor,
  separator~ : String,
  widths~ : Array[Int32],
  left_pad~ : String = "",
  right_pad~ : String = "",
  pad_width~ : Int32 = -1,
  preserve_short~ : Bool = false,
) -> NGrams raise TfError {
  guard data.dtype == Str else {
    raise InvalidArgument("Data must be of datatype string")
  }
  guard data.rank() == 1 && splits.rank() == 1 else {
    raise ShapeMismatch(
      "Data and splits must be vectors, but got shapes \{show_shape(data.shape)} and \{show_shape(splits.shape)}",
    )
  }
  guard widths.all(w => w > 0) else {
    raise InvalidArgument("The widths of n-grams must be positive")
  }
  tidy(() => {
    let r = run(
      StringNGrams(
        separator~,
        widths~,
        left_pad~,
        right_pad~,
        pad_width~,
        preserve_short~,
      ),
      [data, splits.cast(I32)],
    )
    { n_grams: r[0], splits: r[1], }
  })
}

///|
/// The non-zero elements of a sparse tensor.
pub(all) struct Sparse {
  /// One row per element.
  indices : Tensor
  values : Tensor
  /// The shape of the dense tensor.
  shape : Tensor
}

///|
pub impl TensorContainer for Sparse with fn tensors(self) {
  [self.indices, self.values, self.shape]
}

///|
/// Splits every element of a vector of strings at any of the characters in
/// `delimiter`, or into single characters if that is empty.
pub fn Tensor::string_split(
  self : Tensor,
  delimiter : String,
  skip_empty~ : Bool = true,
) -> Sparse raise TfError {
  guard self.dtype == Str && self.rank() == 1 else {
    raise ShapeMismatch(
      "Input should be a vector of strings but received \{self.dtype.name()} \{show_shape(self.shape)}",
    )
  }
  tidy(() => {
    let r = run(StringSplit(skip_empty~), [
      self,
      string_tensor([delimiter], shape=[]),
    ])
    { indices: r[0], values: r[1], shape: r[2], }
  })
}

///|
/// Maps every string to a number below `buckets`, using a hash of its content. The
/// result is the same as in TensorFlow.
pub fn Tensor::string_to_hash_bucket_fast(
  self : Tensor,
  buckets : Int32,
) -> Tensor raise TfError {
  guard self.dtype == Str else {
    raise InvalidArgument("Input must be of datatype string")
  }
  guard buckets > 0 else {
    raise InvalidArgument("Number of buckets must be at least 1")
  }
  run1(StringToHashBucket(buckets~), [self])
}

///|
/// Replaces the first or `all` matches of a regular expression in every string.
/// In `rewrite`, `\1` to `\9` stand for the groups of the match and `\0` for all of it.
pub fn Tensor::regex_replace(
  self : Tensor,
  pattern : String,
  rewrite : String,
  all~ : Bool = true,
) -> Tensor raise TfError {
  guard self.dtype == Str else {
    raise InvalidArgument("Input must be of datatype string")
  }
  run1(RegexReplace(pattern~, rewrite~, all~), [self])
}
