///|
test "patterns of RE2" {
  let x = @tf.string_tensor(["Ab{2}\nab]", "aaa"])
  // These have a different syntax in JavaScript, or no equivalent.
  debug_inspect(
    x.regex_replace("(?i)a(?P<rest>b)", "<\\1>").strings(),
    content=(
      #|["<b>{2}\n<b>]", "aaa"]
    ),
  )
  debug_inspect(
    x.regex_replace("b{|]|}|a{2,}", "_").strings(),
    content=(
      #|["A_2_\nab_", "_"]
    ),
  )
  debug_inspect(
    x.regex_replace("\\A.*", "\\\\").strings(),
    content=(
      #|["\\\nab]", "\\"]
    ),
  )
  debug_inspect(
    x.regex_replace("[]{\\-[:space:]&]", "(\\0)").strings(),
    content=(
      #|["Ab({)2}(\n)ab(])", "aaa"]
    ),
  )
}

///|
test "strings with characters outside of ASCII" {
  let x = @tf.string_tensor(["héé 🌍"])
  // Splitting between bytes would create invalid strings.
  debug_inspect(
    x.string_split("").values.strings(),
    content=(
      #|["h", "é", "é", " ", "🌍"]
    ),
  )
  debug_inspect(
    x.regex_replace("[é-ë]|\\S$", ".").strings(),
    content=(
      #|["h.. ."]
    ),
  )
}

///|
test "invalid arguments of string operations" {
  let words = @tf.string_tensor(["a", "b"])
  let numbers = @tf.tensor([1, 2])
  let grams = (splits : Array[Int32]) => {
    @tf.string_n_grams(words, @tf.tensor(splits), separator=" ", widths=[1])
  }
  expect_error(() => grams([1, 2]), "First split value must be 0, got 1")
  expect_error(
    () => grams([0, 2, 1]),
    "Invalid split value 1, must be in [2, 2]",
  )
  expect_error(() => grams([0, 1]), "Last split value must be data size")
  expect_error(() => numbers.string_split(" "), "vector of strings")
  expect_error(() => words.string_to_hash_bucket_fast(0), "at least 1")
  expect_error(() => numbers.string_to_hash_bucket_fast(1), "string")
  expect_error(
    () => words.regex_replace("(", ""),
    "Invalid regular expression (",
  )
}

///|
test "ragged tensors of vectors and strings" {
  // tfjs supports neither.
  let words = @tf.string_tensor(["a", "b", "c", "d"])
  let ragged = @tf.Ragged::{
    splits: [@tf.tensor([0, 1, 1, 4])],
    values: words,
  }
  let rows = ragged.gather(@tf.tensor([2, 0]))
  assert_eq(rows.splits[0].data(), [0, 3, 4])
  assert_eq(rows.values.strings(), ["b", "c", "d", "a"])
  let dense = @tf.ragged_to_dense(
    words,
    [(RowSplits, @tf.tensor([0, 1, 1, 4]))],
    shape=[-1, 2],
    default_value=@tf.string_tensor(["-"], shape=[]),
  )
  assert_eq(dense.shape, [3, 2])
  assert_eq(dense.strings(), ["a", "-", "-", "-", "b", "c"])
  let vectors = @tf.ragged_to_dense(
    @tf.tensor([[1, 2], [3, 4], [5, 6]]),
    [(RowSplits, @tf.tensor([0, 1, 1, 3]))],
    default_value=@tf.tensor([8, 9]),
  )
  assert_eq(vectors.shape, [3, 2, 2])
  assert_eq(vectors.data(), [1, 2, 8, 9, 8, 9, 8, 9, 3, 4, 5, 6])
}

///|
test "invalid ragged tensors" {
  let values = @tf.tensor([1, 2, 3])
  let dense = (partitions : Array[(@tf.Partition, @tf.Tensor)]) => {
    @tf.ragged_to_dense(values, partitions)
  }
  expect_error(() => dense([]), "No row_partition_types given")
  expect_error(
    () => dense([(ValueRowIds, @tf.tensor([0, 0, 1]))]),
    "VALUE_ROWIDS in first dimension",
  )
  expect_error(
    () => {
      dense([
        (FirstDimSize, @tf.tensor(1)),
        (ValueRowIds, @tf.tensor([0, 0, 1])),
      ])
    },
    "not less than 1",
  )
  expect_error(
    () => dense([(RowSplits, @tf.tensor([0, 2, 5]))]),
    "describe 5 values, but there are 3",
  )
  let ragged = @tf.Ragged::{ splits: [@tf.tensor([0, 2, 3])], values, }
  expect_error(() => ragged.gather(@tf.tensor([2])), "is not in [0, 2)")
  let broken = @tf.Ragged::{ splits: [@tf.tensor([0, 4])], values, }
  expect_error(
    () => broken.gather(@tf.tensor([0])),
    "must not point past values",
  )
  expect_error(
    () => @tf.ragged_range(@tf.scalar(0), @tf.scalar(1), @tf.scalar(0)),
    "Requires delta != 0",
  )
}
