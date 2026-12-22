///|
/// The number of elements in a dataset.
#derive(Eq, Debug)
pub(all) enum Size {
  Known(Int32)
  Infinite
  Unknown
}

///|
fn Size::map(self : Size, f : (Int32) -> Int32) -> Size {
  match self {
    Known(n) => Known(f(n))
    size => size
  }
}

///|
/// A sequence of elements that is computed when it is needed, like `tf.data.Dataset`.
/// Nothing happens until a method that uses the elements is called, such as `for_each`,
/// `to_array` or `fit_dataset` of a model. Each of these starts from the beginning.
///
/// Pipelines own the tensors in them: functions passed to `map` and others don't have
/// to dispose anything.
pub struct Dataset[T] {
  size : Size
  priv open : async (@async.TaskGroup) -> Stream[T]
}

///|
/// A dataset with the elements of `items`. These stay valid.
pub fn[T : Element] from_array(items : Array[T]) -> Dataset[T] {
  { size: Known(items.length()), open: _ => Stream::from_array(items), }
}

///|
/// A dataset whose elements come from a function. `start` is called for every pass over
/// the data. It returns a function that returns the elements, and `None` at the end.
///
/// ```mbt check
/// async test {
///   let squares = @data.generator(() => {
///     let mut i = 0
///     () => {
///       i += 1
///       Some(i * i)
///     }
///   })
///   assert_eq(squares.take(4).to_array(), [1, 4, 9, 16])
/// }
/// ```
pub fn[T] generator(
  start : async () -> async () -> T?,
  size~ : Size = Unknown,
) -> Dataset[T] {
  { size, open: _ => Stream::new(start()), }
}

///|
/// Pairs of the elements of two datasets. It ends with the shorter one.
pub fn[A : @tf.TensorContainer, B] zip(
  a : Dataset[A],
  b : Dataset[B],
) -> Dataset[(A, B)] {
  {
    size: shortest([a.size, b.size]),
    open: group => {
      let a = (a.open)(group)
      let b = (b.open)(group)
      Stream::new(() => {
        guard a.next() is Some(x) else { return None }
        errdefer @tf.dispose(x)
        match b.next() {
          Some(y) => Some((x, y))
          None => {
            @tf.dispose(x)
            None
          }
        }
      })
    },
  }
}

///|
/// Combines the elements of any number of datasets to arrays. It ends with the shortest.
pub fn[T : @tf.TensorContainer] zip_all(
  datasets : Array[Dataset[T]],
) -> Dataset[Array[T]] {
  {
    size: shortest(datasets.map(d => d.size)),
    open: group => {
      let streams = []
      for d in datasets {
        streams.push((d.open)(group))
      }
      Stream::new(() => {
        let xs = []
        errdefer @tf.dispose(xs)
        for stream in streams {
          guard stream.next() is Some(x) else {
            @tf.dispose(xs)
            return None
          }
          xs.push(x)
        }
        if xs.is_empty() {
          None
        } else {
          Some(xs)
        }
      })
    },
  }
}

///|
fn shortest(sizes : Array[Size]) -> Size {
  let mut r = if sizes.is_empty() { Known(0) } else { Infinite }
  for size in sizes {
    r = match (r, size) {
      (Unknown, _) | (_, Unknown) => Unknown
      (Infinite, s) | (s, Infinite) => s
      (Known(a), Known(b)) => Known(Int32::min(a, b))
    }
  }
  r
}

///|
let default_seed : @random.Rand = @random.Rand()

///|
fn check_positive(name : String, n : Int32) -> Unit raise @tf.TfError {
  guard n > 0 else {
    raise InvalidArgument("\{name} needs to be positive, but it is \{n}")
  }
}

///|
/// Transforms every element.
pub fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Dataset::map(
  self : Dataset[T],
  f : (T) -> U raise,
) -> Dataset[U] {
  { size: self.size, open: group => (self.open)(group).map(f), }
}

///|
/// Transforms every element with a function that may wait for something. Up to
/// `max_concurrency` calls run at the same time. The order stays the same.
///
/// Other than with `map`, intermediate tensors are not disposed.
pub fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Dataset::map_async(
  self : Dataset[T],
  f : async (T) -> U,
  max_concurrency~ : Int32 = 1,
) -> Dataset[U] {
  {
    size: self.size,
    open: group => (self.open)(group).map_async(f, max_concurrency, group),
  }
}

///|
/// Replaces every element with any number of others.
pub fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Dataset::flat_map(
  self : Dataset[T],
  f : (T) -> Array[U] raise,
) -> Dataset[U] {
  { size: Unknown, open: group => (self.open)(group).flat_map(f), }
}

///|
/// Keeps the elements for which `predicate` returns true.
pub fn[T : @tf.TensorContainer] Dataset::filter(
  self : Dataset[T],
  predicate : (T) -> Bool raise,
) -> Dataset[T] {
  {
    size: if self.size is Infinite {
      Infinite
    } else {
      Unknown
    },
    open: group => (self.open)(group).filter(predicate),
  }
}

///|
/// Combines `size` consecutive elements each. The tensors in them get a new first
/// dimension. If the last batch would be smaller, it is dropped unless
/// `small_last_batch` is true, which is the default.
pub fn[T : Batch] Dataset::batch(
  self : Dataset[T],
  size : Int32,
  small_last_batch~ : Bool = true,
) -> Dataset[T] raise @tf.TfError {
  self.batch_with(size, rows => T::stack(rows), small_last_batch~)
}

///|
/// Like `batch`, with a function to combine the elements.
pub fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Dataset::batch_with(
  self : Dataset[T],
  size : Int32,
  combine : (Array[T]) -> U raise,
  small_last_batch~ : Bool = true,
) -> Dataset[U] raise @tf.TfError {
  check_positive("batchSize", size)
  {
    size: self.size.map(n => {
      n / size + (if small_last_batch && n % size > 0 { 1 } else { 0 })
    }),
    open: group => {
      (self.open)(group).batch_with(size, small_last_batch, combine)
    },
  }
}

///|
/// The elements of this dataset, then those of the other.
pub fn[T] Dataset::concat(self : Dataset[T], other : Dataset[T]) -> Dataset[T] {
  {
    size: match (self.size, other.size) {
      (Known(a), Known(b)) => Known(a + b)
      (Infinite, _) | (_, Infinite) => Infinite
      _ => Unknown
    },
    open: group => {
      let mut i = 0
      Stream::join(
        Stream::new(() => {
          i += 1
          match i {
            1 => Some((self.open)(group))
            2 => Some((other.open)(group))
            _ => None
          }
        }),
      )
    },
  }
}

///|
/// Starts again at the end, until there were `count` passes. Without `count`, it does so
/// forever.
pub fn[T] Dataset::repeat(self : Dataset[T], count? : Int32) -> Dataset[T] {
  let count = match count {
    Some(n) if n >= 0 => Some(n)
    _ => None
  }
  {
    size: match (self.size, count) {
      (_, Some(0)) | (Known(0), _) => Known(0)
      (Known(n), Some(count)) => Known(n * count)
      (Known(_), None) | (Infinite, _) => Infinite
      (Unknown, _) => Unknown
    },
    open: group => {
      let mut i = 0
      let mut empty = false
      Stream::join(
        Stream::new(() => {
          // Repeating nothing must not take forever.
          if empty || (count is Some(n) && i >= n) {
            return None
          }
          i += 1
          empty = true
          let stream = (self.open)(group)
          Some(
            Stream::new(() => {
              let x = stream.next()
              if x is Some(_) {
                empty = false
              }
              x
            }),
          )
        }),
      )
    },
  }
}

///|
/// Leaves out the first elements.
pub fn[T : @tf.TensorContainer] Dataset::skip(
  self : Dataset[T],
  count : Int32,
) -> Dataset[T] {
  {
    size: self.size.map(n => Int32::max(n - Int32::max(count, 0), 0)),
    open: group => (self.open)(group).skip(count),
  }
}

///|
/// Only the first `count` elements, or all if it is negative.
pub fn[T] Dataset::take(self : Dataset[T], count : Int32) -> Dataset[T] {
  if count < 0 {
    return self
  }
  {
    size: match self.size {
      Known(n) => Known(Int32::min(n, count))
      Infinite => Known(count)
      Unknown => if count == 0 { Known(0) } else { Unknown }
    },
    open: group => (self.open)(group).take(count),
  }
}

///|
/// Shuffles the elements: each one is drawn from a buffer with the next `buffer_size`
/// elements. For a perfect shuffle, the buffer must be as large as the dataset.
///
/// With `reshuffle_each_iteration=false`, every pass over the data has the same order.
pub fn[T : @tf.TensorContainer] Dataset::shuffle(
  self : Dataset[T],
  buffer_size : Int32,
  seed? : Int32,
  reshuffle_each_iteration~ : Bool = true,
) -> Dataset[T] raise @tf.TfError {
  check_positive("bufferSize", buffer_size)
  let random = @kernel.Alea::new(
    match seed {
      Some(seed) => seed.to_string()
      None => default_seed.double().to_string()
    },
  )
  // `int32()` of the package `seedrandom`
  let int32 = () => {
    let x = (random.next() * 4294967296.0).floor()
    if x >= 2147483648.0 {
      x - 4294967296.0
    } else {
      x
    }
  }
  let draw = () => {
    let first = int32()
    let seed = if reshuffle_each_iteration { first + int32() } else { first }
    seed.to_int64().to_string()
  }
  let fixed = if reshuffle_each_iteration { None } else { Some(draw()) }
  {
    size: self.size,
    open: group => {
      let seed = match fixed {
        Some(seed) => seed
        None => draw()
      }
      (self.open)(group).shuffle(buffer_size, seed, group)
    },
  }
}

///|
/// Prepares up to `buffer_size` elements in advance, while others are processed. This
/// helps if the pipeline waits for files or the network.
pub fn[T : @tf.TensorContainer] Dataset::prefetch(
  self : Dataset[T],
  buffer_size : Int32,
) -> Dataset[T] raise @tf.TfError {
  check_positive("bufferSize", buffer_size)
  {
    size: self.size,
    open: group => (self.open)(group).prefetch(buffer_size, group),
  }
}

///|
/// Skips elements that raise errors for which `handler` returns true. At other errors,
/// the dataset ends.
pub fn[T] Dataset::handle_errors(
  self : Dataset[T],
  handler : (Error) -> Bool,
) -> Dataset[T] {
  {
    size: if self.size is Infinite {
      Infinite
    } else {
      Unknown
    },
    open: group => (self.open)(group).handle_errors(handler),
  }
}

///|
/// Gives access to the elements one by one. The stream is only valid until `f` returns.
/// Elements that it yields belong to `f`.
pub async fn[T] Dataset::iterate(
  self : Dataset[T],
  f : async (Stream[T]) -> Unit,
) -> Unit {
  @async.with_task_group(group => f((self.open)(group)))
}

///|
/// Calls `f` for every element, and disposes the tensors in it afterwards.
pub async fn[T : @tf.TensorContainer] Dataset::for_each(
  self : Dataset[T],
  f : async (T) -> Unit,
) -> Unit {
  self.iterate(stream => {
    while stream.next() is Some(x) {
      defer @tf.dispose(x)
      f(x)
    }
  })
}

///|
/// All elements. Their tensors belong to the caller.
pub async fn[T : @tf.TensorContainer] Dataset::to_array(
  self : Dataset[T],
) -> Array[T] {
  guard !(self.size is Infinite) else {
    raise @tf.TfError::InvalidArgument(
      "Can not convert infinite data stream to array.",
    )
  }
  let r = []
  self.iterate(stream => {
    errdefer @tf.dispose(r)
    while stream.next() is Some(x) {
      r.push(x)
    }
  })
  r
}
