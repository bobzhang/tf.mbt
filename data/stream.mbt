///|
/// Yields elements one after the other. A stream belongs to one task: don't call `next`
/// again before it returned.
struct Stream[T] {
  pull : async () -> T?
  mut ended : Bool
}

///|
/// A stream of the results of `next`, until that returns `None`.
pub fn[T] Stream::new(next : async () -> T?) -> Stream[T] {
  { pull: next, ended: false, }
}

///|
/// The next element, or `None` if there are no more. The caller owns its tensors.
pub async fn[T] Stream::next(self : Stream[T]) -> T? {
  if self.ended {
    return None
  }
  let x = (self.pull)()
  if x is None {
    self.ended = true
  }
  x
}

///|
/// Disposes the tensors of `x` that are not in `y`.
fn[X : @tf.TensorContainer, Y : @tf.TensorContainer] release(
  x : X,
  y : Y,
) -> Unit {
  let used = @tf.TensorContainer::tensors(y)
  for t in @tf.TensorContainer::tensors(x) {
    if !used.iter().any(u => physical_equal(u, t)) {
      t.dispose()
    }
  }
}

///|
fn[T : Element] Stream::from_array(items : Array[T]) -> Stream[T] {
  let mut i = 0
  Stream::new(() => {
    if i < items.length() {
      i += 1
      Some(items[i - 1].share())
    } else {
      None
    }
  })
}

///|
fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Stream::map(
  self : Stream[T],
  f : (T) -> U raise,
) -> Stream[U] {
  Stream::new(() => {
    match self.next() {
      Some(x) => {
        errdefer @tf.dispose(x)
        let y = @tf.tidy(() => f(x))
        release(x, y)
        Some(y)
      }
      None => None
    }
  })
}

///|
/// Runs up to `concurrency` calls of `f` at the same time.
fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Stream::map_async(
  self : Stream[T],
  f : async (T) -> U,
  concurrency : Int32,
  group : @async.TaskGroup,
) -> Stream[U] {
  let apply : async (T) -> U = x => {
    errdefer @tf.dispose(x)
    let y = f(x)
    release(x, y)
    y
  }
  if concurrency <= 1 {
    return Stream::new(() => {
      match self.next() {
        Some(x) => Some(apply(x))
        None => None
      }
    })
  }
  let running : Array[@async.Task[U]] = []
  // Elements whose tasks did not start yet. They never will if the group ends early.
  let waiting : Map[Int32, T] = Map([])
  let mut count = 0
  group.add_defer(() => {
    @tf.dispose(waiting)
    // Results that nobody asked for.
    for task in running {
      if (task.try_wait() catch { _ => None }) is Some(y) {
        @tf.dispose(y)
      }
    }
  })
  Stream::new(() => {
    while running.length() < concurrency && self.next() is Some(x) {
      count += 1
      let id = count
      waiting[id] = x
      running.push(
        group.spawn(
          () => {
            waiting.remove(id)
            apply(x)
          },
          no_wait=true,
          allow_failure=true,
        ),
      )
    }
    if running.is_empty() {
      None
    } else {
      // If it is this task that gets cancelled, the result is still to be disposed.
      errdefer (if !@async.is_being_cancelled() { running.remove(0) |> ignore })
      let y = running[0].wait()
      running.remove(0) |> ignore
      Some(y)
    }
  })
}

///|
fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Stream::flat_map(
  self : Stream[T],
  f : (T) -> Array[U] raise,
) -> Stream[U] {
  let mut ready : Array[U] = []
  let mut i = 0
  Stream::new(() => {
    while i >= ready.length() {
      guard self.next() is Some(x) else { return None }
      errdefer @tf.dispose(x)
      ready = @tf.tidy(() => f(x))
      release(x, ready)
      i = 0
    }
    i += 1
    Some(ready[i - 1])
  })
}

///|
fn[T : @tf.TensorContainer] Stream::filter(
  self : Stream[T],
  predicate : (T) -> Bool raise,
) -> Stream[T] {
  Stream::new(() => {
    while self.next() is Some(x) {
      errdefer @tf.dispose(x)
      let keep = @tf.tidy(() => predicate(x))
      if keep {
        return Some(x)
      }
      @tf.dispose(x)
    }
    None
  })
}

///|
fn[T : @tf.TensorContainer, U : @tf.TensorContainer] Stream::batch_with(
  self : Stream[T],
  size : Int32,
  small_last_batch : Bool,
  combine : (Array[T]) -> U raise,
) -> Stream[U] {
  let rows = Stream::new(() => {
    let rows = []
    errdefer @tf.dispose(rows)
    while rows.length() < size {
      match self.next() {
        Some(x) => rows.push(x)
        None => break
      }
    }
    if rows.length() == size || (small_last_batch && !rows.is_empty()) {
      Some(rows)
    } else {
      @tf.dispose(rows)
      None
    }
  })
  rows.map(combine)
}

///|
fn[T : @tf.TensorContainer] Stream::skip(
  self : Stream[T],
  count : Int32,
) -> Stream[T] {
  let mut left = count
  Stream::new(() => {
    while left > 0 {
      left -= 1
      guard self.next() is Some(x) else { return None }
      @tf.dispose(x)
    }
    self.next()
  })
}

///|
fn[T] Stream::take(self : Stream[T], count : Int32) -> Stream[T] {
  let mut left = count
  Stream::new(() => {
    if left > 0 {
      left -= 1
      self.next()
    } else {
      None
    }
  })
}

///|
/// The elements of all streams that `streams` yields.
fn[T] Stream::join(streams : Stream[Stream[T]]) -> Stream[T] {
  let mut current : Stream[T]? = None
  Stream::new(() => {
    for ;; {
      let stream = match current {
        Some(stream) => stream
        None =>
          match streams.next() {
            Some(stream) => stream
            None => return None
          }
      }
      current = Some(stream)
      if stream.next() is Some(x) {
        return Some(x)
      }
      current = None
    }
  })
}

///|
/// Picks one of the next `size` elements each time.
fn[T : @tf.TensorContainer] Stream::shuffle(
  self : Stream[T],
  size : Int32,
  seed : String,
  group : @async.TaskGroup,
) -> Stream[T] {
  let random = @kernel.Alea::new(seed)
  // Like in tfjs, the ends that a stream yields are drawn too. This gives the same order.
  let buffer : Array[T?] = []
  group.add_defer(() => @tf.dispose(buffer))
  Stream::new(() => {
    while buffer.length() < size {
      buffer.push(self.next())
    }
    while !buffer.is_empty() {
      let i = (random.next() * buffer.length().to_double()).to_int()
      let last = buffer.pop().unwrap()
      let chosen = if i < buffer.length() {
        let x = buffer[i]
        buffer[i] = last
        x
      } else {
        last
      }
      if chosen is Some(_) {
        return chosen
      }
    }
    None
  })
}

///|
/// Reads up to `size` elements in advance while others are processed.
fn[T : @tf.TensorContainer] Stream::prefetch(
  self : Stream[T],
  size : Int32,
  group : @async.TaskGroup,
) -> Stream[T] {
  let queue : @async.Queue[Result[T?, Error]] = @async.Queue(
    kind=Blocking(size),
  )
  let mut started = false
  let mut waiting : T? = None
  group.add_defer(() => {
    @tf.dispose(waiting)
    while (queue.try_get() catch { _ => None }) is Some(r) {
      if r is Ok(x) {
        @tf.dispose(x)
      }
    }
  })
  async fn read() {
    for ;; {
      let r = Ok(self.next()) catch {
        // Whoever reads it decides about errors. The end of this task is not one.
        e if !@async.is_being_cancelled() => Err(e)
        e => raise e
      }
      waiting = if r is Ok(x) { x } else { None }
      queue.put(r)
      waiting = None
      if r is Ok(None) {
        break
      }
    }
  }
  Stream::new(() => {
    if !started {
      started = true
      group.spawn_bg(read, no_wait=true, allow_failure=true)
    }
    match queue.get() {
      Ok(x) => x
      Err(e) => raise e
    }
  })
}

///|
/// Goes on after errors for which `handler` returns true, and ends at others.
fn[T] Stream::handle_errors(
  self : Stream[T],
  handler : (Error) -> Bool,
) -> Stream[T] {
  Stream::new(() => {
    for ;; {
      return self.next() catch {
        e if @async.is_being_cancelled() => raise e
        e => {
          if handler(e) {
            continue
          }
          None
        }
      }
    }
  })
}
