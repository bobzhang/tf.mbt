// Running a plan. This only decides what runs next and keeps the results as long as
// they are needed; executor.mbt runs the operations.
//
// Loops make it interesting: the nodes between `Enter` and `Exit` run once per
// iteration, and iterations can overlap. So, results belong to a scope, which is an
// iteration of a particular loop, or the graph itself.

///|
/// What a node has computed. Outputs that are not there, like one of those of
/// `Switch`, are `None`.
priv struct Slot {
  items : Array[Item?]
  mut uses : Int32
}

///|
fn Slot::release(self : Slot) -> Unit {
  for item in self.items {
    if item is Some(item) {
      item.dispose()
    }
  }
}

///|
/// Running a loop from start to end.
priv struct Loop {
  name : String
  parent : Scope
  /// The iterations that are not finished yet.
  iterations : Array[Scope]
  /// Inputs that all iterations can use.
  constants : Map[Int32, Slot]
  /// The number of inputs that have not arrived yet.
  mut expected : Int32
}

///|
priv struct Scope {
  /// The loop this is an iteration of.
  loop_ : Loop?
  number : Int32
  slots : Map[Int32, Slot]
  /// How many inputs are missing, for steps where some have arrived. It is -1 for
  /// steps that ran.
  waiting : Map[Int32, Int32]
  /// The input that a `Merge` node takes.
  merged : Map[Int32, Int32]
  /// Loops inside of this scope that are running.
  loops : Map[String, Loop]
  /// Number of steps that are ready or running, and of loops.
  mut active : Int32
}

///|
fn Scope::new(loop_ : Loop?, number : Int32) -> Scope {
  {
    loop_,
    number,
    slots: Map([]),
    waiting: Map([]),
    merged: Map([]),
    loops: Map([]),
    active: 0,
  }
}

///|
/// Steps that can run now.
priv struct Job {
  step : Int32
  scope : Scope
}

///|
priv struct Execution {
  plan : Plan
  root : Scope
  /// Results that are available from the start. They are not owned.
  constants : Map[Int32, Array[Item?]]
  ready : Array[Job]
  /// All loops that are running, for cleaning up.
  loops : Array[Loop]
}

///|
fn Execution::new(
  plan : Plan,
  constants : Map[Int32, Array[Item?]],
) -> Execution {
  let execution = {
    plan,
    root: Scope::new(None, 0),
    constants,
    ready: [],
    loops: [],
  }
  for i, step in plan.steps {
    if step.waiting == 0 && !(step.source is (Weight | Feed)) {
      execution.enqueue(i, execution.root)
    }
  }
  execution
}

///|
fn Execution::enqueue(self : Execution, step : Int32, scope : Scope) -> Unit {
  scope.active += 1
  self.ready.push({ step, scope, })
}

///|
fn find_slot(scope : Scope, step : Int32) -> Slot? {
  match scope.slots.get(step) {
    Some(slot) => Some(slot)
    None => scope.loop_.bind(l => l.constants.get(step))
  }
}

///|
fn Execution::lookup(
  self : Execution,
  scope : Scope,
  source : (Int32, Int32),
) -> Item raise @tf.TfError {
  let items = match self.constants.get(source.0) {
    Some(items) => Some(items)
    None => find_slot(scope, source.0).map(slot => slot.items)
  }
  match items.bind(items => items.get(source.1)) {
    Some(Some(item)) => item
    _ =>
      raise InvalidArgument(
        "output \{source.1} of node \{self.plan.steps[source.0].node.name} (\{self.plan.steps[source.0].node.op}) is not available",
      )
  }
}

///|
/// The inputs of a step that is ready.
fn Execution::inputs(
  self : Execution,
  job : Job,
) -> Array[Item] raise @tf.TfError {
  let step = self.plan.steps[job.step]
  match step.source {
    Merge => {
      let i = job.scope.merged.get(job.step).unwrap_or(0)
      [self.lookup(job.scope, step.inputs[i])]
    }
    _ => step.inputs.map(input => self.lookup(job.scope, input))
  }
}

///|
/// Tells the consumers of a step in `scope` that its outputs are there.
fn Execution::notify(
  self : Execution,
  from : Int32,
  items : Array[Item?],
  scope : Scope,
) -> Unit {
  for consumer in self.plan.steps[from].consumers {
    let (to, output) = consumer
    if output >= 0 && !(items.get(output) is Some(Some(_))) {
      continue
    }
    let step = self.plan.steps[to]
    let waiting = scope.waiting.get(to).unwrap_or(step.waiting)
    if waiting < 0 {
      continue
    }
    if step.source is Merge && output >= 0 {
      scope.merged[to] = step.inputs.search((from, output)).unwrap_or(0)
      scope.waiting[to] = -1
      self.enqueue(to, scope)
    } else if waiting == 1 {
      scope.waiting[to] = -1
      self.enqueue(to, scope)
    } else {
      scope.waiting[to] = waiting - 1
    }
  }
}

///|
fn Execution::store(
  self : Execution,
  step : Int32,
  items : Array[Item?],
  scope : Scope,
) -> Unit {
  // Outputs that do not exist are never used.
  let mut uses = self.plan.steps[step].uses
  for consumer in self.plan.steps[step].consumers {
    if consumer.1 >= 0 && !(items.get(consumer.1) is Some(Some(_))) {
      uses -= 1
    }
  }
  let slot = { items, uses, }
  if uses > 0 {
    scope.slots[step] = slot
  } else {
    slot.release()
  }
  self.notify(step, items, scope)
}

///|
fn Execution::next_iteration(self : Execution, scope : Scope) -> Scope {
  guard scope.loop_ is Some(loop_) else { scope }
  for other in loop_.iterations {
    if other.number == scope.number + 1 {
      return other
    }
  }
  let next = Scope::new(Some(loop_), scope.number + 1)
  loop_.iterations.push(next)
  for step, slot in loop_.constants {
    self.notify(step, slot.items, next)
  }
  next
}

///|
/// Takes over the outputs of a step.
fn Execution::finish(
  self : Execution,
  job : Job,
  outputs : Array[Item?],
) -> Unit raise @tf.TfError {
  let step = self.plan.steps[job.step]
  let scope = job.scope
  match step.source {
    Enter(name, constant) => {
      let loop_ = match scope.loops.get(name) {
        Some(loop_) => loop_
        None => {
          let loop_ : Loop = {
            name,
            parent: scope,
            iterations: [],
            constants: Map([]),
            expected: self.plan.loops.get(name).unwrap_or(0),
          }
          loop_.iterations.push(Scope::new(Some(loop_), 0))
          scope.loops[name] = loop_
          scope.active += 1
          self.loops.push(loop_)
          loop_
        }
      }
      loop_.expected -= 1
      if constant {
        loop_.constants[job.step] = { items: outputs, uses: 0, }
        for iteration in loop_.iterations.copy() {
          self.notify(job.step, outputs, iteration)
        }
      } else {
        self.store(job.step, outputs, loop_.iterations[0])
      }
      if loop_.iterations.get(0) is Some(first) {
        self.check_finished(first)
      }
    }
    Exit => {
      guard scope.loop_ is Some(loop_) else {
        raise InvalidArgument("Cannot exit frame, the context is empty")
      }
      self.store(job.step, outputs, loop_.parent)
    }
    NextIteration => {
      guard scope.loop_ is Some(_) else {
        raise InvalidArgument(
          "Cannot increase frame iteration, the context is empty",
        )
      }
      self.store(job.step, outputs, self.next_iteration(scope))
    }
    Merge => {
      // The second output says which input it was.
      let i = scope.merged.get(job.step).unwrap_or(0)
      let index = @tf.tensor(i)
      self.store(job.step, outputs + [Some(Tensor(index))], scope)
    }
    _ => self.store(job.step, outputs, scope)
  }
  // The inputs are not needed any more.
  let used = match step.source {
    Merge => [step.inputs[scope.merged.get(job.step).unwrap_or(0)]]
    _ => step.inputs
  }
  for input in used {
    if scope.slots.get(input.0) is Some(slot) {
      slot.uses -= 1
      if slot.uses == 0 {
        slot.release()
        scope.slots.remove(input.0)
      }
    }
  }
  scope.active -= 1
  self.check_finished(scope)
}

///|
/// Frees what is left of an iteration if nothing can happen in it any more: results
/// whose consumers belong to a branch that did not run.
fn Execution::check_finished(self : Execution, scope : Scope) -> Unit {
  guard scope.loop_ is Some(loop_) else { return }
  while loop_.iterations.get(0) is Some(first) {
    // Earlier iterations can still cause something in this one.
    if first.active > 0 || (first.number == 0 && loop_.expected > 0) {
      return
    }
    for _, slot in first.slots {
      slot.release()
    }
    first.slots.clear()
    loop_.iterations.remove(0) |> ignore
  }
  if loop_.parent.loops.get(loop_.name) is Some(current) &&
    physical_equal(current, loop_) {
    for _, slot in loop_.constants {
      slot.release()
    }
    loop_.constants.clear()
    loop_.parent.loops.remove(loop_.name)
    if self.loops.search_by(l => physical_equal(l, loop_)) is Some(i) {
      self.loops.remove(i) |> ignore
    }
    loop_.parent.active -= 1
    self.check_finished(loop_.parent)
  }
}

///|
/// The results, which belong to the caller.
fn Execution::results(self : Execution) -> Array[Item] raise @tf.TfError {
  let results = []
  for output in self.plan.outputs {
    let item = self.lookup(self.root, output) catch {
      _ => {
        let node = self.plan.steps[output.0].node
        for result in results {
          Item::dispose(result)
        }
        raise InvalidArgument(
          "The output \{node.name} (\{node.op}) could not be computed. It has no output \{output.1}, or it belongs to a branch that did not run.",
        )
      }
    }
    results.push(item.share())
  }
  results
}

///|
/// Frees everything that is left.
fn Execution::dispose(self : Execution) -> Unit {
  for _, slot in self.root.slots {
    slot.release()
  }
  for loop_ in self.loops {
    for _, slot in loop_.constants {
      slot.release()
    }
    for iteration in loop_.iterations {
      for _, slot in iteration.slots {
        slot.release()
      }
    }
  }
}
