// Running operations and functions, with and without waiting for the device.

///|
/// What all executions of a model share.
priv struct Runtime {
  weights : Map[String, @tf.Tensor]
  functions : Map[String, Graph]
  tables : Map[String, HashTable]
  custom : Map[String, CustomOp]
}

///|
fn Runtime::function(self : Runtime, name : String) -> Graph raise @tf.TfError {
  guard self.functions.get(name) is Some(graph) else {
    raise InvalidArgument("The graph has no function \{name}")
  }
  graph
}

///|
/// Adds the node to the message of an error.
fn Node::error(self : Node, error : Error) -> Error {
  let place = "node \{self.name} (\{self.op}): "
  match error {
    @tf.TfError::ShapeMismatch(s) => @tf.TfError::ShapeMismatch(place + s)
    @tf.TfError::InvalidArgument(s) => @tf.TfError::InvalidArgument(place + s)
    @tf.TfError::Unsupported(s) => @tf.TfError::Unsupported(place + s)
    e => e
  }
}

///|
/// Prepares the execution of a graph.
fn Runtime::start(
  self : Runtime,
  graph : Graph,
  feeds : Array[(Int32, Int32)],
  values : Array[Item],
  outputs : Array[(Int32, Int32)],
) -> Execution raise @tf.TfError {
  let show = (refs : Array[(Int32, Int32)]) => {
    refs.map(r => "\{r.0}:\{r.1}").join(",")
  }
  let key = "\{show(feeds)}->\{show(outputs)}"
  let plan = match graph.plans.get(key) {
    Some(plan) => plan
    None => {
      let plan = graph.plan(feeds, outputs, self.custom)
      graph.plans[key] = plan
      plan
    }
  }
  let constants : Map[Int32, Array[Item?]] = Map([])
  for i, step in plan.steps {
    match step.source {
      Weight => constants[i] = [Some(self.weight(step.node))]
      Feed => {
        let items : Array[Item?] = []
        for k, feed in feeds {
          if physical_equal(graph.nodes[feed.0], step.node) {
            while items.length() <= feed.1 {
              items.push(None)
            }
            items[feed.1] = Some(values[k])
          }
        }
        constants[i] = items
      }
      _ => ()
    }
  }
  Execution::new(plan, constants)
}

///|
fn Runtime::weight(self : Runtime, node : Node) -> Item raise @tf.TfError {
  guard self.weights.get(node.name) is Some(x) else {
    raise InvalidArgument(
      "The weights of the model have no value for \{node.name}",
    )
  }
  Tensor(x)
}

///|
/// Runs an operation. The outputs are new tensors.
fn Runtime::run_op(
  self : Runtime,
  step : Step,
  run : (OpCall) -> Array[Item] raise,
  inputs : Array[Item],
  arena : Arena,
  arrived : Array[Bool],
) -> Array[Item?] raise {
  let call : OpCall = {
    name: step.node.name,
    op: step.node.op,
    attrs: step.node.attrs,
    items: inputs,
    arena,
    tables: self.tables,
    arrived,
  }
  let outputs = @tf.tidy(() => run(call))
  outputs.map(item => {
    let reused = match item {
      Tensor(x) =>
        inputs.iter().any(i => i is Tensor(y) && physical_equal(x, y))
      _ => false
    }
    Some(if reused { item.share() } else { item })
  })
}

///|
/// Runs one of the nodes that direct the flow.
fn Runtime::run_control(
  self : Runtime,
  step : Step,
  inputs : Array[Item],
) -> Array[Item?] raise {
  match step.source {
    LocalWeight => [Some(self.weight(step.node).share())]
    Switch => {
      let data = inputs[0].share()
      if condition(inputs[1]) {
        [None, Some(data)]
      } else {
        [Some(data), None]
      }
    }
    // `Merge` has just the input that arrived.
    _ => [Some(inputs[0].share())]
  }
}

///|
fn condition(item : Item) -> Bool raise @tf.TfError {
  guard item is Tensor(x) else {
    raise InvalidArgument("a condition must be a tensor")
  }
  match x.dtype {
    Str => x.strings() is [s, ..] && s != ""
    _ => x.data() is [x, ..] && x != 0
  }
}

///|
/// Makes the elements of a condition available, so that reading them does not block.
async fn read_condition(item : Item) -> Unit {
  if item is Tensor(x) {
    x.read() |> ignore
  }
}

///|
fn dispose_all(items : Array[Item]) -> Unit {
  for item in items {
    item.dispose()
  }
}

///|
/// Positions of all inputs or outputs of a function.
fn positions(graph : Graph, infos : Array[TensorInfo]) -> Array[(Int32, Int32)] {
  infos.map(info => graph.find(info.name).unwrap_or((0, 0)))
}

///|
fn check_arguments(
  name : String,
  graph : Graph,
  args : Array[Item],
) -> Unit raise @tf.TfError {
  guard graph.inputs.length() == args.length() else {
    raise InvalidArgument(
      "function \{name} has \{graph.inputs.length()} arguments, but got \{args.length()}",
    )
  }
}

///|
/// Computes outputs of a graph. They belong to the caller.
fn Runtime::execute(
  self : Runtime,
  graph : Graph,
  feeds : Array[(Int32, Int32)],
  values : Array[Item],
  outputs : Array[(Int32, Int32)],
  arena : Arena,
) -> Array[Item] raise {
  let execution = self.start(graph, feeds, values, outputs)
  defer execution.dispose()
  while execution.ready.pop() is Some(job) {
    let step = execution.plan.steps[job.step]
    let results = self.run_step(step, execution.inputs(job), arena) catch {
      e => raise step.node.error(e)
    }
    execution.finish(job, results)
  }
  execution.results()
}

///|
fn Runtime::run_step(
  self : Runtime,
  step : Step,
  inputs : Array[Item],
  arena : Arena,
) -> Array[Item?] raise {
  match step.source {
    Run(run) => self.run_op(step, run, inputs, arena, [])
    If(yes, no) => {
      let name = if condition(inputs[0]) { yes } else { no }
      self.call(name, inputs[1:].to_owned(), arena).map(x => Some(x))
    }
    While(cond, body) => {
      let mut state = inputs.map(x => x.share())
      errdefer dispose_all(state)
      for ;; {
        let test_ = self.call(cond, state, arena)
        let go_on = condition(test_[0])
        dispose_all(test_)
        if !go_on {
          break
        }
        let next = self.call(body, state, arena)
        dispose_all(state)
        state = next
      }
      state.map(x => Some(x))
    }
    Call(name) => self.call(name, inputs, arena).map(x => Some(x))
    _ => self.run_control(step, inputs)
  }
}

///|
fn Runtime::call(
  self : Runtime,
  name : String,
  args : Array[Item],
  arena : Arena,
) -> Array[Item] raise {
  let graph = self.function(name)
  check_arguments(name, graph, args)
  let feeds = positions(graph, graph.inputs)
  self.execute(graph, feeds, args, positions(graph, graph.outputs), arena)
}

///|
/// Like `execute`, without blocking while the device is busy.
async fn Runtime::execute_async(
  self : Runtime,
  graph : Graph,
  feeds : Array[(Int32, Int32)],
  values : Array[Item],
  outputs : Array[(Int32, Int32)],
  arena : Arena,
) -> Array[Item] {
  let execution = self.start(graph, feeds, values, outputs)
  defer execution.dispose()
  while execution.ready.pop() is Some(job) {
    let step = execution.plan.steps[job.step]
    let results = self.run_step_async(step, execution.inputs(job), arena) catch {
      e => raise step.node.error(e)
    }
    execution.finish(job, results)
  }
  execution.results()
}

///|
async fn Runtime::run_step_async(
  self : Runtime,
  step : Step,
  inputs : Array[Item],
  arena : Arena,
) -> Array[Item?] {
  match step.source {
    Run(run) => {
      let arrived = Array::make(inputs.length(), false)
      // Operations say what they need by failing. The next time it is known.
      let mut outputs = None
      while outputs is None {
        for i in step.reads {
          if !arrived[i] && inputs[i] is Tensor(x) {
            x.read() |> ignore
            arrived[i] = true
          }
        }
        outputs = Some(self.run_op(step, run, inputs, arena, arrived)) catch {
          NeedsData(i) => {
            step.reads = step.reads + [i]
            None
          }
          e => raise e
        }
      }
      outputs.unwrap()
    }
    If(yes, no) => {
      read_condition(inputs[0])
      let name = if condition(inputs[0]) { yes } else { no }
      self.call_async(name, inputs[1:].to_owned(), arena).map(x => Some(x))
    }
    While(cond, body) => {
      let mut state = inputs.map(x => x.share())
      errdefer dispose_all(state)
      for ;; {
        let test_ = self.call_async(cond, state, arena)
        read_condition(test_[0])
        let go_on = condition(test_[0])
        dispose_all(test_)
        if !go_on {
          break
        }
        let next = self.call_async(body, state, arena)
        dispose_all(state)
        state = next
      }
      state.map(x => Some(x))
    }
    Call(name) => self.call_async(name, inputs, arena).map(x => Some(x))
    Switch => {
      read_condition(inputs[1])
      self.run_control(step, inputs)
    }
    _ => self.run_control(step, inputs)
  }
}

///|
async fn Runtime::call_async(
  self : Runtime,
  name : String,
  args : Array[Item],
  arena : Arena,
) -> Array[Item] {
  let graph = self.function(name)
  check_arguments(name, graph, args)
  let feeds = positions(graph, graph.inputs)
  self.execute_async(graph, feeds, args, positions(graph, graph.outputs), arena)
}
