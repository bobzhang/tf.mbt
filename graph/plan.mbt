// Which nodes have to run to compute some outputs, and in which order.

///|
/// Where the outputs of a node come from.
priv enum Source {
  /// The operation, once all inputs have arrived.
  Run((OpCall) -> Array[Item] raise)
  /// Runs as soon as the first input has arrived.
  Merge
  /// Hands its input to one of its outputs. The consumers of the other don't run.
  Switch
  /// Hands its input to the first iteration of a loop, or if set, to all of them.
  Enter(String, Bool)
  /// Leaves a loop.
  Exit
  NextIteration
  /// Calls one of two functions.
  If(String, String)
  /// Calls the second function as long as the first returns true.
  While(String, String)
  Call(String)
  /// A constant that belongs to one branch of a condition, or to a loop.
  LocalWeight
  /// These are available from the start.
  Weight
  Feed
}

///|
priv struct Step {
  node : Node
  source : Source
  /// Indices of steps and their outputs.
  inputs : Array[(Int32, Int32)]
  /// Steps that use output `n`, or, if `n` is -1, just run after this one. A step can
  /// occur more than once.
  consumers : Array[(Int32, Int32)]
  /// The number of inputs that are not available from the start.
  waiting : Int32
  /// How often outputs are used as inputs, or as results of the graph.
  uses : Int32
  /// The inputs whose elements the operation needs. This is found out when it runs.
  mut reads : Array[Int32]
}

///|
priv struct Plan {
  steps : Array[Step]
  outputs : Array[(Int32, Int32)]
  /// For the name of a loop, how many inputs it has.
  loops : Map[String, Int32]
}

///|
/// Whether running this node depends on the outcome of a `Switch`, looking only at
/// nodes that compute nothing.
fn Graph::is_conditional(self : Graph, i : Int32) -> Bool {
  if self.conditional.get(i) is Some(known) {
    return known
  }
  let node = self.nodes[i]
  // This also ends the search in a cycle.
  self.conditional[i] = false
  let r = match node.op {
    "Switch" => true
    "Identity" | "Const" | "NoOp" =>
      node.controls.iter().any(j => self.is_conditional(j)) ||
      node.inputs.iter().any(e => self.is_conditional(e.0))
    _ => false
  }
  self.conditional[i] = r
  r
}

///|
fn Node::function(self : Node, key : String) -> String raise @tf.TfError {
  guard self.attrs.get(key) is Some(Func(name)) else {
    raise InvalidArgument(
      "node \{self.name} (\{self.op}) has no function \{key}",
    )
  }
  name
}

///|
fn Graph::source(
  self : Graph,
  i : Int32,
  custom : Map[String, CustomOp],
) -> Source raise @tf.TfError {
  let node = self.nodes[i]
  if custom.get(node.op) is Some(f) {
    return Run(c => tensors(f(c)))
  }
  match node.op {
    "Const" => if self.is_conditional(i) { LocalWeight } else { Weight }
    "Merge" => Merge
    "Switch" => Switch
    "Enter" => {
      let frame = match node.attrs.get("frame_name") {
        Some(Text(name)) => name
        _ => ""
      }
      Enter(frame, node.attrs.get("is_constant") is Some(Flag(true)))
    }
    "Exit" => Exit
    "NextIteration" => NextIteration
    "If" | "StatelessIf" =>
      If(node.function("then_branch"), node.function("else_branch"))
    "While" | "StatelessWhile" =>
      While(node.function("cond"), node.function("body"))
    "PartitionedCall" | "StatefulPartitionedCall" => Call(node.function("f"))
    op =>
      match find_op(op) {
        Some(run) => Run(run)
        None =>
          raise Unsupported(
            "node \{node.name}: the operation \{op} is not supported. It can be added with `custom_ops`.",
          )
      }
  }
}

///|
/// Plans how to compute `outputs` from `feeds`, both given by nodes and the number of
/// an output.
fn Graph::plan(
  self : Graph,
  feeds : Array[(Int32, Int32)],
  outputs : Array[(Int32, Int32)],
  custom : Map[String, CustomOp],
) -> Plan raise @tf.TfError {
  // Collect everything that the outputs depend on.
  let position : Map[Int32, Int32] = Map([])
  let order = []
  let sources = []
  let frontier = outputs.rev().map(o => o.0)
  let missing = []
  while frontier.pop() is Some(i) {
    if position.contains(i) {
      continue
    }
    let node = self.nodes[i]
    let source = if feeds.iter().any(f => f.0 == i) {
      Source::Feed
    } else if node.op == "Placeholder" {
      missing.push(node.name)
      Feed
    } else {
      self.source(i, custom)
    }
    position[i] = order.length()
    order.push(i)
    sources.push(source)
    if source is (Weight | Feed) {
      continue
    }
    for j in node.controls {
      frontier.push(j)
    }
    for input in node.inputs {
      frontier.push(input.0)
    }
  }
  guard missing.is_empty() else {
    let names = outputs.map(o => self.nodes[o.0].name).join(", ")
    raise InvalidArgument(
      "Cannot compute the outputs [\{names}] from the provided inputs. Missing the following inputs: [\{missing.join(", ")}]",
    )
  }
  // Connect the nodes.
  let at_start = sources.map(s => s is (Weight | Feed))
  let consumers = order.map(_ => [])
  let uses = Array::make(order.length(), 0)
  let waiting = Array::make(order.length(), 0)
  let loops : Map[String, Int32] = Map([])
  for k, i in order {
    if at_start[k] {
      continue
    }
    let node = self.nodes[i]
    for j in node.controls {
      let from = position[j]
      if !at_start[from] {
        consumers[from].push((k, -1))
        waiting[k] += 1
      }
    }
    for input in node.inputs {
      let from = position[input.0]
      uses[from] += 1
      if !at_start[from] {
        consumers[from].push((k, input.1))
        waiting[k] += 1
      }
    }
    if sources[k] is Enter(frame, _) {
      loops[frame] = loops.get(frame).unwrap_or(0) + 1
    }
  }
  for o in outputs {
    uses[position[o.0]] += 1
  }
  {
    steps: order.mapi((k, i) => {
      let node = self.nodes[i]
      {
        node,
        source: sources[k],
        inputs: if at_start[k] {
          []
        } else {
          node.inputs.map(input => (position[input.0], input.1))
        },
        consumers: consumers[k],
        waiting: waiting[k],
        uses: uses[k],
        reads: [],
      }
    }),
    outputs: outputs.map(o => (position[o.0], o.1)),
    loops,
  }
}
