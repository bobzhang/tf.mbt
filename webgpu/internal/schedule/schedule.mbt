// Decides which shaders compute a result: what runs together, in which order, what every
// shader reads, and what it stores. Nothing runs here, and nothing here knows tensors or
// the GPU. The caller describes everything that waits, gets the whole list, and then runs
// it. So no decision depends on something that changes on the way.

///|
/// Something that has been computed, or can be. Nodes refer to others by position.
pub(all) struct Node {
  kind : Kind
  operands : Array[Operand]
  /// How many nodes and others refer to this one. If those that take part in a shader are
  /// not all, the result will be needed again.
  owners : Int32
  /// Store the result as soon as it is computed, if it will be needed again.
  keep : Bool
}

///|
#derive(Eq)
pub(all) enum Kind {
  /// In memory already
  Stored
  /// Element `i` depends on elements `i` of the operands, and on any of those that moved.
  Element
  /// A shader of its own, which never runs twice. It can go on with `Element` nodes, four
  /// elements at once if it is wide. All of its operands count as moved.
  Heavy(wide~ : Bool)
}

///|
pub(all) struct Operand {
  node : Int32
  /// Not only element `i` is read, so that the operand has to be in memory.
  moved : Bool
}

///|
/// A node that a shader reads from memory
#derive(Eq)
pub(all) struct Binding {
  node : Int32
  /// Four elements at once
  wide : Bool
}

///|
/// One shader
pub struct Dispatch {
  /// The heavy node that it starts with. Its operands are read as well.
  heavy : Int32?
  /// Everything else is computed four elements at once.
  wide : Bool
  /// The `Element` nodes that it computes, operands first
  parts : Array[Int32]
  /// What the parts read
  bindings : Array[Binding]
  /// What it stores. The first one is why the shader runs. There is none if the parts
  /// belong to a shader of the caller.
  outputs : Array[Int32]
}

///|
pub struct Schedule {
  /// In the order in which they have to run
  dispatches : Array[Dispatch]
  /// Nodes that are computed, but not stored, although something else refers to them. They
  /// should be kept the next time.
  repeated : Array[Int32]
}

///|
/// Tells how to compute the target and store it. No shader uses more than `max_buffers`
/// buffers, provided that every node has fewer operands than that. Nodes must not depend on
/// themselves.
///
/// With `inline=true`, the last one of the dispatches is a part for a shader of the caller,
/// which has one more buffer. It is not wide, and has neither outputs nor a heavy node.
pub fn schedule(
  nodes : Array[Node],
  target : Int32,
  max_buffers~ : Int32,
  inline~ : Bool = false,
) -> Schedule {
  let s = {
    nodes,
    max_buffers,
    stored: nodes.map(x => x.kind is Stored),
    owners: nodes.map(x => x.owners),
    keep: nodes.map(x => x.keep),
    result: { dispatches: [], repeated: [], },
  }
  s.store(target, inline~)
  s.result
}

///|
/// The state after the dispatches so far
priv struct Scheduler {
  nodes : Array[Node]
  max_buffers : Int32
  stored : Array[Bool]
  owners : Array[Int32]
  keep : Array[Bool]
  result : Schedule
}

///|
/// What one shader could compute
priv struct Region {
  heavy : Int32?
  wide : Bool
  parts : Array[Int32]
  /// The same node is bound once for reading elements in order, and once for any others,
  /// unless the shader handles single elements.
  bindings : Array[Binding]
  /// For every node, how often the region refers to it
  uses : FixedArray[Int32]
}

///|
/// Everything that leads to the target and is not in memory. Only one heavy node can be a
/// part. With `joins=false`, there is none, and the shader handles single elements.
fn Scheduler::region(self : Scheduler, target : Int32, joins~ : Bool) -> Region {
  let uses = FixedArray::make(self.nodes.length(), 0)
  let parts = []
  let mut bindings : Array[Binding] = []
  let mut heavy = None
  // Until the end, `wide` tells what is read in order.
  let read = (node : Int32, wide : Bool) => {
    for b in bindings {
      if b.node == node && b.wide == wide {
        return
      }
    }
    bindings.push({ node, wide, })
  }
  fn visit(x : Int32) -> Unit {
    uses[x] += 1
    if uses[x] > 1 {
      return
    }
    if self.stored[x] {
      read(x, true)
      return
    }
    match self.nodes[x].kind {
      Heavy(_) if joins && heavy is None => heavy = Some(x)
      Heavy(_) | Stored => read(x, true)
      Element => {
        for y in self.nodes[x].operands {
          if y.moved {
            read(y.node, false)
          } else {
            visit(y.node)
          }
        }
        parts.push(x)
      }
    }
  }

  visit(target)
  let wide = match heavy {
    Some(x) => self.nodes[x].kind is Heavy(wide=true)
    None => joins
  }
  if !wide {
    let all = bindings
    bindings = []
    for b in all {
      read(b.node, false)
    }
  }
  { heavy, wide, parts, bindings, uses, }
}

///|
/// How many buffers a region reads
fn Scheduler::inputs(self : Scheduler, region : Region) -> Int32 {
  let own = match region.heavy {
    Some(x) => self.nodes[x].operands.length()
    None => 0
  }
  own + region.bindings.length()
}

///|
/// Something that the region needs in memory, but is not there yet
fn Scheduler::missing(self : Scheduler, region : Region) -> Int32? {
  if region.heavy is Some(x) {
    for y in self.nodes[x].operands {
      if !self.stored[y.node] {
        return Some(y.node)
      }
    }
  }
  for b in region.bindings {
    if !self.stored[b.node] {
      return Some(b.node)
    }
  }
  None
}

///|
/// A part of what leads to the target that fits into a shader and saves the most buffers.
/// `None` if everything before the target is in memory.
fn Scheduler::split(self : Scheduler, target : Int32) -> Int32? {
  let mut found = None
  let mut at = target
  while true {
    let mut most = (0, 0)
    let mut next = None
    if self.nodes[at].kind is Element {
      for y in self.nodes[at].operands {
        if !y.moved && !self.stored[y.node] {
          let region = self.region(y.node, joins=true)
          let size = (self.inputs(region), region.parts.length())
          if next is None || size > most {
            most = size
            next = Some(y.node)
          }
        }
      }
    }
    guard next is Some(x) else { break }
    found = next
    if most.0 < self.max_buffers {
      break
    }
    at = x
  }
  found
}

///|
fn Scheduler::store(self : Scheduler, target : Int32, inline~ : Bool) -> Unit {
  while inline || !self.stored[target] {
    let region = self.region(target, joins=!inline)
    let inputs = self.inputs(region)
    if inputs >= self.max_buffers && self.split(target) is Some(x) {
      self.store(x, inline=false)
      continue
    }
    // Afterwards, more may be in memory than what was missing.
    if self.missing(region) is Some(x) {
      self.store(x, inline=false)
      continue
    }
    if inline {
      self.run({
        heavy: None,
        wide: false,
        parts: region.parts,
        bindings: region.bindings,
        outputs: [],
      })
      region.parts.each(x => self.repeat(x))
      return
    }
    let outputs = [target]
    let repeated = []
    let has_room = () => inputs + outputs.length() < self.max_buffers
    let is_shared = x => x != target && self.owners[x] > region.uses[x]
    for x in region.parts {
      if is_shared(x) {
        // Unless it is certain to be needed, it only gets its own memory when it would be
        // computed a second time.
        if self.keep[x] && has_room() {
          outputs.push(x)
        } else {
          repeated.push(x)
        }
      }
    }
    // Heavy work is never done twice: its result is stored if it may be needed again.
    let again = region.heavy is Some(x) &&
      (is_shared(x) || self.needs_heavy(region, x, repeated))
    if again && region.heavy is Some(x) {
      if !has_room() {
        self.store(x, inline=false)
        continue
      }
      outputs.push(x)
    }
    self.run({
      heavy: region.heavy,
      wide: region.wide,
      parts: region.parts,
      bindings: region.bindings,
      outputs,
    })
    repeated.each(x => self.repeat(x))
  }
}

///|
/// Whether the region computes one of these parts from its heavy node.
fn Scheduler::needs_heavy(
  self : Scheduler,
  region : Region,
  heavy : Int32,
  parts : Array[Int32],
) -> Bool {
  if parts.is_empty() {
    return false
  }
  let after = FixedArray::make(self.nodes.length(), false)
  after[heavy] = true
  for x in region.parts {
    for y in self.nodes[x].operands {
      if !y.moved && after[y.node] {
        after[x] = true
      }
    }
  }
  parts.iter().any(x => after[x])
}

///|
fn Scheduler::repeat(self : Scheduler, x : Int32) -> Unit {
  if !self.keep[x] {
    self.keep[x] = true
    self.result.repeated.push(x)
  }
}

///|
/// Adds a dispatch. What it stores does not need its operands any more.
fn Scheduler::run(self : Scheduler, dispatch : Dispatch) -> Unit {
  self.result.dispatches.push(dispatch)
  dispatch.outputs.each(x => self.stored[x] = true)
  for x in dispatch.outputs {
    self.nodes[x].operands.each(y => self.release(y.node))
  }
}

///|
fn Scheduler::release(self : Scheduler, x : Int32) -> Unit {
  self.owners[x] -= 1
  if self.owners[x] == 0 && !self.stored[x] {
    self.nodes[x].operands.each(y => self.release(y.node))
  }
}
