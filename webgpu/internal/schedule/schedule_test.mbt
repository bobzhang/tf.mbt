///|
fn stored() -> @schedule.Node {
  { kind: Stored, operands: [], owners: 1, keep: false, }
}

///|
/// Operands that moved are negative: `-1 - node`.
fn node(
  kind : @schedule.Kind,
  operands : Array[Int32],
  owners~ : Int32 = 1,
  keep~ : Bool = false,
) -> @schedule.Node {
  let operands = operands.map(x => {
    if x < 0 {
      @schedule.Operand::{ node: -1 - x, moved: true, }
    } else {
      { node: x, moved: false, }
    }
  })
  { kind, operands, owners, keep, }
}

///|
/// For example `heavy 2, compute 4 5 from 3w -> 5 2`, where `w` is a wide binding.
fn describe(s : @schedule.Schedule) -> String {
  let lines = s.dispatches.map(d => {
    let words = []
    if d.heavy is Some(x) {
      words.push("heavy \{x}\{if d.wide { "" } else { " narrow" }}")
    }
    if !d.parts.is_empty() {
      words.push("compute \{d.parts.map(x => x.to_string()).join(" ")}")
    }
    if !d.bindings.is_empty() {
      let from = d.bindings.map(b => "\{b.node}\{if b.wide { "w" } else { "" }}")
      words.push("from \{from.join(" ")}")
    }
    words.push("-> \{d.outputs.map(x => x.to_string()).join(" ")}")
    words.join(" ")
  })
  if !s.repeated.is_empty() {
    lines.push("again \{s.repeated.map(x => x.to_string()).join(" ")}")
  }
  lines.join("\n")
}

///|
test "a chain is one shader" {
  let nodes = [
    stored(),
    stored(),
    node(Element, [0, 1]),
    node(Element, [2, -2]),
    node(Element, [3]),
  ]
  // Node 1 is read in order and in another one.
  inspect(
    describe(@schedule.schedule(nodes, 4, max_buffers=8)),
    content="compute 2 3 4 from 0w 1w 1 -> 4",
  )
  inspect(
    describe(@schedule.schedule(nodes, 4, max_buffers=8, inline=true)),
    content=(
      #|compute 2 3 4 from 0 1 -> 
      #|again 2 3 4
    ),
  )
}

///|
test "heavy shaders go on with what follows" {
  let nodes = wide => {
    [
      stored(),
      stored(),
      stored(),
      node(Heavy(wide~), [-1, -2]),
      node(Element, [3, 2]),
      node(Element, [4]),
    ]
  }
  inspect(
    describe(@schedule.schedule(nodes(true), 5, max_buffers=8)),
    content="heavy 3 compute 4 5 from 2w -> 5",
  )
  inspect(
    describe(@schedule.schedule(nodes(false), 5, max_buffers=8)),
    content="heavy 3 narrow compute 4 5 from 2 -> 5",
  )
  inspect(
    describe(@schedule.schedule(nodes(true), 3, max_buffers=8)),
    content="heavy 3 -> 3",
  )
  // The caller has a shader already.
  inspect(
    describe(@schedule.schedule(nodes(true), 5, max_buffers=8, inline=true)),
    content=(
      #|heavy 3 -> 3
      #|compute 4 5 from 3 2 -> 
      #|again 4 5
    ),
  )
}

///|
test "only one heavy node takes part" {
  let nodes = [
    stored(),
    node(Heavy(wide=true), [-1, -1]),
    node(Heavy(wide=true), [-1, -1]),
    node(Element, [1, 2]),
  ]
  inspect(
    describe(@schedule.schedule(nodes, 3, max_buffers=8)),
    content=(
      #|heavy 2 -> 2
      #|heavy 1 compute 3 from 2w -> 3
    ),
  )
}

///|
test "what is needed again" {
  let nodes = (owners, keep) => {
    [
      stored(),
      node(Heavy(wide=true), [-1]),
      node(Element, [1], owners~, keep~),
      node(Element, [2]),
    ]
  }
  inspect(
    describe(@schedule.schedule(nodes(1, false), 3, max_buffers=8)),
    content="heavy 1 compute 2 3 -> 3",
  )
  // It can be repeated from the heavy node.
  inspect(
    describe(@schedule.schedule(nodes(2, false), 3, max_buffers=8)),
    content=(
      #|heavy 1 compute 2 3 -> 3 1
      #|again 2
    ),
  )
  // That is not needed any more.
  inspect(
    describe(@schedule.schedule(nodes(2, true), 3, max_buffers=8)),
    content="heavy 1 compute 2 3 -> 3 2",
  )
  // No room for a second result
  inspect(
    describe(@schedule.schedule(nodes(2, true), 3, max_buffers=2)),
    content=(
      #|heavy 1 -> 1
      #|compute 2 3 from 1w -> 3
    ),
  )
}

///|
test "what was stored does not need its operands any more" {
  let nodes = [
    stored(),
    stored(),
    node(Element, [0], owners=2),
    node(Element, [2, 1]),
    node(Heavy(wide=true), [-4]),
    node(Element, [2, 4]),
  ]
  // The second shader is the last one that needs node 2, so it does not store it.
  inspect(
    describe(@schedule.schedule(nodes, 5, max_buffers=8)),
    content=(
      #|compute 2 3 from 0w 1w -> 3
      #|heavy 4 compute 2 5 from 0w -> 5
      #|again 2
    ),
  )
}

///|
test "long sums are split where the most fits" {
  let nodes = Array::makei(16, _ => stored())
  nodes.push(node(Element, [0, 1]))
  for k in 2..<16 {
    nodes.push(node(Element, [14 + k, k]))
  }
  inspect(
    describe(@schedule.schedule(nodes, 30, max_buffers=8)),
    content=(
      #|compute 16 17 18 19 20 21 from 0w 1w 2w 3w 4w 5w 6w -> 21
      #|compute 22 23 24 25 26 27 from 21w 7w 8w 9w 10w 11w 12w -> 27
      #|compute 28 29 30 from 27w 13w 14w 15w -> 30
    ),
  )
}

///|
/// The numbers after 0 of a simple generator
struct Random {
  mut state : UInt32
}

///|
fn Random::below(self : Random, n : Int32) -> Int32 {
  self.state = self.state * 1664525 + 1013904223
  ((self.state >> 12) % n.reinterpret_as_uint()).reinterpret_as_int()
}

///|
fn random_nodes(random : Random) -> Array[@schedule.Node] {
  let nodes = []
  let n = random.below(24) + 4
  for i in 0..<n {
    if i < 3 || random.below(4) == 0 {
      nodes.push(stored())
      continue
    }
    let operands = []
    let heavy = random.below(4) == 0
    for _ in 0..<=random.below(3) {
      // Mostly recent ones, which makes long chains
      let x = if random.below(3) == 0 {
        random.below(i)
      } else {
        i - 1 - random.below(3)
      }
      operands.push(if heavy || random.below(6) == 0 { -1 - x } else { x })
    }
    let kind : @schedule.Kind = if heavy {
      Heavy(wide=random.below(2) == 0)
    } else {
      Element
    }
    nodes.push(node(kind, operands, keep=random.below(4) == 0))
  }
  // Some are only referred to by others.
  let owners = Array::makei(n, _ => if random.below(3) == 0 { 1 } else { 0 })
  for x in nodes {
    for y in x.operands {
      owners[y.node] += 1
    }
  }
  nodes.mapi((i, x) => { ..x, owners: owners[i], })
}

///|
/// Stands for a number that depends on all operands.
fn mix(i : Int32, values : Array[Int32]) -> Int32 {
  values.fold(init=i + 17, (a, x) => a * 31 + x)
}

///|
test "schedules of random graphs are correct" {
  let random = { state: 7, }
  for round in 0..<4000 {
    let nodes = random_nodes(random)
    let expected = []
    for i, x in nodes {
      expected.push(mix(i, x.operands.map(y => expected[y.node])))
    }
    let max_buffers = random.below(6) + 4
    let inline = random.below(4) == 0
    let target = nodes.length() - 1 - random.below(3)
    guard !(nodes[target].kind is Stored) else { continue }
    if inline && nodes[target].kind is Heavy(_) {
      continue
    }
    let s = @schedule.schedule(nodes, target, max_buffers~, inline~)
    let memory = nodes.mapi((i, x) => {
      if x.kind is Stored {
        Some(expected[i])
      } else {
        None
      }
    })
    let heavy_runs = nodes.map(_ => 0)
    for k, d in s.dispatches {
      let last = k == s.dispatches.length() - 1
      let known = nodes.map(_ => None)
      let mut buffers = d.bindings.length() + d.outputs.length()
      if d.heavy is Some(x) {
        let { kind, operands, .. } = nodes[x]
        assert_true(kind == Heavy(wide=d.wide))
        // Panics if an operand is not in memory yet.
        known[x] = Some(mix(x, operands.map(y => memory[y.node].unwrap())))
        heavy_runs[x] += 1
        buffers += operands.length()
      }
      for i, b in d.bindings {
        assert_true(memory[b.node] is Some(_))
        assert_false(d.bindings[:i].contains(b))
      }
      for x in d.parts {
        let values = nodes[x].operands.map(y => {
          if !y.moved && known[y.node] is Some(value) {
            value
          } else {
            let wide = d.wide && !y.moved
            guard d.bindings.contains({ node: y.node, wide, }) else {
              abort("round \{round}: no binding for \{y.node}")
            }
            memory[y.node].unwrap()
          }
        })
        known[x] = Some(mix(x, values))
      }
      if inline && last {
        assert_true(d.outputs.is_empty() && !d.wide && d.heavy is None)
        assert_eq(known[target], Some(expected[target]))
        buffers += 1
      } else {
        assert_false(d.outputs.is_empty())
      }
      for x in d.outputs {
        // Nothing is stored twice.
        assert_true(memory[x] is None)
        memory[x] = Some(known[x].unwrap())
        assert_eq(memory[x], Some(expected[x]))
      }
      assert_true(buffers <= max_buffers)
    }
    if !inline {
      assert_true(memory[target] is Some(_))
      assert_eq(s.dispatches.last().unwrap().outputs[0], target)
    }
    // A heavy node that ran is in memory, or nothing needs it any more.
    for i, runs in heavy_runs {
      assert_true(runs <= 1)
      if runs == 1 && memory[i] is None {
        assert_false(is_needed(nodes, memory, i))
      }
    }
    for x in s.repeated {
      assert_true(nodes[x].kind is Element && !nodes[x].keep)
    }
  }
}

///|
/// Whether something refers to a node that has not been computed for good.
fn is_needed(
  nodes : Array[@schedule.Node],
  memory : Array[Int32?],
  i : Int32,
) -> Bool {
  let mut inside = 0
  for k, x in nodes {
    for y in x.operands {
      if y.node == i {
        inside += 1
        if memory[k] is None && is_needed(nodes, memory, k) {
          return true
        }
      }
    }
  }
  nodes[i].owners > inside
}
