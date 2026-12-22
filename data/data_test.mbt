// All of these are asynchronous, which moon can't test with wasm-gc.

///|
fn numbers(n : Int32) -> @data.Dataset[Int32] {
  @data.from_array(Array::makei(n, i => i))
}

///|
async test "shuffles in the same order as tfjs" {
  for c in shuffles {
    let (n, size, seed, first, second) = c
    let d = numbers(n).shuffle(size, seed~)
    assert_eq(d.to_array(), first)
    assert_eq(d.to_array(), second)
  }
  let fixed = numbers(30).shuffle(30, reshuffle_each_iteration=false)
  assert_eq(fixed.to_array(), fixed.to_array())
}

///|
fn show(value : @data.Value) -> String {
  match value {
    Missing => "?"
    Number(x) if x.is_inf() => "null"
    Number(x) => Json::number(x).stringify()
    Text(s) => Json::string(s).stringify()
    Tensor(_) => "tensor"
  }
}

///|
async test "reads tables like tfjs" {
  for c in tables {
    let (text, delimiter, expected) = c
    let table = if delimiter == " " {
      @data.csv(@data.text(text), delimit_whitespace=true)
    } else {
      @data.csv(@data.text(text), delimiter=delimiter.get_char(0).unwrap())
    }
    let rows = table.rows().to_array()
    let actual = rows.map(row => {
      row.features.iter().map(e => "\{e.0}=\{show(e.1)}").join(";")
    })
    assert_eq(actual, expected)
  }
}

///|
async test "transforming elements" {
  let d = numbers(10)
  assert_eq(d.map(x => x * 2).take(3).to_array(), [0, 2, 4])
  assert_eq(d.filter(x => x % 3 == 0).to_array(), [0, 3, 6, 9])
  assert_eq(d.skip(7).to_array(), [7, 8, 9])
  assert_eq(d.skip(20).to_array(), [])
  assert_eq(d.take(2).concat(d.skip(9)).to_array(), [0, 1, 9])
  assert_eq(d.take(2).repeat(count=3).to_array(), [0, 1, 0, 1, 0, 1])
  assert_eq(d.take(3).repeat().take(5).to_array(), [0, 1, 2, 0, 1])
  assert_eq(d.take(0).repeat().take(5).to_array(), [])
  assert_eq(d.take(4).flat_map(x => Array::make(x, x)).to_array(), [
    1, 2, 2, 3, 3, 3,
  ])
  assert_eq(@data.zip(d, d.skip(8).map(x => x.to_string())).to_array(), [
    (0, "8"),
    (1, "9"),
  ])
  assert_eq(@data.zip_all([d, d.skip(1), d]).take(2).to_array(), [
    [0, 1, 0],
    [1, 2, 1],
  ])
  assert_eq(
    d.batch_with(4, xs => xs.fold(init=0, (a, b) => a + b)).to_array(),
    [6, 22, 17],
  )
}

///|
async test "sizes" {
  let d = numbers(10)
  assert_eq(d.size, Known(10))
  assert_eq(d.skip(3).size, Known(7))
  assert_eq(d.skip(30).size, Known(0))
  assert_eq(d.take(30).size, Known(10))
  assert_eq(d.repeat().size, Infinite)
  assert_eq(d.repeat().take(30).size, Known(30))
  assert_eq(d.repeat(count=2).concat(d).size, Known(30))
  assert_eq(d.filter(_ => true).size, Unknown)
  assert_eq(@data.zip(d, d.repeat()).size, Known(10))
  let tensors = d.map(x => @tf.scalar(x.to_double()))
  assert_eq(tensors.batch(3).size, Known(4))
  assert_eq(tensors.batch(3, small_last_batch=false).size, Known(3))
  let error = try d.repeat().to_array() catch {
    e => "\{e}"
  } noraise {
    _ => ""
  }
  assert_true(error.contains("infinite"))
}

///|
async test "batches of tensors" {
  let d = numbers(5).map(x => {
    let x = @tf.scalar(x.to_double())
    (x, { "square": x.square(), "pair": @tf.stack([x, x]) })
  })
  let batches = d.batch(2).to_array()
  assert_eq(batches.length(), 3)
  let (x, map) = batches[1]
  assert_eq(x.data(), [2, 3])
  assert_eq(map["square"].data(), [4, 9])
  assert_eq(map["pair"].shape, [2, 2])
  assert_eq(batches[2].0.shape, [1])
  assert_eq(d.batch(2, small_last_batch=false).to_array().length(), 2)
}

///|
async test "prefetching works in the background" {
  let log = []
  let d = numbers(4)
    .map_async(x => {
      @async.sleep(1)
      log.push("read \{x}")
      x
    })
    .prefetch(4)
  d.for_each(x => {
    // Everything is read while the first element is used.
    @async.sleep(100)
    log.push("use \{x}")
  })
  assert_eq(log, [
    "read 0", "read 1", "read 2", "read 3", "use 0", "use 1", "use 2", "use 3",
  ])
}

///|
async test "calls at the same time keep the order" {
  let mut running = 0
  let mut most = 0
  let r = numbers(9)
    .map_async(
      x => {
        running += 1
        most = Int32::max(most, running)
        @async.sleep(if x % 3 == 0 { 20 } else { 1 })
        running -= 1
        x
      },
      max_concurrency=3,
    )
    .to_array()
  assert_eq(r, [0, 1, 2, 3, 4, 5, 6, 7, 8])
  assert_eq(most, 3)
}

///|
async test "errors" {
  let odd = numbers(6).map(x => if x % 2 == 0 { fail("even") } else { x })
  assert_eq(odd.handle_errors(_ => true).to_array(), [1, 3, 5])
  assert_eq(odd.handle_errors(_ => false).to_array(), [])
  for d in [odd, odd.prefetch(2), odd.map_async(x => x, max_concurrency=2)] {
    try d.to_array() |> ignore catch {
      e => assert_true("\{e}".contains("even"))
    } noraise {
      _ => fail("expected an error")
    }
  }
}

///|
async test "lines in pieces of any size" {
  let content = @utf8.encode("\u{feff}Zürich\r\n\nNew York\n東京")
  for size in 1..<12 {
    let source = @data.Source::new("pieces", () => {
      let mut i = 0
      () => {
        if i >= content.length() {
          return None
        }
        let end = Int32::min(i + size, content.length())
        let piece = content[i:end].to_owned()
        i = end
        Some(piece)
      }
    })
    assert_eq(source.lines().to_array(), ["Zürich", "", "New York", "東京"])
  }
}

///|
let houses =
  #|id,city,size,garden,price
  #|1,"Paris, ""center""",70,true,200
  #|2,Rome,,0,150.5
  #|3,007,120.7,TRUE,300
  #|

///|
async test "configured columns" {
  let table = @data.csv(@data.text(houses), columns={
    "city": @data.column(dtype=Str),
    "size": @data.column(dtype=I32, default=Number(50)),
    "garden": @data.column(dtype=Bool),
    "price": @data.column(label=true),
  })
  assert_eq(table.names(), ["id", "city", "size", "garden", "price"])
  let batch = table.rows().batch(3).to_array()[0]
  guard batch.features["city"] is Tensor(cities) else { fail("not a tensor") }
  assert_eq(cities.strings(), ["Paris, \"center\"", "Rome", "007"])
  batch.features.remove("city")
  assert_eq(batch.xs().shape, [3, 3])
  assert_eq(batch.xs().data(), [1, 70, 1, 2, 50, 0, 3, 120, 1])
  assert_eq(batch.ys().data(), [200, 150.5, 300])
  // Only some columns
  let table = @data.csv(
    @data.text(houses),
    columns={ "price": @data.column(), "size": @data.column() },
    configured_only=true,
  )
  assert_eq(table.names(), ["size", "price"])
  let rows = table.rows().to_array()
  assert_eq(rows[0].xs().data(), [70, 200])
  assert_true(rows[1].xs().data()[0].is_nan())
}

///|
async fn error_of(f : async () -> Unit) -> String {
  try f() catch {
    e => "\{e}"
  } noraise {
    _ => "no error"
  }
}

///|
async test "errors in tables" {
  let check = async fn(text, columns, column_names, has_header, expected) {
    let table = @data.csv(
      @data.text(text),
      columns~,
      column_names?,
      has_header~,
    )
    let actual = error_of(() => table.rows().to_array() |> ignore)
    assert_true(actual.contains(expected), msg=actual)
  }
  let none : Map[String, @data.Column] = Map([])
  check("", none, None, true, "No data was found")
  check("a,a\n1,2", none, None, true, "Duplicate column names found: a")
  check(
    "a,b\n1",
    none,
    None,
    true,
    "Should have 2 elements in a row, but got 1",
  )
  check("1,2", none, None, false, "Column names must be provided")
  check("a,b\n1,2", none, Some(["x"]), true, "does not match the length")
  check(
    "a,b\n1,2",
    { "c": @data.column() },
    None,
    true,
    "does not match any of the column names",
  )
  let price = { "b": @data.column(label=true) }
  check("a,b\n1,", price, None, true, "Required column b is empty")
  let table = @data.csv(@data.text("1,2\n3,x"), has_header=false, column_names=[
    "p", "q",
  ])
  assert_eq(table.rows().to_array()[0].features["q"] is Number(2), true)
  let mixed = error_of(() => table.rows().batch(2).to_array() |> ignore)
  assert_true(mixed.contains("q: cannot batch numbers and text"))
}

///|
async test "files" {
  let source = @data.file("tools/oracle/graph_cases.cjs")
  let lines = source.lines().to_array()
  assert_true(lines[0].has_prefix("// Graphs to run with tfjs"))
  let chunks = source.chunks().map(b => b.length()).to_array()
  assert_true(chunks.length() > 0)
  let missing = @data.file("no such file")
  assert_true(
    error_of(() => missing.lines().to_array() |> ignore) != "no error",
  )
}
