///|
async test "a model is saved to files" {
  let files = @io.files("_build/tf_io_test.json")
  files.save(example())
  assert_same(files.load(), example())
  // Shorter content replaces all of the old one.
  let small = { ..example(), weight_data: b"", weight_specs: [], }
  files.save(small)
  assert_same(files.load(), small)
}

///|
async test "missing files are errors" {
  let failed = try {
    @io.files("_build/does_not_exist.json").load() |> ignore
    false
  } catch {
    _ => true
  }
  assert_true(failed)
}

///|
/// The parts of the weights are read at the same time, but have to stay in order.
async test "weights in many files" {
  let count = 40
  let specs = Array::makei(count, i => {
    "{\"name\":\"w\{i}\",\"shape\":[1],\"dtype\":\"float32\"}"
  }).join(",")
  let paths = Array::makei(count, i => "\"part\{i}\"").join(",")
  let json = "{\"modelTopology\":{},\"weightsManifest\":[{\"paths\":[\{paths}],\"weights\":[\{specs}]}]}"
  let mut running = 0
  let mut most = 0
  let files = @io.files_with("dir/model.json", read=path => {
    if path == "dir/model.json" {
      return @utf8.encode(json)
    }
    running += 1
    most = Int32::max(most, running)
    let i = @string.parse_int(path["dir/part".length():])
    // Later parts arrive first.
    @async.sleep(count - i)
    running -= 1
    Bytes::from_array([i.to_byte(), 0, 0, 0])
  })
  let artifacts = files.load()
  assert_eq(artifacts.weight_data.length(), 4 * count)
  for i in 0..<count {
    assert_eq(artifacts.weight_data[4 * i], i.to_byte())
  }
  assert_true(most > 1 && most <= 16)
}
