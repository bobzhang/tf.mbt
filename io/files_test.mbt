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
