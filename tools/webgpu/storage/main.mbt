// Saves and loads models with the storage of the browser. tools/webgpu/storage.html
// shows the result; tools/oracle/check_storage.cjs checks localStorage against tfjs.

///|
extern "js" fn report(line : String) -> Unit =
  #|(line) => { (globalThis.tfStorageReport ?? console.log)(line); }

///|
extern "js" fn has_indexed_db() -> Bool =
  #|() => globalThis.indexedDB !== undefined

///|
fn example() -> @layers.Model raise {
  let model = @layers.sequential(
    [@layers.dense(4, activation=Tanh), @layers.dense(2)],
    input_shape=[3],
    name="stored",
  )
  model.set_metadata(Some({ "note": "grüße" }))
  model
}

///|
async fn check(name : String, handler : &@io.IoHandler) -> Unit {
  let x = @tf.random_uniform([5, 3], seed=1)
  let model = example()
  model.save(handler)
  // Saving again replaces the first one.
  let model = example()
  model.save(handler)
  let copy = @layers.load_model(handler)
  let same = model.predict(x).data() == copy.predict(x).data()
  report("\{name}: \{if same { "ok" } else { "FAILED" }}")
}

///|
async fn main {
  check("localStorage", @io.local_storage("port-model"))
  report("localStorage has \{@io.LocalStorage::list().contains("port-model")}")
  @io.local_storage("removed").save(example().to_artifacts())
  @io.local_storage("removed").remove()
  report("removed: \{!@io.LocalStorage::list().contains("removed")}")
  if has_indexed_db() {
    check("IndexedDB", @io.indexed_db("port-model"))
    report("IndexedDB has \{@io.IndexedDb::list().contains("port-model")}")
    @io.indexed_db("removed").save(example().to_artifacts())
    @io.indexed_db("removed").remove()
    report("removed: \{!@io.IndexedDb::list().contains("removed")}")
    let missing = try {
      @io.indexed_db("missing").load() |> ignore
      false
    } catch {
      _ => true
    }
    report("missing: \{missing}")
  }
  report("done")
}
