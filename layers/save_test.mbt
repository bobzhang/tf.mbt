///|
/// Compares the configuration of tfjs with the one saved here. tfjs writes some
/// options that have no effect, which the port leaves out.
fn check_config(theirs : Json, ours : Json, path : String) -> Unit raise {
  match (theirs, ours) {
    (Object(a), Object(b)) =>
      for key, value in a {
        match b.get(key) {
          Some(other) => check_config(value, other, "\{path}.\{key}")
          // tfjs repeats the options of the cell of `RNN`.
          None if a.get("cell") is Some({ "config": Object(cell), .. }) &&
            cell.contains(key) => ()
          None => {
            let ignored = [
              "activity_regularizer", "implementation", "keras_version", "backend",
              "data_format", "dtype", "batch_input_shape",
            ].contains(key)
            if !ignored && !(value is Null) {
              fail("\{path}.\{key} is missing")
            }
          }
        }
      }
    (Array(a), Array(b)) => {
      guard a.length() == b.length() else {
        fail("\{path}: \{theirs.stringify()} is not \{ours.stringify()}")
      }
      // The order of layers with the same depth is not relevant.
      if path == ".config.layers" {
        let key = (json : Json) => {
          if json is { "name": String(name), .. } {
            name
          } else {
            ""
          }
        }
        a.sort_by_key(key)
        b.sort_by_key(key)
      }
      for i, value in a {
        check_config(value, b[i], "\{path}[\{i}]")
      }
    }
    // Defaults that are not given explicitly.
    (Null, False | Number(-1, ..)) => ()
    // The names of cells are not used for anything.
    (String(_), String(_)) if path.contains(".cells[") &&
      path.has_suffix("].config.name") => ()
    _ =>
      if theirs != ours && !path.has_suffix("keras_version") {
        fail("\{path}: \{theirs.stringify()} is not \{ours.stringify()}")
      }
  }
}

///|
/// Loads a model saved by tfjs, compares its predictions, and saves it again.
fn check_saved(
  text : String,
  weights : String,
  expected : Array[Expected],
  masked~ : Bool,
  calls~ : Int32,
) -> Unit raise {
  let data = @base64.decode(weights)
  let json = @json.parse(text.replace_all(old="\n", new=""))
  let artifacts = @io.ModelArtifacts::from_model_json(json, data)
  let model = @layers.model_from_artifacts(artifacts)
  let xs = []
  for i, s in model.inputs {
    let x = u([2] + s.shape[1:].to_owned(), i + 1)
    xs.push(
      if masked {
        x.mul(
          @tf.tensor([[1.0, 0, 1, 1, 0], [0, 1, 1, 0, 0]]).expand_dims(axis=-1),
        )
      } else {
        x
      },
    )
  }
  for _ in 1..<calls {
    model.predict_all(xs) |> ignore
  }
  check(model.predict_all(xs), expected)
  model.reset_states()
  let saved = model.to_artifacts()
  check_config(artifacts.topology, saved.topology, "")
  let names = (a : @io.ModelArtifacts) => a.weight_specs.map(s => s.name)
  assert_eq(names(saved), names(artifacts))
  // What was saved here can be loaded, too.
  let copy = @layers.model_from_artifacts(
    @io.ModelArtifacts::from_model_json(
      @json.parse(saved.model_json().stringify()),
      saved.weight_data,
    ),
  )
  for _ in 1..<calls {
    copy.predict_all(xs) |> ignore
  }
  check(copy.predict_all(xs), expected)
}

///|
/// Loads a model that tfjs trained, and continues the training.
fn check_training(
  text : String,
  weights : String,
  expected : Array[Double],
) -> Unit raise {
  let json = @json.parse(text.replace_all(old="\n", new=""))
  let model = @layers.model_from_artifacts(
    @io.ModelArtifacts::from_model_json(json, @base64.decode(weights)),
  )
  let history = model.fit(
    [u([4, 3], 1)],
    [u([4, 2], 2).softmax()],
    epochs=expected.length(),
    shuffle=false,
  )
  for i, loss in history.values["loss"] {
    assert_true((loss - expected[i]).abs() < 1.0e-5)
  }
}
