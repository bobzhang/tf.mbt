// Checks what only works in a browser. tools/webgpu/devices.html provides the elements,
// and replaces the camera and microphone with generated pictures and sound.

///|
extern "js" fn report(line : String) -> Unit =
  #|(line) => { tfReport(line); }

///|
extern "js" fn on_gpu() -> Bool =
  #|() => new URLSearchParams(location.search).has('gpu')

///|
extern "js" fn start_requested() -> Bool =
  #|() => globalThis.tfStarted === true

///|
async fn check(name : String, f : async () -> Unit) -> Unit {
  try f() catch {
    e => report("\{name}: FAILED \{e}")
  } noraise {
    _ => report("\{name}: ok")
  }
}

///|
/// A picture with a different value in every place.
fn example(height : Int32, width : Int32, channels : Int32) -> @tf.Tensor raise {
  let n = height * width * channels
  @tf.tensor(Array::makei(n, i => i * 7 % 256), shape=[height, width, channels])
}

///|
/// The colors of the generated video: red, green, blue and white quarters.
fn check_quarters(x : @tf.Tensor) -> Unit raise {
  let (h, w) = (x.shape[0], x.shape[1])
  let data = x.data()
  let expected = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]
  for q, color in expected {
    let (row, column) = (h / 4 + q / 2 * (h / 2), w / 4 + q % 2 * (w / 2))
    for c in 0..<3 {
      let actual = data[(row * w + column) * 3 + c]
      // Videos are compressed or converted.
      if (actual - color[c].to_double()).abs() > 40 {
        fail("quarter \{q}, channel \{c} is \{actual}")
      }
    }
  }
}

///|
/// Draws the tensor, and compares every pixel with what it should be.
async fn check_drawing(
  x : @tf.Tensor,
  canvas : @browser.Canvas,
  alpha~ : Double = 1,
) -> Unit {
  @browser.draw(x, canvas, alpha~)
  let y = @browser.from_pixels(canvas.pixels(), channels=4)
  assert_eq(y.shape, [x.shape[0], x.shape[1], 4])
  let actual = y.read_data()
  let expected = x.to_pixel_data_async(alpha~)
  for i, v in actual {
    let e = expected[i].to_int()
    let opacity = expected[i / 4 * 4 + 3].to_int()
    // Canvases keep fewer digits of transparent colors.
    let tolerance = if i % 4 == 3 || opacity == 255 {
      0
    } else if opacity == 0 {
      255
    } else {
      255 / opacity + 1
    }
    if (v.to_int() - e).abs() > tolerance {
      fail("value \{i} is \{v} instead of \{e}")
    }
  }
}

///|
async fn main {
  let mut gpu = None
  if on_gpu() && @webgpu.WebGpuBackend::create() is Some(backend) {
    @tf.register_backend("webgpu", backend, priority=3)
    gpu = Some(backend)
  }
  report("backend: \{@tf.get_backend()}")
  check("draw and read", () => {
    let canvas = @browser.Canvas::by_id("canvas")
    let x = example(5, 7, 3)
    @browser.draw(x, canvas)
    let y = @browser.from_pixels(canvas.pixels())
    assert_eq(y.shape, [5, 7, 3])
    assert_eq(y.read_data(), x.read_data())
    // Floats, gray, on a canvas that is not in the page
    let canvas = @browser.Canvas::new(1, 1)
    @browser.draw(@tf.tensor([0.0, 0.2, 0.6, 1], shape=[2, 2]), canvas)
    let y = @browser.from_pixels(canvas.pixels(), channels=1)
    assert_eq(y.read_data(), [0, 51, 153, 255])
    @browser.draw(@tf.ones([2, 2]), canvas, alpha=0.4)
    let y = @browser.from_pixels(canvas.pixels(), channels=4)
    assert_eq(y.read_data()[3], 102)
  })
  check("draw all kinds of pictures", () => {
    let canvas = @browser.Canvas::by_id("canvas")
    for size in [(1, 1), (3, 64), (50, 65), (130, 200)] {
      for channels in [1, 3, 4] {
        let x = example(size.0, size.1, channels)
        check_drawing(x, canvas)
        check_drawing(x, canvas, alpha=0.5)
        // Computed while drawing
        let y = x.cast(F32).div(510).add(0.25).reverse(axis=[1])
        check_drawing(y, canvas)
      }
    }
    check_drawing(@tf.zeros([20, 30]), canvas, alpha=0)
  })
  if gpu is Some(backend) {
    check("draw without reading", () => {
      let canvas = @browser.Canvas::new(1, 1)
      let before = backend.counters().reads
      for i in 0..<20 {
        let x = @tf.random_uniform([100, 100, 3]).mul(i.to_double() / 20)
        @browser.draw(x, canvas)
        x.dispose()
        @browser.next_frame()
      }
      assert_eq(backend.counters().reads, before)
      // Out of range
      @browser.draw(@tf.fill([20, 20], 7), canvas)
      let y = @browser.from_pixels(canvas.pixels())
      assert_true(y.read_data().iter().all(v => v == 255))
      assert_true(backend.errors().is_empty())
    })
  }
  if gpu is Some(backend) {
    check("large tensors from single numbers", () => {
      // The GPU computes them on the way, instead of the CPU making and uploading them.
      let before = backend.counters().peak_bytes
      let one = @tf.scalar(1)
      let y = @tf.tidy(() => one.broadcast_to([4000, 4000]).sum())
      assert_eq(y.read_data()[0], 1.6e7)
      assert_true(backend.counters().peak_bytes - before < 1.0e7)
    })
    check("memory for tensors of many sizes", () => {
      // 1.6 GB in total. Of what is free again, 512 MB are kept.
      for i in 1..<=20 {
        let x = @tf.random_uniform([1, 1000, 1000 * i, 1])
        let y = @tf.tidy(() => x.max_pool([1000, 1]).min())
        assert_true(y.read_data()[0] > 0.9)
        @tf.dispose([x, y])
      }
      assert_true(backend.counters().bytes < 6.0e8)
      assert_true(backend.errors().is_empty())
    })
  }
  check("images", () => {
    let y = @browser.from_pixels(@browser.Pixels::by_id("image"))
    assert_eq(y.shape, [40, 60, 3])
    check_quarters(y)
  })
  check("wrong ids", () => {
    let text = try @browser.Canvas::by_id("image") |> ignore catch {
      e => "\{e}"
    } noraise {
      _ => ""
    }
    assert_true(text.contains("there is a <img>"))
  })
  check("chosen files", () => {
    let files = @browser.chosen_files("files")
    let rows = @data.csv(files[0].source()).rows().to_array()
    assert_eq(files[0].name(), "table.csv")
    assert_eq(rows.length(), 200000)
    assert_eq(rows[199999].xs().read_data(), [199999, 1])
  })
  check("download and choose a model", () => {
    let model = @layers.sequential(
      [@layers.dense(4, activation=Tanh), @layers.dense(2)],
      input_shape=[3],
    )
    model.save(@io.downloads(name="mine"))
    while @browser.chosen_files("downloads").length() < 2 {
      @async.sleep(20)
    }
    let files = @browser.chosen_files("downloads")
    let copy = @layers.load_model(@browser.model_files(files))
    let x = @tf.ones([2, 3])
    assert_eq(copy.predict(x).read_data(), model.predict(x).read_data())
  })
  check("webcam", () => {
    let camera = @browser.webcam(size=(40, 60))
    let picture = camera.capture()
    assert_eq(picture.shape, [40, 60, 3])
    check_quarters(picture)
    let few = camera.frames().take(3).to_array()
    assert_eq(few.length(), 3)
    camera.stop()
    assert_eq(camera.frames().to_array().length(), 0)
    // Shown in the page with 120x80 pixels, and resized
    let camera = @browser.webcam(video_id="video", size=(20, 30))
    let picture = camera.capture()
    assert_eq(picture.shape, [20, 30, 3])
    check_quarters(picture)
    camera.stop()
    let camera = @browser.webcam(
      video_id="video",
      size=(20, 30),
      center_crop=true,
    )
    check_quarters(camera.capture())
    camera.stop()
  })
  report("click to start the sound")
  while !start_requested() {
    @async.sleep(50)
  }
  check("microphone", () => {
    let microphone = @browser.microphone(frames=5, columns=200, waveform=true)
    // The generated sound needs a moment.
    @async.sleep(300)
    let sound = microphone.capture()
    guard sound is { spectrogram: Some(s), waveform: Some(w), } else {
      fail("no sound")
    }
    assert_eq(s.shape, [5, 200, 1])
    assert_eq(w.shape, [5 * 1024, 1])
    // The loudest frequency is that of the tone with 1000 Hz.
    let width = microphone.sample_rate / 2048
    let peak = s
      .slice([4, 0, 0], [1, 200, 1])
      .reshape([200])
      .arg_max(axis=0)
      .read_data()[0]
    if (peak * width - 1000).abs() > width {
      fail("the loudest frequency is \{peak * width}")
    }
    let loudest = w.abs().max().read_data()[0]
    if loudest < 0.2 || loudest > 1 {
      fail("the loudest sample is \{loudest}")
    }
    microphone.stop()
  })
  report("Done")
}
