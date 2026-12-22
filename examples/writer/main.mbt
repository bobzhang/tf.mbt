// The page of the small GPT, which is in the package `model`.

///|
/// Prints what training and writing cost.
async fn measure(gpu : @webgpu.WebGpuBackend, writer : @model.Writer) -> Unit {
  @ui.measure(gpu, "training step", 10, () => writer.learn(read=true))
  let written = [0]
  @ui.measure(gpu, "one letter", 20, () => writer.write(written, 1) |> ignore)
  println("loss \{writer.losses[writer.losses.length() - 1]}")
  println("Finished")
}

///|
async fn main {
  let gpu = @webgpu.WebGpuBackend::create()
  // The page says so itself, see webgpu.js.
  guard gpu is Some(gpu) else { return }
  @tf.register_backend("webgpu", gpu, priority=3)
  let files = @async.all(
    @model.sources.map(name => {
      () => @data.url("../../" + name).lines().to_array()
    }),
  )
  let writer = @model.Writer::new(files.flatten().join("\n"))
  if @ui.query("measure") != "" {
    measure(gpu, writer)
    return
  }
  let count = writer.model
    .trainable_weights()
    .fold(init=0, (sum, w) => sum + w.variable.value().size())
  @ui.show("size", "\{count} numbers, \{writer.letters.length()} letters")
  let mut text = "///|\n"
  let mut written = text.iter().map(c => writer.codes[c]).collect()
  let speed = @ui.Rate::new()
  while true {
    if @ui.checked("train") {
      writer.learn(read=true)
      let n = writer.losses.length()
      if speed.tick() {
        @ui.show(
          "rate",
          "\{(speed.per_second * 10).round() / 10} steps per second",
        )
        @ui.show("steps", "\{n}")
        @ui.show("loss", "\{(writer.losses[n - 1] * 1000).round() / 1000}")
        @ui.show("tensors", "\{@tf.memory().num_tensors}")
        @ui.plot("losses", writer.losses)
      }
    }
    if @ui.checked("write") {
      for _ in 0..<(if @ui.checked("train") { 2 } else { 6 }) {
        text += writer.write(written, @ui.number("temperature")).to_string()
      }
      if @ui.clicked("clear") || text.length() > 3000 {
        text = "///|\n"
        written = text.iter().map(c => writer.codes[c]).collect()
      }
      @ui.show("text", text)
    }
    @browser.next_frame()
  }
}
