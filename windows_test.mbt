// Shaders for poolings and depthwise convolutions only visit the parts of windows that lie
// inside of the image. These tests compare many kinds of windows with the CPU.
//
// Under `moon test`, both sides are the CPU; tools/webgpu runs them on the GPU.

///|
/// Small integers, so that there are equal elements as well.
fn integers(shape : Array[Int32], seed : String) -> @tf.Tensor raise {
  let random = @kernel.Alea::new(seed)
  let size = shape.fold(init=1, (a, n) => a * n)
  let values = Array::makei(size, _ => (random.next() * 19).floor() - 9)
  @tf.tensor(values, shape~)
}

///|
/// The result of `f`, and its gradients with a different weight for every output.
fn with_gradients(
  f : (Array[@tf.Tensor]) -> @tf.Tensor raise,
  xs : Array[@tf.Tensor],
) -> Array[Array[Double]] raise {
  let y = f(xs)
  let weights = integers(y.shape, "weights")
  let (_, grads) = @tf.value_and_grads(xs => f(xs).mul(weights).sum(), xs)
  [y.data(), ..grads.map(g => g.data())]
}

///|
fn check_windows(
  name : String,
  f : (Array[@tf.Tensor]) -> @tf.Tensor raise,
  shapes : Array[Array[Int32]],
) -> Unit raise {
  let compute = () => {
    let xs = shapes.mapi((i, shape) => integers(shape, "input \{i}"))
    with_gradients(f, xs)
  }
  let actual = compute()
  let backend = @tf.get_backend()
  @tf.set_backend("cpu")
  let expected = {
    defer (@tf.set_backend(backend) catch { _ => () })
    compute()
  }
  for i, values in actual {
    assert_eq(values.length(), expected[i].length())
    for j, v in values {
      let e = expected[i][j]
      guard (v - e).abs() <= 1.0e-4 * Double::max(1, e.abs()) else {
        fail("\{name}: element \{j} of result \{i} is \{v}, not \{e}")
      }
    }
  }
}

///|
/// Calls `f` with windows, strides, dilations and paddings, and a name for them.
fn each_window(
  f : (Array[Int32], Array[Int32], Array[Int32], @tf.Pad, String) -> Unit raise,
) -> Unit raise {
  for window in [[1, 1], [2, 2], [3, 2], [1, 4]] {
    for strides in [[1, 1], [2, 2], [3, 1]] {
      for dilations in [[1, 1], [2, 2], [1, 3]] {
        for pad in [@tf.Pad::Valid, Same, Explicit([(1, 0), (0, 2)])] {
          // Windows have to fit into the image of 6x7.
          guard (window[0] - 1) * dilations[0] < 6 &&
            (window[1] - 1) * dilations[1] < 7 else {
            continue
          }
          let name = "window \{Repr(window)}, strides \{Repr(strides)}, dilations \{Repr(dilations)}, \{Repr(pad)}"
          @tf.tidy(() => f(window, strides, dilations, pad, name))
        }
      }
    }
  }
}

///|
test "max pooling with all kinds of windows" {
  each_window((window, strides, dilations, pad, name) => {
    check_windows(
      name,
      xs => xs[0].max_pool(window, strides~, dilations~, pad~),
      [[2, 6, 7, 3]],
    )
  })
}

///|
test "average pooling with all kinds of windows" {
  each_window((window, strides, dilations, pad, name) => {
    check_windows(
      name,
      xs => xs[0].avg_pool(window, strides~, dilations~, pad~),
      [[2, 6, 7, 3]],
    )
  })
}

///|
test "depthwise convolutions with all kinds of windows" {
  each_window((window, strides, dilations, pad, name) => {
    check_windows(
      name,
      xs => xs[0].depthwise_conv2d(xs[1], strides~, dilations~, pad~),
      [[2, 6, 7, 3], [window[0], window[1], 3, 2]],
    )
    // Four channels at once
    check_windows(
      name,
      xs => xs[0].depthwise_conv2d(xs[1], strides~, dilations~, pad~),
      [[2, 6, 7, 8], [window[0], window[1], 8, 1]],
    )
  })
}

///|
test "dilation with all kinds of windows" {
  each_window((window, strides, dilations, pad, name) => {
    // There is no explicit padding here.
    guard !(pad is Explicit(_)) else { return }
    check_windows(
      name,
      xs => xs[0].dilation2d(xs[1], strides~, dilations~, pad~),
      [[2, 6, 7, 3], [window[0], window[1], 3]],
    )
  })
}

///|
test "pooling in other layouts" {
  for pad in [@tf.Pad::Valid, Same] {
    @tf.tidy(() => {
      check_windows(
        "channels first",
        xs => {
          let y = xs[0].max_pool(
            [3, 2],
            strides=[2, 1],
            pad~,
            format=ChannelsFirst,
          )
          y.add(
            xs[0].avg_pool([3, 2], strides=[2, 1], pad~, format=ChannelsFirst),
          )
        },
        [[2, 3, 6, 7]],
      )
      check_windows(
        "three dimensions",
        xs => {
          let y = xs[0].max_pool3d([2, 3, 2], strides=[1, 2, 3], pad~)
          y.add(xs[0].avg_pool3d([2, 3, 2], strides=[1, 2, 3], pad~))
        },
        [[2, 4, 5, 6, 2]],
      )
    })
  }
}

///|
/// Padding alone can give an image without pixels some outputs.
test "gradients for images without pixels" {
  let pad = @tf.Pad::Explicit([(2, 2), (0, 0)])
  let image = [1, 0, 2, 1]
  check_windows("average", xs => xs[0].avg_pool([2], strides=[1], pad~), [image])
  check_windows("maximum", xs => xs[0].max_pool([2], strides=[1], pad~), [image])
  check_windows("depthwise", xs => xs[0].depthwise_conv2d(xs[1], pad~), [
    image,
    [2, 2, 1, 1],
  ])
  check_windows("convolution", xs => xs[0].conv2d(xs[1], pad~), [
    image,
    [2, 2, 1, 1],
  ])
}
