// Compares gradients with finite differences, mainly where tfjs has no gradient or a
// wrong one, so that the golden tests can not cover it.

///|
fn check_numerically(
  name : String,
  f : (@tf.Tensor) -> @tf.Tensor raise,
  x : @tf.Tensor,
) -> Unit raise {
  // A random weighting of the outputs, so that they can not cancel out.
  let loss = (x : @tf.Tensor) => {
    let y = f(x)
    y.mul(u(y.shape, 99)).sum()
  }
  let actual = @tf.grad(loss)(x).data()
  let data = x.data()
  let h = 0.01
  for k in 0..<data.length() {
    let at = (delta : Double) => {
      let moved = data.copy()
      moved[k] += delta
      loss(@tf.tensor(moved, shape=x.shape)).item()
    }
    let expected = (at(h) - at(-h)) / (2.0 * h)
    if (actual[k] - expected).abs() > 0.02 * Double::max(1, expected.abs()) {
      fail(
        "\{name}: derivative \{k} is \{actual[k]}, but numerically \{expected}",
      )
    }
  }
}

///|
test "gradients of reductions" {
  let x = p([2, 3, 2], 1)
  check_numerically("prod all", x => x.prod(), x)
  check_numerically("prod axis", x => x.prod(axis=[1]), x)
  check_numerically("prod axes", x => x.prod(axis=[0, 2], keep_dims=true), x)
  let with_zero = t([1, 0, 2, 0, 0, 3]).reshape([2, 3])
  check_numerically("prod zeros", x => x.prod(axis=[1]), with_zero)
  check_numerically("norm", x => x.norm(axis=[0, 1]), x)
  check_numerically("moments", x => x.moments(axis=[0]).1, x)
}

///|
test "gradients of array operations" {
  let x = u([3, 4], 1)
  check_numerically("reflect", x => x.mirror_pad([(1, 2), (3, 0)]), x)
  check_numerically(
    "symmetric",
    x => x.mirror_pad([(2, 1), (0, 4)], symmetric=true),
    x,
  )
  check_numerically(
    "strided_slice",
    x => x.strided_slice([2, 0], [0, 4], strides=[-1, 2]),
    x,
  )
  check_numerically(
    "gather_nd",
    x => x.gather_nd(@tf.tensor([[1, 2], [1, 2]])),
    x,
  )
  check_numerically("band_part", x => x.band_part(1, 0), x)
  let y = u([1, 4, 2, 2], 1)
  check_numerically(
    "space_to_batch",
    x => x.space_to_batch_nd([2, 2], [(0, 0), (1, 1)]),
    y,
  )
  check_numerically(
    "depth_to_space",
    x => x.depth_to_space(2),
    u([1, 2, 1, 4], 1),
  )
  check_numerically(
    "gather batch",
    x => x.gather(@tf.tensor([[2, 0], [1, 1]]), axis=1, batch_dims=1),
    u([2, 3, 2], 1),
  )
}

///|
test "gradients of linear algebra" {
  let x = u([2, 1, 2, 3], 1)
  let y = u([1, 3, 3, 2], 2)
  check_numerically("mat_mul left", x => x.mat_mul(y), x)
  check_numerically("mat_mul right", y => x.mat_mul(y), y)
  check_numerically(
    "einsum",
    x => @tf.einsum("abcd,cde->abe", [x, u([2, 3, 2], 3)]),
    x,
  )
  check_numerically("dot", x => x.dot(u([3, 2], 2)), u([3], 1))
}

///|
test "gradients of convolutions" {
  let x = u([2, 5, 5, 2], 1)
  let w = u([2, 2, 2, 2], 2)
  check_numerically("dilated", x => x.conv2d(w, pad=Same, dilations=[2]), x)
  check_numerically("dilated filter", w => x.conv2d(w, dilations=[2]), w)
  check_numerically(
    "channels first",
    w => x.conv2d(w, pad=Same, strides=[2, 1]),
    w,
  )
  check_numerically(
    "depthwise dilated",
    x => x.depthwise_conv2d(w, dilations=[2, 1]),
    x,
  )
  // tfjs divides by the full window size at the borders.
  check_numerically(
    "avg_pool same",
    x => x.avg_pool([3], strides=[2], pad=Same),
    x,
  )
  let y = u([1, 3, 3, 3, 1], 1)
  check_numerically(
    "max_pool3d",
    x => x.max_pool3d([2], strides=[1], pad=Same),
    y,
  )
  check_numerically(
    "avg_pool3d",
    x => x.avg_pool3d([2], strides=[1], pad=Same),
    y,
  )
  check_numerically(
    "conv3d_transpose",
    x => x.conv3d_transpose(u([2, 2, 2, 1, 1], 2), [1, 6, 6, 6, 1], strides=[2]),
    y,
  )
}

///|
test "gradients of images" {
  // tfjs mixes up the images of a batch in this gradient.
  let x = u([2, 3, 3, 2], 1)
  check_numerically("nearest", x => x.resize_nearest_neighbor((5, 4)), x)
  check_numerically(
    "nearest smaller",
    x => x.resize_nearest_neighbor((2, 2)),
    x,
  )
  check_numerically(
    "bilinear half pixel",
    x => x.resize_bilinear((5, 4), half_pixel_centers=true),
    x,
  )
  check_numerically("flip", x => x.flip_left_right(), x)
}

///|
test "gradients of functions with several branches" {
  let x = u([2, 3], 1)
  let y = u([3], 2)
  check_numerically("maximum", y => x.maximum(y), y)
  check_numerically("minimum", y => x.minimum(y), y)
  check_numerically("squared_difference", y => x.squared_difference(y), y)
  check_numerically("where", x => x.greater(0.0).where_(x.square(), x), x)
  check_numerically("div_no_nan", y => p([2, 3], 1).div_no_nan(y.square()), y)
}

///|
test "higher order gradients" {
  let d2 = @tf.grad(x => @tf.grad(x => x.pow(3.0))(x).sum())
  check_close(d2(t([1, 2, 3])), [6, 12, 18])
  // tfjs can not differentiate the gradients of functions like exp.
  let d2 = @tf.grad(x => @tf.grad(x => x.exp())(x))
  check_close(d2(t([0, 1])), [1, @math.exp(1)])
  let d2 = @tf.grad(x => @tf.grad(x => x.sigmoid())(x))
  check_close(d2(t([0])), [0])
  let d3 = @tf.grad(x => @tf.grad(x => @tf.grad(x => x.sin())(x))(x))
  check_close(d3(t([0])), [-1])
  let mixed = @tf.grad(x => {
    @tf.grad(y => x.mat_mul(y).square().sum())(@tf.ones([2, 1])).sum()
  })
  check_close(mixed(@tf.ones([1, 2])), [8, 8])
}

///|
test "grad functions" {
  let f = fn(xs : Array[@tf.Tensor]) raise { xs[0].mul(xs[1]) }
  let (y, g) = @tf.value_and_grads(f, [t([2]), t([5])])
  check_close(y, [10])
  check_close(g[0], [5])
  check_close(g[1], [2])
  let (y, g) = @tf.value_and_grad(x => x.square())(t([3]))
  check_close(y, [9])
  check_close(g, [6])
  // The gradient of the identity is a tensor of its own.
  let x = t([1])
  let g = @tf.grad(x => x)(x)
  g.dispose()
  assert_false(x.is_disposed())
  let r = Ok(@tf.grad(_ => t([1]))(x)) catch { e => Err(e) }
  assert_true(r is Err(@tf.TfError::InvalidArgument(_)))
}

///|
test "custom gradients" {
  let clipped = (x : @tf.Tensor) => {
    @tf.custom_grad(
      (xs, _) => (xs[0].square(), dy => [dy.clip_by_value(-1, 1)]),
      [x],
    )
  }
  check_close(clipped(t([3])), [9])
  check_close(@tf.grad(x => clipped(x).mul(5.0))(t([3])), [1])
  let saving = (x : @tf.Tensor) => {
    @tf.custom_grad(
      (xs, save) => {
        let y = save(xs[0].exp())
        (y, dy => [dy.mul(y).mul(2.0)])
      },
      [x],
    )
  }
  check_close(@tf.grad(saving)(t([0])), [2])
}

///|
test "variable_grads" {
  let a = @tf.variable(t([2]))
  let b = @tf.variable(t([3]))
  let c = @tf.variable(t([4]), trainable=false)
  let f = fn() raise { a.value().mul(b.value()).mul(c.value()).sum() }
  let (y, grads) = @tf.variable_grads(f, variables=[a, b, c])
  check_close(y, [24])
  assert_eq(grads.length(), 2)
  check_close(grads[0].1, [12])
  check_close(grads[1].1, [8])
  a.dispose()
  b.dispose()
  c.dispose()
}
