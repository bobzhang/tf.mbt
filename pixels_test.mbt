///|
test "pixels" {
  let rgba = b"\x01\x02\x03\x04\xff\x80\x00\x7f"
  let x = @tf.from_pixel_data(rgba, width=2, height=1)
  assert_eq(x.shape, [1, 2, 3])
  assert_eq(x.dtype, I32)
  assert_eq(x.data(), [1, 2, 3, 255, 128, 0])
  let x = @tf.from_pixel_data(rgba, width=1, height=2, channels=4)
  assert_eq(x.to_pixel_data(), rgba)
  // Without a channel for it, pictures are opaque.
  let gray = @tf.tensor([0.0, 0.5, 1], shape=[1, 3])
  assert_eq(
    gray.to_pixel_data(),
    b"\x00\x00\x00\xff\x80\x80\x80\xff\xff\xff\xff\xff",
  )
  assert_eq(gray.to_pixel_data(alpha=0.5)[3], b'\x80')
  expect_error(
    () => @tf.tensor([1.5], shape=[1, 1]).to_pixel_data() |> ignore,
    "must be in the range [0 - 1] but encountered 1.5",
  )
  expect_error(() => @tf.ones([2, 2, 2]).to_pixel_data() |> ignore, "got 2")
}
