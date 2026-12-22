///|
/// Without walls, the fluid got faster and faster at the border.
test "the fluid stays slow enough" {
  let fluid = Fluid::new(32)
  for i in 0..<250 {
    fluid.step(wanderers(1 + i.to_double() / 60), 0.6, 10)
  }
  let fastest = @tf.tidy(() => fluid.velocity.abs().max().item())
  // Also fails if it is not a number
  assert_true(fastest < 10)
  fluid.dispose()
}
