///|
/// An equation of `einsum_dense`, such as `...ab,bc->...ac`.
priv struct Equation {
  input : Array[Char]
  kernel : Array[Char]
  output : Array[Char]
  /// Where the dimensions that `...` stands for are.
  ellipsis : Ellipsis
}

///|
priv enum Ellipsis {
  Left
  Right
  Nowhere
}

///|
fn Equation::new(equation : String) -> Equation raise @tf.TfError {
  let invalid = @tf.TfError::InvalidArgument(
    "Invalid einsum equation '\{equation}'. Equations must be in the form [X],[Y]->[Z], ...[X],[Y]->...[Z], or [X]...,[Y]->[Z]....",
  )
  let letters = (s : StringView) => {
    let chars = s.to_owned().to_array()
    guard !chars.is_empty() && chars.all(c => c.is_ascii_alphabetic()) else {
      raise invalid
    }
    chars
  }
  guard equation.find("->") is Some(arrow) else { raise invalid }
  let (left, output) = (equation[:arrow], equation[arrow + 2:])
  guard left.find(",") is Some(comma) else { raise invalid }
  let (input, kernel) = (left[:comma], letters(left[comma + 1:]))
  match (input, output) {
    ([.. "...", .. input], [.. "...", .. output]) =>
      {
        input: letters(input),
        kernel,
        output: letters(output),
        ellipsis: Left,
      }
    ([.. input, .. "..."], [.. output, .. "..."]) =>
      {
        input: letters(input),
        kernel,
        output: letters(output),
        ellipsis: Right,
      }
    _ =>
      {
        input: letters(input),
        kernel,
        output: letters(output),
        ellipsis: Nowhere,
      }
  }
}

///|
/// The shapes of the kernel, the bias and the output. `output` is the shape of the output
/// without the batch and the dimensions of the ellipsis.
fn Equation::shapes(
  self : Equation,
  input : Array[Int32],
  output : Array[Int32],
  bias_axes : String?,
) -> (Array[Int32], Array[Int32]?, Array[Int32]) raise @tf.TfError {
  let elided = input.length() - self.input.length()
  guard elided == 0 || (elided > 0 && !(self.ellipsis is Nowhere)) else {
    raise ShapeMismatch(
      "the input \{show_shape(input)} does not fit '\{String::from_array(self.input)}' in the equation",
    )
  }
  let (before, after) = if self.ellipsis is Left {
    (elided, 0)
  } else {
    (0, elided)
  }
  // The first dimension is the batch. It belongs to the ellipsis if that comes first.
  let full = [input[0]]
  if before > 0 {
    full.append(input[1:before])
  }
  full.append(output)
  if after > 0 {
    full.append(input[input.length() - after:])
  }
  guard full.length() == self.output.length() + elided else {
    raise ShapeMismatch(
      "output_shape \{show_shape(output)} does not fit '\{String::from_array(self.output)}' in the equation",
    )
  }
  let sizes : Map[Char, Int32] = Map([])
  for i, c in self.input {
    sizes[c] = input[before + i]
  }
  for i, c in self.output {
    let size = full[before + i]
    guard sizes.contains(c) || self.kernel.contains(c) else {
      raise InvalidArgument(
        "Dimension '\{c}' was specified in the output '\{String::from_array(self.output)}' but has no corresponding dimension in the input spec '\{String::from_array(self.input)}' or weight spec '\{String::from_array(self.kernel)}'",
      )
    }
    match sizes.get(c) {
      Some(known) if size < 0 => full[before + i] = known
      Some(known) if known >= 0 && known != size =>
        raise ShapeMismatch(
          "Input shape and output shape do not match at shared dimension '\{c}'. Input shape is \{known}, and output shape is \{size}.",
        )
      _ => sizes[c] = size
    }
  }
  let kernel = self.kernel.map(c => {
    guard sizes.get(c) is Some(size) else {
      raise @tf.TfError::InvalidArgument(
        "Weight dimension '\{c}' did not have a match in either the input spec '\{String::from_array(self.input)}' or the output spec '\{String::from_array(self.output)}'. For this layer, the weight must be fully specified.",
      )
    }
    size
  })
  let bias = match bias_axes {
    None => None
    Some(axes) => {
      let mut first = self.output.length()
      for c in axes {
        guard self.output.search(c) is Some(i) else {
          raise InvalidArgument(
            "Bias dimension '\{c}' was requested, but is not part of the output spec '\{String::from_array(self.output)}'",
          )
        }
        first = Int32::min(first, i)
      }
      let shape = self.output[first:]
        .to_owned()
        .map(c => if axes.contains_char(c) { sizes[c] } else { 1 })
      Some(shape + Array::make(after, 1))
    }
  }
  (kernel, bias, full)
}

///|
/// The equation for an input of this rank, with letters instead of the ellipsis.
fn Equation::expand(self : Equation, rank : Int32) -> String {
  let used = self.input + self.kernel + self.output
  let free = []
  for i in 0..<26 {
    let c = ('a'.to_int() + i).unsafe_to_char()
    if free.length() < rank - self.input.length() && !used.contains(c) {
      free.push(c)
    }
  }
  let place = (letters : Array[Char]) => {
    String::from_array(
      if self.ellipsis is Left {
        free + letters
      } else {
        letters + free
      },
    )
  }
  "\{place(self.input)},\{String::from_array(self.kernel)}->\{place(self.output)}"
}

///|
/// A dense layer for any product of the input and the kernel that `@tf.einsum` can
/// compute. `...` stands for any number of dimensions before or after the others.
///
/// `output_shape` leaves out the batch and the dimensions of `...`; dimensions that are
/// not fixed are -1. The bias has the dimensions of the output in `bias_axes`; there is
/// none without them.
pub fn einsum_dense(
  equation : String,
  output_shape : Array[Int32],
  activation~ : Activation = Linear,
  bias_axes? : String,
  kernel_initializer~ : Initializer = glorot_uniform(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  Layer::new(
    "einsum_dense",
    (layer, shapes) => {
      let (kernel, bias, output) = Equation::new(equation).shapes(
        one_shape(layer, shapes),
        output_shape,
        bias_axes,
      )
      layer.add_weight(
        "kernel",
        kernel,
        kernel_initializer,
        regularizer?=kernel_regularizer,
        constraint?=kernel_constraint,
      )
      if bias is Some(shape) {
        layer.add_weight(
          "bias",
          shape,
          bias_initializer,
          regularizer?=bias_regularizer,
          constraint?=bias_constraint,
        )
      }
      output
    },
    (layer, xs, _) => {
      let x = xs[0]
      let equation = Equation::new(equation).expand(x.rank())
      let y = @tf.einsum(equation, [x, layer.weight("kernel")])
      let y = if bias_axes is Some(_) { y.add(layer.weight("bias")) } else { y }
      activation.apply(y)
    },
  ).saved_as("EinsumDense", () => {
    "equation": equation,
    "output_shape": shape_json(output_shape),
    "activation": activation.json(),
    "bias_axes": optional(bias_axes, s => Json::string(s)),
    "kernel_initializer": kernel_initializer.json(),
    "bias_initializer": bias_initializer.json(),
    "kernel_regularizer": optional(kernel_regularizer, r => r.json()),
    "bias_regularizer": optional(bias_regularizer, r => r.json()),
    "kernel_constraint": optional(kernel_constraint, c => c.json()),
    "bias_constraint": optional(bias_constraint, c => c.json()),
  })
}
