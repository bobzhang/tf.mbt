///|
/// The options of an attention layer.
priv struct Attention {
  num_heads : Int32
  key_dim : Int32
  value_dim : Int32
  dropout : Double
  use_bias : Bool
  /// Dimensions of the output, instead of the last one of the query.
  output_shape : Array[Int32]?
  /// The dimensions over which attention is applied, besides batch and features.
  axes : Array[Int32]?
  kernel_initializer : Initializer
  bias_initializer : Initializer
  kernel_regularizer : Regularizer?
  bias_regularizer : Regularizer?
  kernel_constraint : Constraint?
  bias_constraint : Constraint?
}

///|
fn letters(from : Int32, n : Int32) -> String {
  String::from_array(
    Array::makei(n, i => ('a'.to_int() + from + i).unsafe_to_char()),
  )
}

///|
/// A projection from the last `bound` dimensions to `output`.
fn Attention::projection(
  self : Attention,
  name : String,
  free : Int32,
  bound : Int32,
  output : Array[Int32],
) -> Layer {
  let kept = letters(0, free)
  let summed = letters(free, bound)
  let made = letters(free + bound, output.length())
  einsum_dense(
    "\{kept}\{summed},\{summed}\{made}->\{kept}\{made}",
    Array::make(free - 1, -1) + output,
    bias_axes?=if self.use_bias { Some(made) } else { None },
    kernel_initializer=self.kernel_initializer,
    bias_initializer=self.bias_initializer,
    kernel_regularizer?=self.kernel_regularizer,
    bias_regularizer?=self.bias_regularizer,
    kernel_constraint?=self.kernel_constraint,
    bias_constraint?=self.bias_constraint,
  ).named(name)
}

///|
/// For the query, the key, the value and the output.
fn projections(layer : Layer) -> (Layer, Layer, Layer, Layer) {
  let parts = layer.children
  (parts[0], parts[1], parts[2], parts[3])
}

///|
/// Creates the weights and returns the shape of the output. The layers it consists of
/// are the children of `layer`.
fn Attention::infer(
  self : Attention,
  layer : Layer,
  query : Array[Int32],
  value : Array[Int32],
  key : Array[Int32],
) -> Array[Int32] raise @tf.TfError {
  let (q, v) = (query.length(), value.length())
  guard q >= 3 && v == q && key.length() == v else {
    raise ShapeMismatch(
      "Layer \{layer.name}: query, value and key must have the same rank, which is at least 3. Got \{show_shape(query)}, \{show_shape(value)} and \{show_shape(key)}",
    )
  }
  guard value[1:v - 1] == key[1:v - 1] else {
    raise ShapeMismatch(
      "All dimensions of 'value' and 'key', except the last one, must be equal. Received \{show_shape(value)} and \{show_shape(key)}",
    )
  }
  let output = self.output_shape.unwrap_or([query[q - 1]])
  if layer.children.is_empty() {
    layer.children.append([
      self.projection("query", q - 1, 1, [self.num_heads, self.key_dim]),
      self.projection("key", v - 1, 1, [self.num_heads, self.key_dim]),
      self.projection("value", v - 1, 1, [self.num_heads, self.value_dim]),
      self.projection("attention_output", q - 1, 2, output),
    ])
  }
  let (to_query, to_key, to_value, to_output) = projections(layer)
  (to_query.infer)(to_query, [query]) |> ignore
  (to_key.infer)(to_key, [key]) |> ignore
  (to_value.infer)(to_value, [value]) |> ignore
  let attended = query[:q - 1].to_owned() + [self.num_heads, self.value_dim]
  (to_output.infer)(to_output, [attended])[0]
}

///|
/// The attended axes and the equations for the scores and for the output.
fn Attention::equations(
  self : Attention,
  rank : Int32,
) -> (Array[Int32], String, String) raise @tf.TfError {
  // The projected tensors end with the heads and the features of each of them.
  let rank = rank + 1
  let axes = self.axes.unwrap_or(Array::makei(rank - 3, i => i + 1))
  guard axes.all(a => a > 0 && a < rank - 2) else {
    raise InvalidArgument(
      "attention_axes must be between the batch and the last dimension",
    )
  }
  let target = letters(0, rank).to_array()
  let source = target.copy()
  for i, a in axes {
    source[a] = letters(rank + i, 1).to_array()[0]
  }
  let product = []
  for i in 0..<(rank - 1) {
    if !axes.contains(i) {
      product.push(target[i])
    }
  }
  product.append(axes.map(a => target[a]))
  product.append(axes.map(a => source[a]))
  let (t, s, p) = (
    String::from_array(target),
    String::from_array(source),
    String::from_array(product),
  )
  (axes, "\{s},\{t}->\{p}", "\{p},\{s}->\{t}")
}

///|
/// Attends with projected tensors. Returns the output before its projection, and how
/// much each position attends to the others.
fn Attention::attend(
  self : Attention,
  query : @tf.Tensor,
  key : @tf.Tensor,
  value : @tf.Tensor,
  mask : @tf.Tensor?,
  training : Bool,
) -> (@tf.Tensor, @tf.Tensor) raise @tf.TfError {
  let (axes, dot_product, combine) = self.equations(query.rank() - 1)
  let query = query.mul(1.0 / self.key_dim.to_double().sqrt())
  let mut scores = @tf.einsum(dot_product, [key, query])
  if mask is Some(mask) {
    // The scores have dimensions for the heads and so on in front of the attended ones.
    let mut mask = mask.cast(scores.dtype)
    let extra = scores.rank() - mask.rank()
    guard extra >= 0 else {
      raise ShapeMismatch(
        "the attention mask \{show_shape(mask.shape)} has too many dimensions",
      )
    }
    let at = mask.rank() - 2 * axes.length()
    guard at >= 0 else {
      raise ShapeMismatch(
        "the attention mask \{show_shape(mask.shape)} has too few dimensions",
      )
    }
    mask = mask.reshape(
      mask.shape[:at].to_owned() +
      Array::make(extra, 1) +
      mask.shape[at:].to_owned(),
    )
    scores = scores.add(@tf.scalar(1).sub(mask).mul(-1.0e9))
  }
  let n = scores.rank()
  scores = if axes.length() == 1 {
    scores.softmax()
  } else {
    let last = Array::makei(axes.length(), i => n - axes.length() + i)
    scores.sub(scores.log_sum_exp(axis=last, keep_dims=true)).exp()
  }
  let kept = if training && self.dropout > 0 {
    scores.dropout(self.dropout)
  } else {
    scores
  }
  (@tf.einsum(combine, [kept, value]), scores)
}

///|
/// 1 where an output may look at an input, 0 where that is in the future: a tensor of
/// shape `[1, outputs, inputs]`. The first output is at the position `start`.
fn causal_mask(
  outputs : Int32,
  inputs : Int32,
  start~ : Int32 = 0,
) -> @tf.Tensor raise @tf.TfError {
  let i = @tf.range(start.to_double(), (start + outputs).to_double())
  let j = @tf.range(0, inputs.to_double())
  i.reshape([1, outputs, 1]).greater_equal(j)
}

///|
/// Allows what both masks allow.
fn combine_masks(
  a : @tf.Tensor?,
  b : @tf.Tensor,
) -> @tf.Tensor? raise @tf.TfError {
  match a {
    None => Some(b)
    Some(a) => Some(a.cast(Bool).logical_and(b.cast(Bool)))
  }
}

///|
/// Attention with several heads: every position of the query gets a mixture of the
/// values, weighted by how well their keys match.
///
/// The layer has two or more inputs, for `Layer::apply_all`: the query, the value and,
/// if it is not the same as the value, the key. For self-attention, pass the same symbol
/// twice. With `attention_mask`, the last input is a mask of shape
/// `[batch, positions of the query, positions of the value]` that is 0 where a position
/// must not be attended to. Masks of the inputs, for example from `embedding`, are
/// respected, too; with `use_causal_mask`, no position sees later ones.
///
/// With `return_attention_scores`, the layer has the scores as a second output, of shape
/// `[batch, heads, positions of the query, positions of the value]`.
///
/// `attention_axes` are the axes to attend over, by default all but the batch and the
/// last one.
pub fn multi_head_attention(
  num_heads : Int32,
  key_dim : Int32,
  value_dim~ : Int32 = key_dim,
  dropout~ : Double = 0,
  use_bias~ : Bool = true,
  output_shape? : Array[Int32],
  attention_axes? : Array[Int32],
  attention_mask~ : Bool = false,
  use_causal_mask~ : Bool = false,
  return_attention_scores~ : Bool = false,
  kernel_initializer~ : Initializer = glorot_uniform(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let attention = {
    num_heads,
    key_dim,
    value_dim,
    dropout,
    use_bias,
    output_shape,
    axes: attention_axes,
    kernel_initializer,
    bias_initializer,
    kernel_regularizer,
    bias_regularizer,
    kernel_constraint,
    bias_constraint,
  }
  // Separates the mask from the other inputs.
  let split = (n : Int32) => {
    let tensors = if attention_mask { n - 1 } else { n }
    guard tensors is (2 | 3) else {
      raise @tf.TfError::InvalidArgument(
        "multi_head_attention expects a query, a value, optionally a key\{if attention_mask { ", and a mask" } else { "" }}, but got \{n} input(s)",
      )
    }
    tensors
  }
  Layer::multi(
    "multi_head_attention",
    children=[],
    (layer, shapes) => {
      let n = split(shapes.length())
      let (query, value) = (shapes[0], shapes[1])
      let output = attention.infer(layer, query, value, shapes[n - 1])
      if !return_attention_scores {
        return [output]
      }
      let (axes, _, _) = attention.equations(query.length())
      let scores = []
      for i in 0..<(query.length() - 1) {
        if !axes.contains(i) {
          scores.push(query[i])
        }
      }
      scores.push(num_heads)
      scores.append(axes.map(a => query[a]))
      scores.append(axes.map(a => value[a]))
      [output, scores]
    },
    (layer, xs, context) => {
      let n = split(xs.length())
      let (query, value, key) = (xs[0], xs[1], xs[n - 1])
      let mut mask = None
      if context.masks[0] is Some(m) {
        mask = combine_masks(mask, m.expand_dims(axis=2))
      }
      if context.masks[1] is Some(m) {
        mask = combine_masks(mask, m.expand_dims(axis=1))
      }
      if use_causal_mask {
        mask = combine_masks(mask, causal_mask(query.shape[1], value.shape[1]))
      }
      if attention_mask {
        mask = combine_masks(mask, xs[n])
      }
      let (to_query, to_key, to_value, to_output) = projections(layer)
      let training = context.training
      let (output, scores) = attention.attend(
        to_query.call([query], training~),
        to_key.call([key], training~),
        to_value.call([value], training~),
        mask,
        training,
      )
      let output = to_output.call([output], training~)
      if return_attention_scores {
        [output, scores]
      } else {
        [output]
      }
    },
    masking=KeepMask,
    arguments=n => {
      let names = ["value"]
      if (if attention_mask { n - 1 } else { n }) == 3 {
        names.push("key")
      }
      if attention_mask {
        names.push("attention_mask")
      }
      let options : Map[String, Json] = Map([])
      if use_causal_mask {
        options["use_causal_mask"] = true
      }
      if return_attention_scores {
        options["return_attention_scores"] = true
      }
      (names, options)
    },
    class_name="MultiHeadAttention",
    config=() => {
      "num_heads": num_heads,
      "key_dim": key_dim,
      "value_dim": value_dim,
      "dropout": dropout,
      "use_bias": use_bias,
      "output_shape": optional(output_shape, shape_json),
      "attention_axes": optional(attention_axes, shape_json),
      "kernel_initializer": kernel_initializer.json(),
      "bias_initializer": bias_initializer.json(),
      "kernel_regularizer": optional(kernel_regularizer, r => r.json()),
      "bias_regularizer": optional(bias_regularizer, r => r.json()),
      "kernel_constraint": optional(kernel_constraint, c => c.json()),
      "bias_constraint": optional(bias_constraint, c => c.json()),
    },
  )
}
