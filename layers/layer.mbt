///|
/// A parameter of a layer.
pub struct Weight {
  name : String
  variable : @tf.Variable
  /// Whether training changes it. Running averages, for example, are not trainable.
  trainable : Bool
  regularizer : Regularizer?
  constraint : Constraint?
}

///|
/// A step in a model: a function of tensors with its own weights.
///
/// Weights are created once the shape of the input is known. In shapes, the batch size
/// and other dimensions that are not fixed are -1.
pub struct Layer {
  name : String
  /// The name of the class in Keras, empty for custom layers.
  class_name : String
  priv weights : Array[Weight]
  /// Layers used by this one.
  priv children : Array[Layer]
  priv scope : Scope
  mut trainable : Bool
  /// The states that a stateful recurrent layer keeps from one batch to the next.
  priv mut states : Array[@tf.Tensor]
  priv masking : Masking
  /// Creates the weights and computes the shapes of the outputs.
  priv infer : (Layer, Array[Array[Int32]]) -> Array[Array[Int32]] raise @tf.TfError
  priv run : (Layer, Array[@tf.Tensor], Context) -> Array[@tf.Tensor] raise @tf.TfError
  /// The options as in the files of Keras, besides the name.
  priv config : (() -> Map[String, Json] raise @tf.TfError)?
  /// For a number of inputs, the names that Keras gives to those after the first one,
  /// and other arguments it applies the layer with. Without it, they are a list.
  priv arguments : ((Int32) -> (Array[String], Map[String, Json]))?
}

///|
/// How the weights of children are named when they are saved.
priv enum Scope {
  /// `layer/child/weight`
  Nested
  /// `layer/weight`
  Merged
  /// `child/weight`
  Separate
}

///|
/// Masks tell which steps of sequences are to be ignored.
priv enum Masking {
  /// The outputs have no mask.
  NoMask
  /// The mask of the first input is that of the first output, too.
  KeepMask
  ComputeMask(
    (Layer, Array[@tf.Tensor], Array[@tf.Tensor?]) -> @tf.Tensor? raise @tf.TfError,
  )
}

///|
/// What layers get besides their inputs.
priv struct Context {
  training : Bool
  /// Masks of the inputs.
  masks : Array[@tf.Tensor?]
}

///|
let name_counts : Map[String, Int32] = Map([])

///|
fn unique_name(kind : String) -> String {
  let n = name_counts.get_or_default(kind, 0) + 1
  name_counts[kind] = n
  "\{kind}_\{n}"
}

///|
/// Defines a new kind of layer.
///
/// `infer` gets the shapes of the inputs, creates the weights with
/// `Layer::add_weight` and returns the shape of the output. `run` computes the output;
/// its last parameter tells whether the model is being trained.
///
/// Models can only be saved if their custom layers have a `class_name` and a `config`.
/// To load them, pass a function that creates the layer from its configuration as
/// `custom` to `model_from_json`.
pub fn Layer::new(
  kind : String,
  infer : (Layer, Array[Array[Int32]]) -> Array[Int32] raise @tf.TfError,
  run : (Layer, Array[@tf.Tensor], Bool) -> @tf.Tensor raise @tf.TfError,
  name~ : String = unique_name(kind),
  children~ : Array[Layer] = [],
  class_name~ : String = "",
  config? : () -> Map[String, Json] raise @tf.TfError,
  keeps_mask~ : Bool = false,
) -> Layer {
  Layer::multi(
    kind,
    (layer, shapes) => [infer(layer, shapes)],
    (layer, xs, context) => [run(layer, xs, context.training)],
    name~,
    children~,
    class_name~,
    config?,
    masking=if keeps_mask { KeepMask } else { NoMask },
  )
}

///|
/// A layer that can have several outputs and use masks.
fn Layer::multi(
  kind : String,
  infer : (Layer, Array[Array[Int32]]) -> Array[Array[Int32]] raise @tf.TfError,
  run : (Layer, Array[@tf.Tensor], Context) -> Array[@tf.Tensor] raise @tf.TfError,
  name~ : String = unique_name(kind),
  children~ : Array[Layer] = [],
  scope~ : Scope = Nested,
  class_name~ : String = "",
  config? : () -> Map[String, Json] raise @tf.TfError,
  masking~ : Masking = NoMask,
  arguments? : (Int32) -> (Array[String], Map[String, Json]),
) -> Layer {
  {
    name,
    class_name,
    weights: [],
    children,
    scope,
    trainable: true,
    states: [],
    masking,
    infer,
    run,
    config,
    arguments,
  }
}

///|
/// Makes the layer known to Keras and tfjs under a class name.
fn Layer::saved_as(
  self : Layer,
  class_name : String,
  config : () -> Map[String, Json] raise @tf.TfError,
) -> Layer {
  { ..self, class_name, config: Some(config), }
}

///|
fn Layer::with_arguments(
  self : Layer,
  arguments : (Int32) -> (Array[String], Map[String, Json]),
) -> Layer {
  { ..self, arguments: Some(arguments), }
}

///|
/// Passes the mask of the input on.
fn Layer::keeps_mask(self : Layer) -> Layer {
  { ..self, masking: KeepMask, }
}

///|
/// The same layer with another name. Names must be unique in a model; they matter for
/// loading weights. Use this before applying the layer.
pub fn Layer::named(self : Layer, name : String) -> Layer {
  { ..self, name, }
}

///|
/// Creates a weight, unless the layer already has it.
pub fn Layer::add_weight(
  self : Layer,
  name : String,
  shape : Array[Int32],
  initializer : Initializer,
  trainable~ : Bool = true,
  regularizer? : Regularizer,
  constraint? : Constraint,
) -> Unit raise @tf.TfError {
  guard !shape.contains(-1) else {
    raise ShapeMismatch(
      "Layer \{self.name}: the last dimension of the inputs should be defined",
    )
  }
  for w in self.weights {
    if w.name == name {
      guard w.variable.shape() == shape else {
        raise ShapeMismatch(
          "Layer \{self.name} was built for a different input: its \{name} is \{show_shape(w.variable.shape())}, but should be \{show_shape(shape)}",
        )
      }
      return
    }
  }
  let variable = @tf.tidy(() => {
    @tf.variable(initializer.apply(shape), trainable~)
  })
  self.weights.push({ name, variable, trainable, regularizer, constraint, })
}

///|
/// The current value of a weight.
pub fn Layer::weight(
  self : Layer,
  name : String,
) -> @tf.Tensor raise @tf.TfError {
  for w in self.weights {
    if w.name == name {
      return w.variable.value()
    }
  }
  raise InvalidArgument("Layer \{self.name} has no weight \{name}")
}

///|
/// The weights of this layer and the layers it consists of.
pub fn Layer::weights(self : Layer) -> Array[Weight] {
  let all = self.weights.copy()
  for child in self.children {
    all.append(child.weights())
  }
  all
}

///|
/// The weights to be changed by training.
pub fn Layer::trainable_weights(self : Layer) -> Array[Weight] {
  if !self.trainable {
    return []
  }
  let all = self.weights.filter(w => w.trainable)
  for child in self.children {
    all.append(child.trainable_weights())
  }
  all
}

///|
/// Freezes (or unfreezes) the weights of the layer.
pub fn Layer::set_trainable(self : Layer, trainable : Bool) -> Unit {
  self.trainable = trainable
}

///|
/// The weights of the layer with their names in saved models.
fn Layer::named_weights(
  self : Layer,
  path~ : String = self.name,
) -> Array[(String, Weight)] {
  let all = self.weights.map(w => ("\{path}/\{w.name}", w))
  for child in self.children {
    let path = match self.scope {
      Nested => "\{path}/\{child.name}"
      Merged => path
      Separate => child.name
    }
    all.append(child.named_weights(path~))
  }
  all
}

///|
/// The class and options of the layer, as in saved models.
fn Layer::to_json(self : Layer) -> Json raise @tf.TfError {
  guard self.config is Some(f) && self.class_name != "" else {
    raise Unsupported(
      "Layer \{self.name} cannot be saved, because it has no class_name and config",
    )
  }
  let config : Map[String, Json] = {
    "name": self.name,
    "trainable": self.trainable,
  }
  for k, v in f() {
    config[k] = v
  }
  class_json(self.class_name, config)
}

///|
/// Forgets the states of stateful recurrent layers.
pub fn Layer::reset_states(self : Layer) -> Unit {
  for state in self.states {
    state.dispose()
  }
  self.states = []
  for child in self.children {
    child.reset_states()
  }
}

///|
/// Applies the layer to tensors, creating the weights if necessary.
pub fn Layer::call(
  self : Layer,
  inputs : Array[@tf.Tensor],
  training~ : Bool = false,
) -> @tf.Tensor raise @tf.TfError {
  let outputs = self.call_multi(inputs, training~)
  guard outputs is [output] else {
    for x in outputs {
      x.dispose()
    }
    raise self.not_single(outputs.length())
  }
  output
}

///|
/// Applies a layer with any number of outputs. `masks` are for the inputs; steps where
/// they are false are ignored by recurrent layers.
pub fn Layer::call_multi(
  self : Layer,
  inputs : Array[@tf.Tensor],
  training~ : Bool = false,
  masks~ : Array[@tf.Tensor?] = inputs.map(_ => None),
) -> Array[@tf.Tensor] raise @tf.TfError {
  (self.infer)(self, inputs.map(x => x.shape)) |> ignore
  @tf.tidy(() => (self.run)(self, inputs, { training, masks, }))
}

///|
fn Layer::not_single(self : Layer, n : Int32) -> @tf.TfError {
  InvalidArgument(
    "Layer \{self.name} has \{n} outputs, use `apply_multi` or `call_multi`",
  )
}

///|
/// The masks of the outputs.
fn Layer::output_masks(
  self : Layer,
  inputs : Array[@tf.Tensor],
  masks : Array[@tf.Tensor?],
  outputs : Int32,
) -> Array[@tf.Tensor?] raise @tf.TfError {
  let all : Array[@tf.Tensor?] = Array::make(outputs, None)
  all[0] = match self.masking {
    NoMask => None
    KeepMask => masks[0]
    ComputeMask(f) => f(self, inputs, masks)
  }
  all
}

///|
/// An application of a layer in a model.
priv struct Node {
  layer : Layer
  inputs : Array[Symbol]
  mut outputs : Array[Symbol]
}

///|
priv enum Source {
  Input(name~ : String, dtype~ : @tf.DType)
  /// One of the outputs.
  Output(Node)
}

///|
/// A placeholder for the input or output of a layer in a model.
pub struct Symbol {
  priv id : Int32
  shape : Array[Int32]
  priv source : Source
}

///|
let symbol_count : Ref[Int32] = Ref(0)

///|
fn Symbol::new(shape : Array[Int32], source : Source) -> Symbol {
  symbol_count.val += 1
  { id: symbol_count.val, shape, source, }
}

///|
/// An input of a model. The shape does not include the batch size.
pub fn input(
  shape : Array[Int32],
  name~ : String = unique_name("input"),
  batch_size~ : Int32 = -1,
  dtype~ : @tf.DType = F32,
) -> Symbol {
  Symbol::new([batch_size] + shape, Input(name~, dtype~))
}

///|
/// Connects the layer to the output of another one. A layer that is applied several
/// times shares its weights.
pub fn Layer::apply(self : Layer, input : Symbol) -> Symbol raise @tf.TfError {
  self.apply_all([input])
}

///|
/// Connects a layer with several inputs.
pub fn Layer::apply_all(
  self : Layer,
  inputs : Array[Symbol],
) -> Symbol raise @tf.TfError {
  let outputs = self.apply_multi(inputs)
  guard outputs is [output] else { raise self.not_single(outputs.length()) }
  output
}

///|
/// Connects a layer with any number of inputs and outputs.
pub fn Layer::apply_multi(
  self : Layer,
  inputs : Array[Symbol],
) -> Array[Symbol] raise @tf.TfError {
  let shapes = (self.infer)(self, inputs.map(s => s.shape))
  let node = { layer: self, inputs, outputs: [], }
  node.outputs = shapes.map(shape => Symbol::new(shape, Output(node)))
  node.outputs
}

///|
fn show_shape(shape : Array[Int32]) -> String {
  "[" + shape.map(d => if d < 0 { "?" } else { d.to_string() }).join(",") + "]"
}

///|
fn one_shape(
  layer : Layer,
  shapes : Array[Array[Int32]],
) -> Array[Int32] raise @tf.TfError {
  guard shapes is [shape] else {
    raise InvalidArgument(
      "Layer \{layer.name} expects one input, but got \{shapes.length()}",
    )
  }
  shape
}

///|
/// The shape of the only input, which must have the given rank.
fn ranked(
  layer : Layer,
  shapes : Array[Array[Int32]],
  rank : Int32,
) -> Array[Int32] raise @tf.TfError {
  let shape = one_shape(layer, shapes)
  guard shape.length() == rank else {
    raise ShapeMismatch(
      "Input to layer \{layer.name} is incompatible: expected ndim=\{rank}, found shape \{show_shape(shape)}",
    )
  }
  shape
}

///|
/// A layer without weights that keeps the shape of its input.
fn elementwise(
  kind : String,
  f : (@tf.Tensor, Bool) -> @tf.Tensor raise @tf.TfError,
) -> Layer {
  Layer::new(kind, one_shape, (_, xs, training) => f(xs[0], training))
}

///|
/// Finds an axis given as a negative number.
fn axis_of(axis : Int32, rank : Int32) -> Int32 raise @tf.TfError {
  let a = if axis < 0 { axis + rank } else { axis }
  guard a >= 0 && a < rank else {
    raise InvalidArgument("axis \{axis} is out of range for rank \{rank}")
  }
  a
}

///|
/// The product of dimensions, unknown if one of them is.
fn total(dims : ArrayView[Int32]) -> Int32 {
  let mut n = 1
  for d in dims {
    if d < 0 {
      return -1
    }
    n *= d
  }
  n
}
