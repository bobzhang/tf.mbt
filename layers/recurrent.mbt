// Recurrent layers over sequences `[batch, steps, features]`.

///|
/// What a recurrent layer computes in every step: new states from an input and the
/// previous states. The first state is the output.
struct Cell {
  /// Holds the weights and the configuration.
  layer : Layer
  /// Creates the weights for the shape of the input of a step, and returns the shapes
  /// of the states.
  build : (Layer, Array[Int32]) -> Array[Array[Int32]] raise @tf.TfError
  /// Prepares a run over a sequence whose steps have this shape.
  start : (Layer, Array[Int32], Bool) -> CellRun raise @tf.TfError
}

///|
priv struct CellRun {
  /// The part of the computation that does not depend on the states. It gets a single
  /// step, or all of them at once with an additional second dimension, which is faster.
  prepare : (@tf.Tensor) -> @tf.Tensor raise @tf.TfError
  step : (@tf.Tensor, Array[@tf.Tensor]) -> Array[@tf.Tensor] raise @tf.TfError
}

///|
fn Cell::new(
  class_name : String,
  config : () -> Map[String, Json] raise @tf.TfError,
  build : (Layer, Array[Int32]) -> Array[Array[Int32]] raise @tf.TfError,
  start : (Layer, Array[Int32], Bool) -> CellRun raise @tf.TfError,
  children~ : Array[Layer] = [],
) -> Cell {
  let layer = Layer::multi(
    cell_kind(class_name),
    (layer, shapes) => build(layer, shapes[0]),
    (layer, xs, context) => {
      // As a layer, a cell computes one step.
      let run = start(layer, xs[0].shape, context.training)
      (run.step)((run.prepare)(xs[0]), xs[1:].to_owned())
    },
    children~,
    class_name~,
    config~,
  )
  { layer, build, start, }
}

///|
fn cell_kind(class_name : String) -> String {
  match class_name {
    "SimpleRNNCell" => "simple_rnn_cell"
    "GRUCell" => "gru_cell"
    "LSTMCell" => "lstm_cell"
    "StackedRNNCells" => "stacked_rnn_cells"
    _ => "conv_lstm2d_cell"
  }
}

///|
/// The same cell with another name, which is part of the names of the weights.
pub fn Cell::named(self : Cell, name : String) -> Cell {
  { ..self, layer: self.layer.named(name), }
}

///|
/// Options that the cells have in common.
priv struct CellOptions {
  units : Int32
  activation : Activation
  use_bias : Bool
  dropout : Double
  recurrent_dropout : Double
  kernel_initializer : Initializer
  recurrent_initializer : Initializer
  bias_initializer : Initializer
  kernel_regularizer : Regularizer?
  recurrent_regularizer : Regularizer?
  bias_regularizer : Regularizer?
  kernel_constraint : Constraint?
  recurrent_constraint : Constraint?
  bias_constraint : Constraint?
}

///|
fn CellOptions::config(
  self : CellOptions,
  more : Map[String, Json],
) -> Map[String, Json] raise @tf.TfError {
  let config : Map[String, Json] = {
    "units": self.units,
    "activation": self.activation.json(),
    "use_bias": self.use_bias,
    "kernel_initializer": self.kernel_initializer.json(),
    "recurrent_initializer": self.recurrent_initializer.json(),
    "bias_initializer": self.bias_initializer.json(),
    "kernel_regularizer": optional(self.kernel_regularizer, r => r.json()),
    "recurrent_regularizer": optional(self.recurrent_regularizer, r => r.json()),
    "bias_regularizer": optional(self.bias_regularizer, r => r.json()),
    "kernel_constraint": optional(self.kernel_constraint, c => c.json()),
    "recurrent_constraint": optional(self.recurrent_constraint, c => c.json()),
    "bias_constraint": optional(self.bias_constraint, c => c.json()),
    "dropout": self.dropout,
    "recurrent_dropout": self.recurrent_dropout,
  }
  for k, v in more {
    config[k] = v
  }
  config
}

///|
/// Creates the weights, given the shapes without the last dimension, which is
/// `units * gates`.
fn CellOptions::add_weights(
  self : CellOptions,
  layer : Layer,
  kernel : Array[Int32],
  recurrent : Array[Int32],
  gates : Int32,
) -> Unit raise @tf.TfError {
  let size = self.units * gates
  layer.add_weight(
    "kernel",
    kernel + [size],
    self.kernel_initializer,
    regularizer?=self.kernel_regularizer,
    constraint?=self.kernel_constraint,
  )
  layer.add_weight(
    "recurrent_kernel",
    recurrent + [size],
    self.recurrent_initializer,
    regularizer?=self.recurrent_regularizer,
    constraint?=self.recurrent_constraint,
  )
  if self.use_bias {
    layer.add_weight(
      "bias",
      [size],
      self.bias_initializer,
      regularizer?=self.bias_regularizer,
      constraint?=self.bias_constraint,
    )
  }
}

///|
/// Drops the same inputs in every step.
fn CellOptions::drop_inputs(
  self : CellOptions,
  shape : Array[Int32],
  training : Bool,
) -> ((@tf.Tensor) -> @tf.Tensor raise @tf.TfError) raise @tf.TfError {
  guard training && self.dropout > 0 else { return x => x }
  let mask = @tf.ones(shape).dropout(self.dropout)
  x => {
    if x.rank() > shape.length() {
      x.mul(mask.expand_dims(axis=1))
    } else {
      x.mul(mask)
    }
  }
}

///|
/// Drops the same parts of the previous output in every step.
fn CellOptions::drop_state(
  self : CellOptions,
  shape : Array[Int32],
  training : Bool,
) -> ((@tf.Tensor) -> @tf.Tensor raise @tf.TfError) raise @tf.TfError {
  guard training && self.recurrent_dropout > 0 else { return h => h }
  let mask = @tf.ones(shape).dropout(self.recurrent_dropout)
  h => h.mul(mask)
}

///|
/// A cell with fully connected gates. `step` maps the transformed input, the recurrent
/// kernel and the states to the new states.
fn dense_cell(
  class_name : String,
  gates : Int32,
  states : Int32,
  options : CellOptions,
  config : () -> Map[String, Json] raise @tf.TfError,
  step : (@tf.Tensor, @tf.Tensor, Array[@tf.Tensor]) -> Array[@tf.Tensor] raise @tf.TfError,
) -> Cell {
  let units = options.units
  Cell::new(
    class_name,
    () => options.config(config()),
    (layer, shape) => {
      options.add_weights(layer, [shape[shape.length() - 1]], [units], gates)
      Array::makei(states, _ => [shape[0], units])
    },
    (layer, shape, training) => {
      let drop_inputs = options.drop_inputs(shape, training)
      let drop_state = options.drop_state([shape[0], units], training)
      let w = layer.weight("recurrent_kernel")
      {
        prepare: x => {
          let z = dot_last(drop_inputs(x), layer.weight("kernel"))
          if options.use_bias {
            z.add(layer.weight("bias"))
          } else {
            z
          }
        },
        step: (z, states) => {
          step(z, w, [drop_state(states[0])] + states[1:].to_owned())
        },
      }
    },
  )
}

///|
/// The cell of `simple_rnn`.
pub fn simple_rnn_cell(
  units : Int32,
  activation~ : Activation = Tanh,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Cell {
  dense_cell(
    "SimpleRNNCell",
    1,
    1,
    {
      units,
      activation,
      use_bias,
      dropout,
      recurrent_dropout,
      kernel_initializer,
      recurrent_initializer,
      bias_initializer,
      kernel_regularizer,
      recurrent_regularizer,
      bias_regularizer,
      kernel_constraint,
      recurrent_constraint,
      bias_constraint,
    },
    () => Map([]),
    (z, w, state) => [activation.apply(z.add(state[0].mat_mul(w)))],
  )
}

///|
/// The cell of `gru`.
pub fn gru_cell(
  units : Int32,
  activation~ : Activation = Tanh,
  recurrent_activation~ : Activation = HardSigmoid,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Cell {
  dense_cell(
    "GRUCell",
    3,
    1,
    {
      units,
      activation,
      use_bias,
      dropout,
      recurrent_dropout,
      kernel_initializer,
      recurrent_initializer,
      bias_initializer,
      kernel_regularizer,
      recurrent_regularizer,
      bias_regularizer,
      kernel_constraint,
      recurrent_constraint,
      bias_constraint,
    },
    () => {
      "recurrent_activation": recurrent_activation.json(),
      "reset_after": false,
    },
    (z, w, state) => {
      let h = state[0]
      let ws = w.split_sizes([2 * units, units], axis=1)
      let z = z.split(3, axis=1)
      let g = h.mat_mul(ws[0]).split(2, axis=1)
      let update = recurrent_activation.apply(z[0].add(g[0]))
      let reset = recurrent_activation.apply(z[1].add(g[1]))
      let candidate = activation.apply(z[2].add(reset.mul(h).mat_mul(ws[1])))
      [update.mul(h).add(@tf.scalar(1).sub(update).mul(candidate))]
    },
  )
}

///|
/// `initializer` for the bias of 4 gates, but 1 for the forget gate.
fn forget_bias(initializer : Initializer, units : Int32) -> Initializer {
  Initializer::new(_ => {
    @tf.concat([
      initializer.apply([units]),
      @tf.ones([units]),
      initializer.apply([units * 2]),
    ])
  })
}

///|
/// The states after a step from the values of the 4 gates.
fn lstm_step(
  g : Array[@tf.Tensor],
  carry : @tf.Tensor,
  activation : Activation,
  recurrent_activation : Activation,
) -> Array[@tf.Tensor] raise @tf.TfError {
  let keep = recurrent_activation.apply(g[1]).mul(carry)
  let carry = recurrent_activation
    .apply(g[0])
    .mul(activation.apply(g[2]))
    .add(keep)
  let output = recurrent_activation.apply(g[3])
  [output.mul(activation.apply(carry)), carry]
}

///|
/// The cell of `lstm`.
pub fn lstm_cell(
  units : Int32,
  activation~ : Activation = Tanh,
  recurrent_activation~ : Activation = HardSigmoid,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  unit_forget_bias~ : Bool = false,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Cell {
  dense_cell(
    "LSTMCell",
    4,
    2,
    {
      units,
      activation,
      use_bias,
      dropout,
      recurrent_dropout,
      kernel_initializer,
      recurrent_initializer,
      bias_initializer: if unit_forget_bias {
        forget_bias(bias_initializer, units)
      } else {
        bias_initializer
      },
      kernel_regularizer,
      recurrent_regularizer,
      bias_regularizer,
      kernel_constraint,
      recurrent_constraint,
      bias_constraint,
    },
    () => {
      "recurrent_activation": recurrent_activation.json(),
      "unit_forget_bias": unit_forget_bias,
      "bias_initializer": bias_initializer.json(),
    },
    (z, w, state) => {
      let g = z.add(state[0].mat_mul(w)).split(4, axis=1)
      lstm_step(g, state[1], activation, recurrent_activation)
    },
  )
}

///|
/// Several cells on top of each other. In `rnn` with `return_state`, the states of the
/// last cell come first.
pub fn stacked_cells(cells : Array[Cell]) -> Cell raise @tf.TfError {
  guard !cells.is_empty() else {
    raise InvalidArgument("stacked_cells needs at least one cell")
  }
  // tfjs uses these names for the weights.
  let cells = cells.mapi((i, cell) => cell.named("RNNCell_\{i}"))
  // Set when the weights are created: the number of states of each cell.
  let counts : Array[Int32] = Array::make(cells.length(), 0)
  Cell::new(
    "StackedRNNCells",
    () => { "cells": Json::array(cells.map(c => c.layer.to_json())) },
    children=cells.map(c => c.layer),
    (_, shape) => {
      let mut shape = shape
      let mut all : Array[Array[Int32]] = []
      for i, cell in cells {
        let states = (cell.build)(cell.layer, shape)
        counts[i] = states.length()
        shape = states[0]
        all = states + all
      }
      all
    },
    (_, shape, training) => {
      let runs = []
      let mut shape = shape
      for cell in cells {
        runs.push((cell.start)(cell.layer, shape, training))
        shape = (cell.build)(cell.layer, shape)[0]
      }
      {
        prepare: runs[0].prepare,
        step: (z, states) => {
          let mut z = z
          let mut all : Array[@tf.Tensor] = []
          let mut end = states.length()
          for i, run in runs {
            if i > 0 {
              z = (run.prepare)(z)
            }
            let old = states[end - counts[i]:end].to_owned()
            end -= counts[i]
            let new = (run.step)(z, old)
            z = new[0]
            all = new + all
          }
          all
        },
      }
    },
  )
}

///|
/// Options of all recurrent layers.
priv struct Sequence {
  return_sequences : Bool
  return_state : Bool
  go_backwards : Bool
  stateful : Bool
}

///|
fn Sequence::config(self : Sequence) -> Map[String, Json] {
  {
    "return_sequences": self.return_sequences,
    "return_state": self.return_state,
    "go_backwards": self.go_backwards,
    "stateful": self.stateful,
    "unroll": false,
  }
}

///|
/// A layer that runs a cell over sequences. The states to start with can follow the
/// sequence in the inputs.
fn recurrent(
  kind : String,
  class_name : String,
  cell : Cell,
  options : Sequence,
  rank~ : Int32 = 3,
) -> Layer {
  Layer::multi(
    kind,
    class_name~,
    children=[cell.layer],
    scope=Merged,
    config=() => {
      let config = options.config()
      if class_name == "RNN" {
        config["cell"] = cell.layer.to_json()
      } else if cell.layer.config is Some(f) {
        for k, v in f() {
          config[k] = v
        }
      }
      config
    },
    masking=if options.return_sequences { KeepMask } else { NoMask },
    (layer, shapes) => {
      guard !shapes.is_empty() else {
        raise InvalidArgument("Layer \{layer.name} needs an input")
      }
      let shape = ranked(layer, [shapes[0]], rank)
      let states = (cell.build)(cell.layer, [shape[0]] + shape[2:].to_owned())
      if shapes.length() > 1 {
        guard shapes.length() == states.length() + 1 else {
          raise InvalidArgument(
            "RNN Layer has \{states.length()} state(s) but was passed \{shapes.length() - 1} initial state(s).",
          )
        }
        for i, s in states {
          let given = shapes[i + 1]
          guard given.length() == s.length() && given[1:] == s[1:] else {
            raise ShapeMismatch(
              "State \{i} is incompatible with layer \{layer.name}: expected shape=\{show_shape(s)}, received shape=\{show_shape(given)}",
            )
          }
        }
      }
      let output = if options.return_sequences {
        shape[:2].to_owned() + states[0][1:].to_owned()
      } else {
        states[0]
      }
      if options.return_state {
        [output] + states
      } else {
        [output]
      }
    },
    (layer, xs, context) => {
      let x = xs[0]
      let steps = x.shape[1]
      guard steps > 0 else {
        raise ShapeMismatch("Layer \{layer.name} got an empty sequence")
      }
      let shape = [x.shape[0]] + x.shape[2:].to_owned()
      let run = (cell.start)(cell.layer, shape, context.training)
      let mut states = if xs.length() > 1 {
        xs[1:].to_owned()
      } else if layer.states.is_empty() {
        (cell.build)(cell.layer, shape).map(s => @tf.zeros(s))
      } else {
        guard layer.states[0].shape[0] == shape[0] else {
          raise ShapeMismatch(
            "The stateful layer \{layer.name} has states for a batch of \{layer.states[0].shape[0]} samples, but got \{shape[0]}. Use reset_states before a different batch.",
          )
        }
        layer.states
      }
      let inputs = (run.prepare)(x).unstack(axis=1)
      let masks = match context.masks[0] {
        Some(mask) =>
          // Like the states, with dimensions of size 1.
          mask
          .cast(Bool)
          .reshape(
            mask.shape[:2].to_owned() + Array::make(states[0].rank() - 1, 1),
          )
          .unstack(axis=1)
        None => []
      }
      if options.go_backwards {
        inputs.rev_in_place()
        masks.rev_in_place()
      }
      let outputs = []
      for t, z in inputs {
        let new = (run.step)(z, states)
        // Steps that are masked repeat the last output.
        states = if masks.is_empty() {
          new
        } else {
          new.mapi((i, s) => masks[t].broadcast_to(s.shape).where_(s, states[i]))
        }
        if options.return_sequences {
          outputs.push(states[0])
        }
      }
      if options.stateful {
        let old = layer.states
        layer.states = @tf.no_grad(() => states.map(s => s.clone().keep()))
        for s in old {
          s.dispose()
        }
      }
      let output = if options.return_sequences {
        @tf.stack(outputs, axis=1)
      } else {
        states[0]
      }
      if options.return_state {
        [output] + states
      } else {
        [output]
      }
    },
  )
}

///|
/// Runs a cell over sequences, see `stacked_cells`.
///
/// `return_sequences` gives the outputs of all steps instead of the last one. With
/// `return_state`, the layer has the last states as additional outputs, see
/// `Layer::apply_multi`; the states to start with can follow the sequence in the
/// inputs. A `stateful` layer continues with its last states in the next batch.
pub fn rnn(
  cell : Cell,
  return_sequences~ : Bool = false,
  return_state~ : Bool = false,
  go_backwards~ : Bool = false,
  stateful~ : Bool = false,
) -> Layer {
  recurrent("rnn", "RNN", cell, {
    return_sequences,
    return_state,
    go_backwards,
    stateful,
  })
}

///|
/// A fully connected layer that also gets its previous output as input. See `rnn` for
/// the options that recurrent layers have in common.
pub fn simple_rnn(
  units : Int32,
  activation~ : Activation = Tanh,
  return_sequences~ : Bool = false,
  return_state~ : Bool = false,
  go_backwards~ : Bool = false,
  stateful~ : Bool = false,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let cell = simple_rnn_cell(
    units,
    activation~,
    dropout~,
    recurrent_dropout~,
    use_bias~,
    kernel_initializer~,
    recurrent_initializer~,
    bias_initializer~,
    kernel_regularizer?,
    recurrent_regularizer?,
    bias_regularizer?,
    kernel_constraint?,
    recurrent_constraint?,
    bias_constraint?,
  )
  recurrent("simple_rnn", "SimpleRNN", cell, {
    return_sequences,
    return_state,
    go_backwards,
    stateful,
  })
}

///|
/// Gated recurrent unit, https://arxiv.org/abs/1406.1078
pub fn gru(
  units : Int32,
  activation~ : Activation = Tanh,
  recurrent_activation~ : Activation = HardSigmoid,
  return_sequences~ : Bool = false,
  return_state~ : Bool = false,
  go_backwards~ : Bool = false,
  stateful~ : Bool = false,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let cell = gru_cell(
    units,
    activation~,
    recurrent_activation~,
    dropout~,
    recurrent_dropout~,
    use_bias~,
    kernel_initializer~,
    recurrent_initializer~,
    bias_initializer~,
    kernel_regularizer?,
    recurrent_regularizer?,
    bias_regularizer?,
    kernel_constraint?,
    recurrent_constraint?,
    bias_constraint?,
  )
  recurrent("gru", "GRU", cell, {
    return_sequences,
    return_state,
    go_backwards,
    stateful,
  })
}

///|
/// Long short-term memory, https://www.bioinf.jku.at/publications/older/2604.pdf
///
/// `unit_forget_bias` starts with a bias of 1 for the forget gate, so that the layer
/// remembers its state at first. This helps with long sequences.
pub fn lstm(
  units : Int32,
  activation~ : Activation = Tanh,
  recurrent_activation~ : Activation = HardSigmoid,
  return_sequences~ : Bool = false,
  return_state~ : Bool = false,
  go_backwards~ : Bool = false,
  stateful~ : Bool = false,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  unit_forget_bias~ : Bool = false,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let cell = lstm_cell(
    units,
    activation~,
    recurrent_activation~,
    dropout~,
    recurrent_dropout~,
    use_bias~,
    unit_forget_bias~,
    kernel_initializer~,
    recurrent_initializer~,
    bias_initializer~,
    kernel_regularizer?,
    recurrent_regularizer?,
    bias_regularizer?,
    kernel_constraint?,
    recurrent_constraint?,
    bias_constraint?,
  )
  recurrent("lstm", "LSTM", cell, {
    return_sequences,
    return_state,
    go_backwards,
    stateful,
  })
}

///|
/// An LSTM with convolutions over sequences of images `[batch, steps, height, width,
/// channels]`, https://arxiv.org/abs/1506.04214
pub fn conv_lstm2d(
  filters : Int32,
  kernel_size : Array[Int32],
  strides~ : Array[Int32] = [1],
  pad~ : @tf.Pad = Valid,
  dilations~ : Array[Int32] = [1],
  data_format~ : DataFormat = ChannelsLast,
  activation~ : Activation = Tanh,
  recurrent_activation~ : Activation = HardSigmoid,
  return_sequences~ : Bool = false,
  return_state~ : Bool = false,
  go_backwards~ : Bool = false,
  stateful~ : Bool = false,
  dropout~ : Double = 0,
  recurrent_dropout~ : Double = 0,
  use_bias~ : Bool = true,
  unit_forget_bias~ : Bool = false,
  kernel_initializer~ : Initializer = glorot_normal(),
  recurrent_initializer~ : Initializer = orthogonal(),
  bias_initializer~ : Initializer = zeros(),
  kernel_regularizer? : Regularizer,
  recurrent_regularizer? : Regularizer,
  bias_regularizer? : Regularizer,
  kernel_constraint? : Constraint,
  recurrent_constraint? : Constraint,
  bias_constraint? : Constraint,
) -> Layer {
  let window = repeated(kernel_size, 2)
  let strides = repeated(strides, 2)
  let dilations = repeated(dilations, 2)
  let options = {
    units: filters,
    activation,
    use_bias,
    dropout,
    recurrent_dropout,
    kernel_initializer,
    recurrent_initializer,
    bias_initializer: if unit_forget_bias {
      forget_bias(bias_initializer, filters)
    } else {
      bias_initializer
    },
    kernel_regularizer,
    recurrent_regularizer,
    bias_regularizer,
    kernel_constraint,
    recurrent_constraint,
    bias_constraint,
  }
  let cell = Cell::new(
    "ConvLSTM2DCell",
    () => {
      let config = options.config({
        "filters": filters,
        "kernel_size": window,
        "strides": strides,
        "padding": pad_json(pad),
        "dilation_rate": dilations,
        "data_format": data_format.json(),
        "recurrent_activation": recurrent_activation.json(),
        "unit_forget_bias": unit_forget_bias,
        "bias_initializer": bias_initializer.json(),
      })
      config.remove("units")
      config
    },
    (layer, shape) => {
      options.add_weights(layer, window + [shape[3]], window + [filters], 4)
      let out = spatial_shape(shape, window, strides, dilations, pad, filters)
      [out, out]
    },
    (layer, shape, training) => {
      let out = spatial_shape(shape, window, strides, dilations, pad, filters)
      let drop_inputs = options.drop_inputs(shape, training)
      let drop_state = options.drop_state(out, training)
      let w = layer.weight("recurrent_kernel")
      {
        prepare: x => {
          let x = drop_inputs(x)
          let lead = x.shape[:x.rank() - 3].to_owned()
          let y = x
            .reshape([-1] + shape[1:].to_owned())
            .conv2d(layer.weight("kernel"), strides~, pad~, dilations~)
          let y = if use_bias { y.add(layer.weight("bias")) } else { y }
          y.reshape(lead + y.shape[1:].to_owned())
        },
        step: (z, states) => {
          let g = z.add(drop_state(states[0]).conv2d(w, pad=Same))
          lstm_step(
            g.split(4, axis=3),
            states[1],
            activation,
            recurrent_activation,
          )
        },
      }
    },
  )
  recurrent(
    "conv_lstm2d",
    "ConvLSTM2D",
    cell,
    { return_sequences, return_state, go_backwards, stateful, },
    rank=5,
  ).in_format(data_format, 2)
}

///|
/// How `bidirectional` combines the outputs of both directions.
pub(all) enum BidirectionalMerge {
  ConcatOutputs
  SumOutputs
  MulOutputs
  AverageOutputs
  /// The layer has two outputs, see `Layer::apply_multi`.
  SeparateOutputs
}

///|
/// Runs a recurrent layer in both directions. `make` creates the layer, given whether
/// it should go backwards:
///
/// ```mbt check
/// test {
///   let layer = @layers.bidirectional(back => @layers.lstm(8, go_backwards=back))
///   assert_eq(layer.apply(@layers.input([5, 2])).shape, [-1, 16])
/// }
/// ```
///
/// Additional inputs and outputs for the states are those of the forward layer,
/// followed by those of the other one.
pub fn bidirectional(
  make : (Bool) -> Layer,
  merge~ : BidirectionalMerge = ConcatOutputs,
) -> Layer {
  let inner = make(false)
  let forward = inner.named("forward_\{inner.name}")
  let backward = make(true).named("backward_\{inner.name}")
  let split = (n : Int32) => 1 + (n - 1) / 2
  Layer::multi(
    "bidirectional",
    children=[forward, backward],
    class_name="Bidirectional",
    config=() => {
      "layer": inner.to_json(),
      "merge_mode": match merge {
        ConcatOutputs => "concat"
        SumOutputs => "sum"
        MulOutputs => "mul"
        AverageOutputs => "ave"
        SeparateOutputs => Json::null()
      },
    },
    masking=forward.masking,
    (layer, shapes) => {
      let (first, second) = both(layer, shapes, split(shapes.length()))
      let a = (forward.infer)(forward, first)
      let b = (backward.infer)(backward, second)
      let outputs = match merge {
        ConcatOutputs => {
          let last = a[0].length() - 1
          [a[0][:last].to_owned() + [2 * a[0][last]]]
        }
        SeparateOutputs => [a[0], b[0]]
        _ => [a[0]]
      }
      outputs + a[1:].to_owned() + b[1:].to_owned()
    },
    (layer, xs, context) => {
      let (first, second) = both(layer, xs, split(xs.length()))
      let a = (forward.run)(forward, first, context)
      let b = (backward.run)(backward, second, context)
      // The backward outputs come in the order in which they were computed.
      let last = if a[0].rank() == xs[0].rank() {
        b[0].reverse(axis=[1])
      } else {
        b[0]
      }
      let outputs = match merge {
        ConcatOutputs => [@tf.concat([a[0], last], axis=-1)]
        SumOutputs => [a[0].add(last)]
        MulOutputs => [a[0].mul(last)]
        AverageOutputs => [a[0].add(last).mul(0.5)]
        SeparateOutputs => [a[0], last]
      }
      outputs + a[1:].to_owned() + b[1:].to_owned()
    },
  )
}

///|
/// Divides the inputs of a bidirectional layer: both directions get the first one, and
/// half of the states.
fn[T] both(
  layer : Layer,
  xs : Array[T],
  middle : Int32,
) -> (Array[T], Array[T]) raise @tf.TfError {
  guard xs.length() % 2 == 1 else {
    raise InvalidArgument(
      "Layer \{layer.name} needs a sequence and the same number of states for both directions",
    )
  }
  (xs[:middle].to_owned(), [xs[0]] + xs[middle:].to_owned())
}

///|
/// Applies a layer to every step of a sequence.
pub fn time_distributed(layer : Layer) -> Layer {
  Layer::multi(
    "time_distributed",
    children=[layer],
    scope=Merged,
    class_name="TimeDistributed",
    config=() => { "layer": layer.to_json() },
    masking=KeepMask,
    (self, shapes) => {
      let shape = one_shape(self, shapes)
      guard shape.length() >= 3 else {
        raise ShapeMismatch(
          "TimeDistributed layer expects an input shape >= 3D, but received input shape \{show_shape(shape)}",
        )
      }
      (layer.infer)(layer, [[-1] + shape[2:].to_owned()]).map(out => {
        [shape[0], shape[1]] + out[1:].to_owned()
      })
    },
    (_, xs, context) => {
      let s = xs[0].shape
      let ys = (layer.run)(
        layer,
        [xs[0].reshape([s[0] * s[1]] + s[2:].to_owned())],
        { training: context.training, masks: [None], },
      )
      ys.map(y => y.reshape([s[0], s[1]] + y.shape[1:].to_owned()))
    },
  )
}
