///|
/// Whether the gradient of a kernel reads its (inputs, outputs).
fn gradient_needs(kernel : Kernel) -> (Bool, Bool) {
  match kernel {
    Unary(op) =>
      match op {
        Exp | Sigmoid | Tanh | Sqrt | Elu => (false, true)
        Neg
        | Ceil
        | Floor
        | Round
        | Sign
        | Step(_)
        | IsFinite
        | IsInf
        | IsNaN
        | LogicalNot => (false, false)
        _ => (true, false)
      }
    Binary(op) =>
      match op {
        Add
        | Sub
        | Equal
        | NotEqual
        | Less
        | LessEqual
        | Greater
        | GreaterEqual
        | LogicalAnd
        | LogicalOr
        | BitwiseAnd => (false, false)
        Pow => (true, true)
        _ => (true, false)
      }
    Reduce(op, ..) =>
      match op {
        Max | Min => (true, true)
        Prod => (true, false)
        _ => (false, false)
      }
    Softmax | LogSoftmax => (false, true)
    Select
    | Gather(..)
    | GatherNd
    | ScatterNd(_)
    | SparseToDense(_)
    | UnsortedSegmentSum(..)
    | MatMul(..)
    | Conv(_)
    | ConvBackpropInput(_)
    | ConvBackpropFilter(_)
    | DepthwiseConv(_)
    | DepthwiseConvBackpropInput(_)
    | DepthwiseConvBackpropFilter(_)
    | MaxPool(_)
    | Dilation2D(_)
    | BatchNorm(..)
    | Resize(_, ..) => (true, false)
    LRN(..) => (true, true)
    _ => (false, false)
  }
}

///|
/// Undoes broadcasting: sums `x` over the dimensions that were added or stretched to
/// get from `shape` to the shape of `x`.
fn Tensor::sum_to(self : Tensor, shape : Array[Int32]) -> Tensor raise TfError {
  if self.shape == shape {
    return self
  }
  let axes = @kernel.reduction_axes(shape, self.shape)
  let r = if axes.is_empty() { self } else { self.sum(axis=axes) }
  r.reshape(shape)
}

///|
fn first_or_all(x : Tensor, axes : Array[Int32]) -> Array[Int32] {
  @kernel.reduced_shape(x.shape, axes, true)
}

///|
/// The gradient flowing to input `i` of a kernel, given the gradients `dys` of its
/// outputs. `None` stands for a gradient of zero.
fn kernel_gradient(
  kernel : Kernel,
  xs : Array[Tensor],
  ys : Array[Tensor],
  dys : Array[Tensor],
  i : Int32,
) -> Tensor? raise TfError {
  let dy = dys[0]
  let unsupported = () => {
    TfError::Unsupported(
      "Cannot compute gradient: gradient function not found for \{kernel_name(kernel)}.",
    )
  }
  let r = match kernel {
    Unary(op) => return unary_gradient(op, xs[0], ys[0], dy)
    Binary(op) => return binary_gradient(op, xs[0], xs[1], ys[0], dy, i)
    Cast(_) => dy.cast(F32)
    Select =>
      match i {
        0 => return None
        1 => dy.mul(xs[0].cast(F32))
        _ => dy.mul(xs[0].logical_not().cast(F32))
      }
    Reduce(op, axes~) => {
      let x = xs[0]
      let kept = first_or_all(x, axes)
      match op {
        Sum => dy.reshape(kept).broadcast_to(x.shape)
        Mean => {
          let n = x.size() / Int32::max(ys[0].size(), 1)
          dy.reshape(kept).broadcast_to(x.shape).mul(1.0 / n.to_double())
        }
        Max | Min =>
          dy.reshape(kept).mul(x.equal(ys[0].reshape(kept)).cast(F32))
        Prod => {
          // The product of all other elements: those before times those after.
          let rest = []
          for d in 0..<x.rank() {
            if !axes.contains(d) {
              rest.push(d)
            }
          }
          let perm = rest + axes
          let moved = x.transpose(perm~)
          let flat = moved.reshape(ys[0].shape + [-1])
          let before = flat.cumprod(axis=-1, exclusive=true)
          let after = flat.cumprod(axis=-1, exclusive=true, reverse=true)
          before
          .mul(after)
          .mul(dy.expand_dims(axis=-1))
          .reshape(moved.shape)
          .transpose(perm=@kernel.undo_permutation(perm))
        }
        All | Any => return None
      }
    }
    ArgMax(..) | ArgMin(..) => return None
    Cumsum(axis~, exclusive~, reverse~) =>
      dy.cumsum(axis~, exclusive~, reverse=!reverse)
    Softmax => {
      let y = ys[0]
      let d = dy.mul(y)
      d.sub(d.sum(axis=[-1], keep_dims=true).mul(y))
    }
    LogSoftmax => dy.sub(dy.sum(axis=[-1], keep_dims=true).mul(ys[0].exp()))
    Identity => dy
    Reshape(_) => dy.reshape(xs[0].shape)
    Transpose(perm) => dy.transpose(perm=@kernel.undo_permutation(perm))
    BroadcastTo(_) => dy.sum_to(xs[0].shape)
    Slice(begin~, size~) =>
      dy.pad(
        Array::makei(begin.length(), d => {
          (begin[d], xs[0].shape[d] - begin[d] - size[d])
        }),
      )
    Concat(axis~) => {
      let begin = Array::make(dy.rank(), 0)
      for j in 0..<i {
        begin[axis] += xs[j].shape[axis]
      }
      dy.slice(begin, xs[i].shape)
    }
    Pad(paddings, ..) => dy.slice(paddings.map(p => p.0), xs[0].shape)
    Tile(reps) => {
      // Give the repetitions their own dimensions, and sum over them.
      let split = []
      let axes = []
      for d, r in reps {
        axes.push(split.length())
        split.push(r)
        split.push(xs[0].shape[d])
      }
      if axes.is_empty() {
        dy
      } else {
        dy.reshape(split).sum(axis=axes).reshape(xs[0].shape)
      }
    }
    Reverse(axes~) => dy.reverse(axis=axes)
    Gather(axis~, batch_dims~) => {
      if i == 1 {
        return None
      }
      gather_gradient(xs[0], xs[1], dy, axis, batch_dims)
    }
    GatherNd =>
      if i == 1 {
        return None
      } else {
        scatter_nd(xs[1], dy, xs[0].shape)
      }
    ScatterNd(_) =>
      if i == 0 {
        return None
      } else {
        dy.gather_nd(xs[0]).broadcast_scalar_sum(xs[1].shape)
      }
    SparseToDense(_) =>
      match i {
        1 => {
          let ids = if xs[0].rank() == 1 {
            xs[0].expand_dims(axis=1)
          } else {
            xs[0]
          }
          dy.gather_nd(ids).broadcast_scalar_sum(xs[1].shape)
        }
        _ => raise unsupported()
      }
    UnsortedSegmentSum(..) => {
      if i == 1 {
        return None
      }
      // Dropped elements have negative ids and do not contribute.
      let ids = xs[1]
      let gathered = dy.gather(ids.maximum(0))
      let valid = ids
        .greater_equal(0)
        .cast(F32)
        .reshape(ids.shape + Array::make(gathered.rank() - ids.rank(), 1))
      gathered.mul(valid)
    }
    MatMul(transpose_a~, transpose_b~) => {
      let (a, b) = (xs[0], xs[1])
      let m = (p, q, ta, tb) => {
        run1(MatMul(transpose_a=ta, transpose_b=tb), [p, q])
      }
      let g = match (i, transpose_a, transpose_b) {
        (0, false, false) => m(dy, b, false, true)
        (0, false, true) => m(dy, b, false, false)
        (0, true, false) => m(b, dy, false, true)
        (0, true, true) => m(b, dy, true, true)
        (_, false, false) => m(a, dy, true, false)
        (_, false, true) => m(dy, a, true, false)
        (_, true, false) => m(a, dy, false, false)
        (_, true, true) => m(dy, a, true, true)
      }
      g.sum_to(xs[i].shape)
    }
    Conv(info) =>
      if i == 0 {
        run1(ConvBackpropInput(info), [dy, xs[1]])
      } else {
        run1(ConvBackpropFilter(info), [xs[0], dy])
      }
    ConvBackpropInput(info) =>
      if i == 0 {
        run1(Conv(info), [dy, xs[1]])
      } else {
        run1(ConvBackpropFilter(info), [dy, xs[0]])
      }
    ConvBackpropFilter(info) =>
      if i == 0 {
        run1(ConvBackpropInput(info), [xs[1], dy])
      } else {
        run1(Conv(info), [xs[0], dy])
      }
    DepthwiseConv(info) =>
      if i == 0 {
        run1(DepthwiseConvBackpropInput(info), [dy, xs[1]])
      } else {
        run1(DepthwiseConvBackpropFilter(info), [xs[0], dy])
      }
    DepthwiseConvBackpropInput(info) =>
      if i == 0 {
        run1(DepthwiseConv(info), [dy, xs[1]])
      } else {
        run1(DepthwiseConvBackpropFilter(info), [dy, xs[0]])
      }
    DepthwiseConvBackpropFilter(info) =>
      if i == 0 {
        run1(DepthwiseConvBackpropInput(info), [xs[1], dy])
      } else {
        run1(DepthwiseConv(info), [xs[0], dy])
      }
    MaxPool(info) => run1(MaxPoolGrad(info), [dy, xs[0]])
    AvgPool(info) => run1(AvgPoolGrad(info), [dy])
    Dilation2D(info) =>
      if i == 0 {
        run1(Dilation2DBackpropInput(info), [xs[0], xs[1], dy])
      } else {
        run1(Dilation2DBackpropFilter(info), [xs[0], xs[1], dy])
      }
    BatchNorm(epsilon~) => {
      let (x, mean, variance, scale) = (xs[0], xs[1], xs[2], xs[4])
      let inv_std = variance.add(epsilon).rsqrt()
      match i {
        0 => dy.mul(inv_std).mul(scale)
        1 => dy.mul(inv_std).mul(scale).neg().sum_to(mean.shape)
        2 =>
          x
          .sub(mean)
          .mul(dy)
          .mul(scale)
          .mul(inv_std.mul(inv_std).mul(inv_std).mul(-0.5))
          .sum_to(variance.shape)
        3 => dy.sum_to(xs[3].shape)
        _ => x.sub(mean).mul(inv_std).mul(dy).sum_to(scale.shape)
      }
    }
    LRN(depth_radius~, bias~, alpha~, beta~) =>
      run1(LRNGrad(depth_radius~, bias~, alpha~, beta~), [xs[0], ys[0], dy])
    Resize(mode, align_corners~, half_pixel_centers~, ..) =>
      run1(ResizeGrad(mode, align_corners~, half_pixel_centers~), [dy, xs[0]])
    _ => raise unsupported()
  }
  Some(r)
}

///|
/// Gradient of a value that was repeated because its updates are a scalar.
fn Tensor::broadcast_scalar_sum(
  self : Tensor,
  shape : Array[Int32],
) -> Tensor raise TfError {
  if size_of(shape) == 1 && self.size() != 1 {
    self.sum().reshape(shape)
  } else {
    self.reshape(shape)
  }
}

///|
fn gather_gradient(
  x : Tensor,
  indices : Tensor,
  dy : Tensor,
  axis : Int32,
  batch_dims : Int32,
) -> Tensor raise TfError {
  let batch = size_of(x.shape[:batch_dims].to_owned())
  let outer = size_of(x.shape[batch_dims:axis].to_owned())
  let inner = size_of(x.shape[axis + 1:].to_owned())
  let n = x.shape[axis]
  let count = if batch == 0 { 0 } else { indices.size() / batch }
  // Give every batch its own range of segments, then sum all of them at once.
  let offsets = range(0, batch.to_double(), dtype=I32)
    .mul(n)
    .reshape([batch, 1])
  let ids = indices.reshape([batch, count]).cast(I32).add(offsets)
  dy
  .reshape([batch, outer, count, inner])
  .transpose(perm=[0, 2, 1, 3])
  .reshape([batch * count, outer, inner])
  .unsorted_segment_sum(ids.reshape([batch * count]), batch * n)
  .reshape([batch, n, outer, inner])
  .transpose(perm=[0, 2, 1, 3])
  .reshape(x.shape)
}

///|
fn unary_gradient(
  op : @kernel.UnaryOp,
  x : Tensor,
  y : Tensor,
  dy : Tensor,
) -> Tensor? raise TfError {
  let r = match op {
    Abs => dy.mul(x.cast(F32).step(alpha=-1))
    Acos => dy.div(scalar(1).sub(x.square()).sqrt()).neg()
    Acosh => dy.div(x.square().sub(1.0).sqrt())
    Asin => dy.div(scalar(1).sub(x.square()).sqrt())
    Asinh => dy.div(x.square().add(1.0).sqrt())
    Atan => dy.div(x.square().add(1.0))
    Atanh => dy.div(scalar(1).sub(x.square()))
    Ceil
    | Floor
    | Round
    | Sign
    | Step(_)
    | IsFinite
    | IsInf
    | IsNaN
    | LogicalNot => return None
    Cos => dy.mul(x.sin()).neg()
    Cosh => dy.mul(x.sinh())
    Elu => run1(Binary(EluGrad), [dy, y])
    Erf => dy.mul(x.square().neg().exp().mul(2.0 / @math.PI.sqrt()))
    Exp => dy.mul(y)
    Expm1 => dy.mul(x.exp())
    Log => dy.div(x)
    Log1p => dy.div(x.add(1.0))
    Neg => dy.neg()
    Reciprocal => dy.div(x.square()).neg()
    Relu => dy.mul(x.cast(F32).step())
    Relu6 => dy.mul(x.cast(F32).step()).mul(x.less_equal(6.0).cast(F32))
    Rsqrt => dy.div(x.pow(1.5).mul(-2.0))
    Selu =>
      x
      .greater(0.0)
      .where_(
        dy.mul(@kernel.SELU_SCALE),
        dy.mul(@kernel.SELU_SCALE_ALPHA).mul(x.exp()),
      )
    Sigmoid => dy.mul(y.mul(scalar(1).sub(y)))
    Sin => dy.mul(x.cos())
    Sinh => dy.mul(x.cosh())
    Softplus => dy.mul(x.sigmoid())
    Sqrt => dy.div(y.mul(2.0))
    Square => dy.mul(x.cast(F32).mul(2.0))
    Tan => dy.div(x.cos().square())
    Tanh => dy.mul(scalar(1).sub(y.square()))
    LeakyRelu(alpha) => x.greater(0.0).where_(dy, dy.mul(alpha))
    ClipByValue(lo, hi) =>
      dy.mul(x.greater_equal(lo).logical_and(x.less_equal(hi)).cast(F32))
  }
  Some(r)
}

///|
fn binary_gradient(
  op : @kernel.BinaryOp,
  a : Tensor,
  b : Tensor,
  y : Tensor,
  dy : Tensor,
  i : Int32,
) -> Tensor? raise TfError {
  let first = i == 0
  let r = match op {
    Add => dy
    Sub => if first { dy } else { dy.neg() }
    Mul => dy.mul((if first { b } else { a }).cast(F32))
    // tfjs differentiates the integer division like the real one.
    RealDiv | FloorDiv => {
      let b = b.cast(F32)
      if first {
        dy.div(b)
      } else {
        dy.mul(a.cast(F32)).div(b.square()).neg()
      }
    }
    Mod => if first { dy } else { dy.mul(a.div(b).floor()).neg() }
    Pow => {
      let e = b.cast(F32)
      if first {
        dy.mul(e.mul(a.cast(F32).pow(e.sub(1.0))))
      } else {
        // log is only defined for positive bases; use 0 for the others.
        let base = a.cast(F32)
        let log = base.greater(0.0).where_(base.log(), zeros(base.shape))
        dy.mul(y.mul(log))
      }
    }
    Maximum =>
      dy.mul((if first { a.greater_equal(b) } else { a.less(b) }).cast(F32))
    Minimum =>
      dy.mul((if first { a.less_equal(b) } else { a.greater(b) }).cast(F32))
    SquaredDifference =>
      dy.mul((if first { a.sub(b) } else { b.sub(a) }).mul(2.0))
    Atan2 => {
      let d = a.square().add(b.square())
      if first {
        dy.mul(b.div(d))
      } else {
        dy.mul(a.div(d)).neg()
      }
    }
    Prelu => {
      let mask = a.greater(0.0)
      if first {
        mask.where_(dy, dy.mul(b))
      } else {
        mask.where_(zeros(dy.shape), dy.mul(a))
      }
    }
    EluGrad =>
      raise Unsupported(
        "Cannot compute gradient: gradient function not found for EluGrad.",
      )
    Equal
    | NotEqual
    | Less
    | LessEqual
    | Greater
    | GreaterEqual
    | LogicalAnd
    | LogicalOr
    | BitwiseAnd => return None
  }
  Some(r.sum_to(if first { a.shape } else { b.shape }))
}
