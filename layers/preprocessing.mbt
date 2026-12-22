// Layers that prepare data, so that a model can take it as it is.

///|
fn interpolation_json(interpolation : @tf.Interpolation) -> Json {
  match interpolation {
    Bilinear => "bilinear"
    Nearest => "nearest"
  }
}

///|
fn Config::interpolation(
  self : Config,
  default : String,
) -> @tf.Interpolation raise @tf.TfError {
  match self.string("interpolation", default~) {
    "bilinear" => Bilinear
    "nearest" => Nearest
    other => raise Unsupported("\{self.kind}: interpolation \{other}")
  }
}

///|
fn resize(
  x : @tf.Tensor,
  size : (Int32, Int32),
  interpolation : @tf.Interpolation,
  align_corners : Bool,
) -> @tf.Tensor raise @tf.TfError {
  match interpolation {
    Bilinear => x.resize_bilinear(size, align_corners~)
    Nearest => x.resize_nearest_neighbor(size, align_corners~)
  }
}

///|
/// The shape of images after their height and width changed. Images may be in a batch.
fn image_shape(
  shape : Array[Int32],
  height : Int32?,
  width : Int32?,
) -> Array[Int32] raise @tf.TfError {
  let n = shape.length()
  guard n is (3 | 4) else {
    raise ShapeMismatch(
      "expected an image or a batch of images, but got the shape \{show_shape(shape)}",
    )
  }
  let r = shape.copy()
  if height is Some(h) {
    r[n - 3] = h
  }
  if width is Some(w) {
    r[n - 2] = w
  }
  r
}

///|
/// Resizes images. As in tfjs, the corners of the pictures before and after are at the same
/// place unless `align_corners` is false.
pub fn resizing(
  height : Int32,
  width : Int32,
  interpolation~ : @tf.Interpolation = Bilinear,
  align_corners~ : Bool = true,
) -> Layer {
  Layer::new(
    "resizing",
    (_, shapes) => image_shape(shapes[0], Some(height), Some(width)),
    (_, xs, _) => resize(xs[0], (height, width), interpolation, align_corners),
  ).saved_as("Resizing", () => {
    "height": height,
    "width": width,
    "interpolation": interpolation_json(interpolation),
    "crop_to_aspect_ratio": !align_corners,
  })
}

///|
/// Cuts out the center of images. Images that are too small are resized instead.
pub fn center_crop(height : Int32, width : Int32) -> Layer {
  Layer::new(
    "center_crop",
    (_, shapes) => image_shape(shapes[0], Some(height), Some(width)),
    (_, xs, _) => {
      let x = xs[0]
      let n = x.rank()
      let (h, w) = (x.shape[n - 3], x.shape[n - 2])
      if h < height || w < width {
        return x.resize_bilinear((height, width)).cast(x.dtype)
      }
      let (top, left) = ((h - height) / 2, (w - width) / 2)
      x
      .narrow(n - 3, start=top, end=top + height)
      .narrow(n - 2, start=left, end=left + width)
    },
  ).saved_as("CenterCrop", () => { "height": height, "width": width })
}

///|
fn random_size(
  kind : String,
  class_name : String,
  factor : (Double, Double),
  interpolation : @tf.Interpolation,
  seed : Int32?,
  vertical : Bool,
) -> Layer raise @tf.TfError {
  let (lower, upper) = factor
  guard lower >= -1 && upper >= lower else {
    raise InvalidArgument(
      "factor must have values larger than -1, and the first must not be larger than the second. Got: (\{lower}, \{upper})",
    )
  }
  let mut next = seed
  Layer::new(
    kind,
    (_, shapes) => {
      if vertical {
        image_shape(shapes[0], Some(-1), None)
      } else {
        image_shape(shapes[0], None, Some(-1))
      }
    },
    (_, xs, training) => {
      let x = xs[0]
      if !training {
        return x
      }
      let n = x.rank()
      let (h, w) = (x.shape[n - 3], x.shape[n - 2])
      // The random number is needed right now, so a GPU must not compute it.
      let scale = @tf.random_uniform(
          [1],
          min=1.0 + lower,
          max=1.0 + upper,
          seed?=next,
        ).data()[0]
      next = next.map(s => s + 1)
      let scaled = (n : Int32) => {
        Int32::max((n.to_double() * scale + 0.5).floor().to_int(), 1)
      }
      let size = if vertical { (scaled(h), w) } else { (h, scaled(w)) }
      resize(x, size, interpolation, false)
    },
  ).saved_as(class_name, () => {
    "factor": [lower, upper],
    "interpolation": interpolation_json(interpolation),
    "seed": seed_json(seed),
  })
}

///|
/// The range of a random factor. A single number stands for both directions.
fn Config::factor(self : Config) -> (Double, Double) raise @tf.TfError {
  match self.get("factor") {
    Some(Number(x, ..)) => (-x, x)
    Some(Array([Number(a, ..), Number(b, ..)])) => (a, b)
    _ => raise self.wrong("factor", "a number or two of them")
  }
}

///|
/// Changes the height of images by a random factor while training. With
/// `factor=(-0.2, 0.3)`, images get between 20% smaller and 30% larger.
pub fn random_height(
  factor : (Double, Double),
  interpolation~ : @tf.Interpolation = Bilinear,
  seed? : Int32,
) -> Layer raise @tf.TfError {
  random_size(
    "random_height", "RandomHeight", factor, interpolation, seed, true,
  )
}

///|
/// Changes the width of images by a random factor while training, see `random_height`.
pub fn random_width(
  factor : (Double, Double),
  interpolation~ : @tf.Interpolation = Bilinear,
  seed? : Int32,
) -> Layer raise @tf.TfError {
  random_size("random_width", "RandomWidth", factor, interpolation, seed, false)
}

///|
/// What `category_encoding` makes out of categories.
pub(all) enum Encoding {
  /// One vector for each category
  OneHot
  /// One vector for each sample, with 1 for all categories in it
  MultiHot
  /// How often each category is in the sample
  Count
}

///|
/// Encodes integers from 0 to `num_tokens - 1` as vectors of this size. The input has the
/// shape `[batch]` or `[batch, categories]`; for `OneHot`, it is `[batch]` or `[batch, 1]`.
///
/// With `Count`, a second input can give a weight for every category.
pub fn category_encoding(
  num_tokens : Int32,
  output_mode~ : Encoding = MultiHot,
) -> Layer {
  Layer::new(
    "category_encoding",
    (_, shapes) => {
      match (shapes[0], output_mode) {
        ([n], OneHot) | ([n, 1], OneHot) => [n, num_tokens]
        (shape, OneHot) =>
          raise ShapeMismatch(
            "one-hot encoding needs one category for each sample, but got the shape \{show_shape(shape)}",
          )
        ([_], _) => [num_tokens]
        ([n, _], _) => [n, num_tokens]
        (shape, _) =>
          raise ShapeMismatch(
            "When output_mode is not int, maximum output rank is 2. Received input shape \{show_shape(shape)}",
          )
      }
    },
    (_, xs, _) => {
      let x = xs[0].cast(I32)
      guard x.data().all(i => i >= 0 && i < num_tokens.to_double()) else {
        raise InvalidArgument(
          "Input values must be between 0 <= values < num_tokens with num_tokens=\{num_tokens}",
        )
      }
      let (x, binary) = match output_mode {
        OneHot => (x.reshape([x.size(), 1]), true)
        MultiHot => (x, true)
        Count => (x, false)
      }
      guard xs.length() == 1 || output_mode is Count else {
        raise InvalidArgument("weights are only used when output_mode is Count")
      }
      x.bincount(num_tokens, weights?=xs.get(1), binary_output=binary)
    },
  )
  .saved_as("CategoryEncoding", () => {
    "num_tokens": num_tokens,
    "output_mode": match output_mode {
      OneHot => "one_hot"
      MultiHot => "multi_hot"
      Count => "count"
    },
  })
  .with_arguments(n => (if n > 1 { ["count_weights"] } else { [] }, Map([])))
}
