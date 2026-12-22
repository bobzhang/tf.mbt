// Operations on images `[batch, height, width, channels]`. Those that keep the batch
// size also accept a single image without the batch dimension.

///|
fn resize_images(
  images : Tensor,
  size : (Int32, Int32),
  mode : Interpolation,
  align_corners : Bool,
  half_pixel_centers : Bool,
) -> Tensor raise TfError {
  guard !(align_corners && half_pixel_centers) else {
    raise InvalidArgument(
      "Error in resize: If half_pixel_centers is true, align_corners must be false.",
    )
  }
  batched(images, 4, "resize", x => {
    run1(Resize(mode, size~, align_corners~, half_pixel_centers~), [x])
  })
}

///|
/// Resizes images to `(height, width)` with bilinear interpolation.
pub fn Tensor::resize_bilinear(
  self : Tensor,
  size : (Int32, Int32),
  align_corners~ : Bool = false,
  half_pixel_centers~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    resize_images(
      self.to_float(),
      size,
      Bilinear,
      align_corners,
      half_pixel_centers,
    )
  })
}

///|
/// Resizes images to `(height, width)` by picking the nearest pixel.
pub fn Tensor::resize_nearest_neighbor(
  self : Tensor,
  size : (Int32, Int32),
  align_corners~ : Bool = false,
  half_pixel_centers~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    resize_images(self, size, Nearest, align_corners, half_pixel_centers)
  })
}

///|
/// Cuts out boxes `[y1, x1, y2, x2]` in relative coordinates and resizes them.
/// `box_indices` tells which image each box belongs to.
pub fn Tensor::crop_and_resize(
  self : Tensor,
  boxes : Tensor,
  box_indices : Tensor,
  size : (Int32, Int32),
  interpolation~ : Interpolation = Bilinear,
  extrapolation_value~ : Double = 0,
) -> Tensor raise TfError {
  tidy(() => {
    let n = box_indices.size()
    guard self.rank() == 4 &&
      boxes.shape == [n, 4] &&
      box_indices.rank() == 1 &&
      size.0 >= 1 &&
      size.1 >= 1 else {
      raise TfError::ShapeMismatch(
        "Error in crop_and_resize: got image \{show_shape(self.shape)}, boxes \{show_shape(boxes.shape)} and box indices \{show_shape(box_indices.shape)}",
      )
    }
    run1(CropAndResize(interpolation, size~, extrapolation_value~), [
      self.to_float(),
      boxes.to_float(),
      box_indices.cast(I32),
    ])
  })
}

///|
/// Mirrors every image horizontally.
pub fn Tensor::flip_left_right(self : Tensor) -> Tensor raise TfError {
  tidy(() => batched(self, 4, "flip_left_right", x => x.reverse(axis=[2])))
}

///|
/// Rotates images around `center` (in relative coordinates `(x, y)`). Uncovered
/// pixels become black, or `fill` with one value per color; alpha is always opaque.
pub fn Tensor::rotate_with_offset(
  self : Tensor,
  radians : Double,
  fill~ : Array[Double] = [0],
  center~ : (Double, Double) = (0.5, 0.5),
) -> Tensor raise TfError {
  tidy(() => {
    batched(self, 4, "rotate_with_offset", x => {
      let fill = Array::makei(x.shape[3], c => {
        if fill is [v] {
          v
        } else if c == 3 {
          255.0
        } else {
          fill[c]
        }
      })
      run1(RotateWithOffset(radians~, fill~, center~), [x])
    })
  })
}

///|
/// Applies projective transforms, given as rows `[a0, a1, a2, b0, b1, b2, c0, c1]`
/// that map output to input coordinates; one for all images or one for each.
pub fn Tensor::transform(
  self : Tensor,
  transforms : Tensor,
  interpolation~ : Interpolation = Nearest,
  fill_mode~ : FillMode = Constant,
  fill_value~ : Double = 0,
  size? : (Int32, Int32),
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 4 &&
      transforms.rank() == 2 &&
      transforms.shape[1] == 8 &&
      (transforms.shape[0] == 1 || transforms.shape[0] == self.shape[0]) else {
      raise TfError::ShapeMismatch(
        "Error in transform: Input transform should be batch x 8 or 1 x 8, but got \{show_shape(transforms.shape)}",
      )
    }
    let size = size.unwrap_or((self.shape[1], self.shape[2]))
    run1(Transform(interpolation, fill_mode~, fill_value~, size~), [
      self, transforms,
    ])
  })
}

///|
fn nms(
  boxes : Tensor,
  scores : Tensor,
  max_output_size : Int32,
  iou_threshold : Double,
  score_threshold : Double,
  soft_nms_sigma : Double,
  pad : Bool,
) -> Array[Tensor] raise TfError {
  guard scores.rank() == 1 && boxes.shape == [scores.size(), 4] else {
    raise ShapeMismatch(
      "boxes must have shape [\{scores.size()}, 4], but got \{show_shape(boxes.shape)}",
    )
  }
  guard iou_threshold >= 0 &&
    iou_threshold <= 1 &&
    soft_nms_sigma >= 0 &&
    soft_nms_sigma <= 1 else {
    raise InvalidArgument(
      "iou_threshold and soft_nms_sigma must be in [0, 1], but were \{iou_threshold} and \{soft_nms_sigma}",
    )
  }
  let max_output_size = if pad {
    max_output_size
  } else {
    Int32::min(max_output_size, scores.size())
  }
  run(
    NonMaxSuppression(
      max_output_size~,
      iou_threshold~,
      score_threshold~,
      soft_nms_sigma~,
      pad~,
    ),
    [boxes.to_float(), scores.to_float()],
  )
}

///|
/// Picks the boxes with the highest scores, skipping those that overlap too much with
/// a better one. Returns their indices.
pub fn non_max_suppression(
  boxes : Tensor,
  scores : Tensor,
  max_output_size : Int32,
  iou_threshold~ : Double = 0.5,
  score_threshold~ : Double = -1.0 / 0.0,
) -> Tensor raise TfError {
  tidy(() => {
    nms(
      boxes, scores, max_output_size, iou_threshold, score_threshold, 0, false,
    )[0]
  })
}

///|
/// Like `non_max_suppression`, but also returns the scores of the selected boxes. With
/// a positive `soft_nms_sigma`, boxes that overlap a better one by less than the
/// threshold have their scores lowered (soft non-maximum suppression).
pub fn non_max_suppression_with_score(
  boxes : Tensor,
  scores : Tensor,
  max_output_size : Int32,
  iou_threshold~ : Double = 0.5,
  score_threshold~ : Double = -1.0 / 0.0,
  soft_nms_sigma~ : Double = 0,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let r = nms(
      boxes, scores, max_output_size, iou_threshold, score_threshold, soft_nms_sigma,
      false,
    )
    (r[0], r[1])
  })
}

///|
/// Like `non_max_suppression`, but pads the indices with zeros up to
/// `max_output_size`. Also returns how many of them are valid.
pub fn non_max_suppression_padded(
  boxes : Tensor,
  scores : Tensor,
  max_output_size : Int32,
  iou_threshold~ : Double = 0.5,
  score_threshold~ : Double = -1.0 / 0.0,
) -> (Tensor, Tensor) raise TfError {
  tidy(() => {
    let r = nms(
      boxes, scores, max_output_size, iou_threshold, score_threshold, 0, true,
    )
    (r[0], r[2])
  })
}

///|
/// Repeats a single gray channel for red, green and blue.
pub fn Tensor::grayscale_to_rgb(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    let rank = self.rank()
    guard rank >= 2 && self.shape[rank - 1] == 1 else {
      raise TfError::ShapeMismatch(
        "Error in grayscale_to_rgb: last dimension of a grayscale image should be size 1, but got shape \{show_shape(self.shape)}.",
      )
    }
    self.broadcast_to(self.shape[:rank - 1].to_owned() + [3])
  })
}

///|
/// The perceived brightness of RGB pixels.
pub fn Tensor::rgb_to_grayscale(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    let rank = self.rank()
    guard rank >= 2 && self.shape[rank - 1] == 3 else {
      raise TfError::ShapeMismatch(
        "Error in rgb_to_grayscale: last dimension of an RGB image should be size 3, but got shape \{show_shape(self.shape)}.",
      )
    }
    self
    .to_float()
    .mul(tensor([0.2989, 0.5870, 0.1140]))
    .sum(axis=[-1], keep_dims=true)
    .cast(self.dtype)
  })
}

///|
/// Turns an image into black (0) and white (255). `value` is relative to 255; without
/// it, Otsu's method picks the threshold that separates the pixels best.
pub fn Tensor::threshold(
  self : Tensor,
  value? : Double,
  inverted~ : Bool = false,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 3 && (self.shape[2] == 1 || self.shape[2] == 3) else {
      raise TfError::ShapeMismatch(
        "Error in threshold: image must be [height, width, 1 or 3], but got \{show_shape(self.shape)}.",
      )
    }
    let gray = if self.shape[2] == 3 {
      self.to_float().rgb_to_grayscale()
    } else {
      self
    }
    let threshold = match value {
      Some(v) => v * 255.0
      None => otsu(gray.round().cast(I32).flatten().bincount(256).data())
    }
    let on = if inverted {
      gray.less_equal(threshold)
    } else {
      gray.greater(threshold)
    }
    on.cast(I32).mul(255)
  })
}

///|
/// The threshold maximizing the variance between the two classes of a histogram.
fn otsu(histogram : Array[Double]) -> Double {
  let mut total = 0.0
  let mut weighted = 0.0
  for i, n in histogram {
    total += n
    weighted += i.to_double() * n
  }
  let mut best = -1.0
  let mut best_variance = 0.0
  let mut below = 0.0
  let mut below_weighted = 0.0
  for i in 0..<(histogram.length() - 1) {
    below += histogram[i]
    below_weighted += i.to_double() * histogram[i]
    let above = total - below
    if below == 0 || above == 0 {
      continue
    }
    let d = below_weighted / below - (weighted - below_weighted) / above
    let variance = below / total * (above / total) * d * d
    if variance > best_variance {
      best_variance = variance
      best = i.to_double()
    }
  }
  best
}
