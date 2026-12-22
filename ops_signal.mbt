// Fourier transforms and windowing. All of them work on the last axis.

///|
/// Discrete Fourier transform of a complex tensor.
pub fn Tensor::fft(self : Tensor) -> Tensor raise TfError {
  tidy(() => run1(FFT(inverse=false), [self.cast(Complex64)]))
}

///|
/// Inverse discrete Fourier transform of a complex tensor.
pub fn Tensor::ifft(self : Tensor) -> Tensor raise TfError {
  tidy(() => run1(FFT(inverse=true), [self.cast(Complex64)]))
}

///|
/// Fourier transform of a real signal, without the redundant negative frequencies.
/// The signal is cropped or padded with zeros to `fft_length`.
pub fn Tensor::rfft(self : Tensor, fft_length? : Int32) -> Tensor raise TfError {
  tidy(() => {
    guard self.dtype == F32 && self.rank() > 0 else {
      raise TfError::InvalidArgument(
        "The dtype for rfft() must be real value but got \{self.dtype.name()}",
      )
    }
    let last = self.rank() - 1
    let n = fft_length.unwrap_or(self.shape[last])
    let x = if n < self.shape[last] {
      self.narrow(last, start=0, end=n)
    } else {
      let paddings = Array::make(self.rank(), (0, 0))
      paddings[last] = (0, n - self.shape[last])
      self.pad(paddings)
    }
    complex(x, zeros(x.shape)).fft().narrow(last, start=0, end=n / 2 + 1)
  })
}

///|
/// Inverse of `rfft` for signals of even length.
pub fn Tensor::irfft(self : Tensor) -> Tensor raise TfError {
  tidy(() => {
    let last = self.rank() - 1
    let n = self.shape[last]
    let x = if n <= 2 {
      self
    } else {
      // Restore the negative frequencies, which are complex conjugates.
      let mirror = (part : Tensor) => {
        part.narrow(last, start=1, end=n - 1).reverse(axis=[last])
      }
      let (re, im) = (self.real(), self.imag())
      complex(
        concat([re, mirror(re)], axis=last),
        concat([im, mirror(im).neg()], axis=last),
      )
    }
    x.ifft().real()
  })
}

///|
fn cosine_window(n : Int32, a : Double, b : Double) -> Tensor raise TfError {
  let even = 1 - n % 2
  let period = (n + even - 1).to_double()
  make(
    Array::makei(n, i => {
      a - b * @math.cos(2.0 * @math.PI * i.to_double() / period)
    }),
    [n],
    F32,
  )
}

///|
pub fn hann_window(length : Int32) -> Tensor raise TfError {
  tidy(() => cosine_window(length, 0.5, 0.5))
}

///|
pub fn hamming_window(length : Int32) -> Tensor raise TfError {
  tidy(() => cosine_window(length, 0.54, 0.46))
}

///|
/// Cuts a signal into overlapping frames. With `pad_end`, frames that extend past the
/// end are filled up with `pad_value` instead of being dropped.
pub fn Tensor::frame(
  self : Tensor,
  frame_length : Int32,
  frame_step : Int32,
  pad_end~ : Bool = false,
  pad_value~ : Double = 0,
) -> Tensor raise TfError {
  tidy(() => {
    guard self.rank() == 1 && frame_length > 0 && frame_step > 0 else {
      raise TfError::InvalidArgument(
        "frame() expects a vector and positive sizes",
      )
    }
    let n = self.size()
    let frames = if pad_end {
      (n + frame_step - 1) / frame_step
    } else {
      Int32::max(0, (n - frame_length) / frame_step + 1)
    }
    let frames = if !pad_end && n < frame_length { 0 } else { frames }
    let end = if frames == 0 {
      0
    } else {
      (frames - 1) * frame_step + frame_length
    }
    let x = self.pad([(0, Int32::max(0, end - n))], value=pad_value)
    let ids = Array::makei(frames * frame_length, i => {
      (i / frame_length * frame_step + i % frame_length).to_double()
    })
    x.gather(make(ids, [frames, frame_length], I32))
  })
}

///|
/// Short-time Fourier transform: the `rfft` of overlapping, windowed frames.
/// `fft_length` defaults to the next power of two.
pub fn Tensor::stft(
  self : Tensor,
  frame_length : Int32,
  frame_step : Int32,
  fft_length? : Int32,
  window~ : (Int32) -> Tensor raise TfError = hann_window,
) -> Tensor raise TfError {
  tidy(() => {
    let fft_length = match fft_length {
      Some(n) => n
      None => {
        let mut n = 1
        while n < frame_length {
          n *= 2
        }
        n
      }
    }
    self
    .frame(frame_length, frame_step)
    .mul(window(frame_length))
    .rfft(fft_length~)
  })
}
