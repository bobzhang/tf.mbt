///|
#external
priv type Audio

///|
extern "js" fn start_audio(
  fft_size : Int32,
  smoothing : Double,
  sample_rate : Double,
  device_id : String,
) -> @js_async.Promise[Audio] =
  #|async (fftSize, smoothing, sampleRate, deviceId) => {
  #|  if (!globalThis.navigator?.mediaDevices) throw new Error('there is no access to microphones');
  #|  const audio = deviceId ? { deviceId } : true;
  #|  const stream = await navigator.mediaDevices.getUserMedia({ audio, video: false });
  #|  const stop = () => stream.getTracks().forEach((track) => track.stop());
  #|  try {
  #|    const context = new AudioContext(sampleRate ? { sampleRate } : {});
  #|    const analyser = context.createAnalyser();
  #|    analyser.fftSize = 2 * fftSize;
  #|    analyser.smoothingTimeConstant = smoothing;
  #|    context.createMediaStreamSource(stream).connect(analyser);
  #|    if (context.state === 'suspended') await context.resume();
  #|    return { context, analyser, stop, fftSize };
  #|  } catch (e) {
  #|    stop();
  #|    throw e;
  #|  }
  #|}

///|
/// Returns the spectrum of each frame, then the samples of each.
extern "js" fn Audio::record(
  self : Audio,
  frames : Int32,
  columns : Int32,
  spectrogram : Bool,
  waveform : Bool,
) -> @js_async.Promise[FixedArray[Double]] =
  #|({ context, analyser, fftSize }, frames, columns, spectrogram, waveform) => new Promise((resolve) => {
  #|  const r = new Float64Array((spectrogram ? frames * columns : 0) + (waveform ? frames * fftSize : 0));
  #|  const data = new Float32Array(fftSize);
  #|  let frame = 0;
  #|  const step = () => {
  #|    if (spectrogram) {
  #|      analyser.getFloatFrequencyData(data);
  #|      r.set(data.subarray(0, columns), frame * columns);
  #|    }
  #|    if (waveform) {
  #|      analyser.getFloatTimeDomainData(data);
  #|      r.set(data, (spectrogram ? frames * columns : 0) + frame * fftSize);
  #|    }
  #|    if (++frame === frames) {
  #|      clearInterval(timer);
  #|      resolve(Array.from(r));
  #|    }
  #|  };
  #|  const timer = setInterval(step, fftSize / context.sampleRate * 1000);
  #|})

///|
extern "js" fn Audio::sample_rate(self : Audio) -> Double =
  #|(audio) => audio.context.sampleRate

///|
extern "js" fn Audio::stop(self : Audio) -> Unit =
  #|(audio) => {
  #|  audio.analyser.disconnect();
  #|  audio.context.close();
  #|  audio.stop();
  #|}

///|
/// Some seconds of sound.
pub struct Sound {
  /// The loudness of frequencies in decibels, with the shape `[frames, frequencies, 1]`.
  /// It is negative infinity for what is silent.
  spectrogram : @tf.Tensor?
  /// The samples between -1 and 1, with the shape `[samples, 1]`.
  waveform : @tf.Tensor?
}

///|
pub impl @tf.TensorContainer for Sound with fn tensors(self) {
  @tf.TensorContainer::tensors((self.spectrogram, self.waveform))
}

///|
/// Sound from a microphone.
pub struct Microphone {
  priv audio : Audio
  /// Samples per second
  sample_rate : Double
  priv fft_size : Int32
  priv frames : Int32
  priv columns : Int32
  priv spectrogram : Bool
  priv waveform : Bool
  priv mut open : Bool
}

///|
/// Starts a microphone. The browser asks the user for permission, and may only allow sound
/// after the user did something on the page, like clicking.
///
/// - `sample_rate`: samples per second. The default is that of the device.
/// - `fft_size`: the number of samples in a frame, and of frequencies in its spectrum. It
///   must be a power of 2 between 16 and 16384.
/// - `columns`: how many of the frequencies to keep, starting with the lowest
/// - `frames`: how many frames each recording has
/// - `smoothing`: how much the previous frame affects a spectrum, from 0 to 1
pub async fn microphone(
  sample_rate~ : Double = 0,
  fft_size~ : Int32 = 1024,
  columns? : Int32,
  frames~ : Int32 = 43,
  smoothing~ : Double = 0,
  device_id~ : String = "",
  spectrogram~ : Bool = true,
  waveform~ : Bool = false,
) -> Microphone {
  guard fft_size >= 16 && fft_size <= 16384 && fft_size.popcnt() == 1 else {
    raise @tf.TfError::InvalidArgument(
      "Invalid fft_size: it must be a power of 2 between 16 and 16384, but got \{fft_size}",
    )
  }
  guard spectrogram || waveform else {
    raise @tf.TfError::InvalidArgument(
      "Both spectrogram and waveform are false. At least one type of data should be returned.",
    )
  }
  let columns = columns.unwrap_or(fft_size)
  guard columns > 0 && columns <= fft_size && frames > 0 else {
    raise @tf.TfError::InvalidArgument(
      "there have to be frames, and between 1 and \{fft_size} columns",
    )
  }
  let audio = start_audio(fft_size, smoothing, sample_rate, device_id).wait()
  {
    audio,
    sample_rate: audio.sample_rate(),
    fft_size,
    frames,
    columns,
    spectrogram,
    waveform,
    open: true,
  }
}

///|
/// Records `frames` frames, which takes some time.
pub async fn Microphone::capture(self : Microphone) -> Sound {
  guard self.open else {
    raise @tf.TfError::InvalidArgument("the microphone was stopped")
  }
  let data = self.audio
    .record(self.frames, self.columns, self.spectrogram, self.waveform)
    .wait()
  let n = if self.spectrogram { self.frames * self.columns } else { 0 }
  let part = (start : Int32, length : Int32) => {
    Array::makei(length, i => data[start + i])
  }
  {
    spectrogram: if self.spectrogram {
      Some(@tf.tensor(part(0, n), shape=[self.frames, self.columns, 1]))
    } else {
      None
    },
    waveform: if self.waveform {
      let samples = self.frames * self.fft_size
      Some(@tf.tensor(part(n, samples), shape=[samples, 1]))
    } else {
      None
    },
  }
}

///|
/// One recording after the other, until the microphone is stopped.
pub fn Microphone::sounds(self : Microphone) -> @data.Dataset[Sound] {
  @data.generator(() => {
    () => if self.open { Some(self.capture()) } else { None }
  })
}

///|
/// Turns off the microphone.
pub fn Microphone::stop(self : Microphone) -> Unit {
  if self.open {
    self.open = false
    self.audio.stop()
  }
}
