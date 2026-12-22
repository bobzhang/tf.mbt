///|
/// Which camera to prefer on a phone.
pub(all) enum Facing {
  /// The one towards the user
  User
  /// The one on the back
  Environment
}

///|
#external
priv type Video

///|
extern "js" fn start_video(
  id : String,
  width : Int32,
  height : Int32,
  facing : String,
  device_id : String,
) -> @js_async.Promise[Video] =
  #|async (id, width, height, facing, deviceId) => {
  #|  if (!globalThis.navigator?.mediaDevices) throw new Error('there is no access to cameras');
  #|  let video;
  #|  if (id) {
  #|    video = document.getElementById(id);
  #|  } else {
  #|    video = document.createElement('video');
  #|    video.width = width;
  #|    video.height = height;
  #|  }
  #|  video.muted = true;
  #|  video.playsInline = true;
  #|  const constraints = { facingMode: facing };
  #|  if (deviceId) constraints.deviceId = deviceId;
  #|  if (video.width) constraints.width = video.width;
  #|  if (video.height) constraints.height = video.height;
  #|  const stream = await navigator.mediaDevices.getUserMedia({ video: constraints });
  #|  try {
  #|    video.srcObject = stream;
  #|    // From here on there is a picture.
  #|    if (video.readyState < 2) {
  #|      await new Promise((resolve, reject) => {
  #|        video.addEventListener('loadeddata', resolve, { once: true });
  #|        video.addEventListener('error', () => reject(new Error('cannot show the video')), { once: true });
  #|        video.play().catch(reject);
  #|      });
  #|    } else {
  #|      await video.play();
  #|    }
  #|  } catch (e) {
  #|    stream.getTracks().forEach((track) => track.stop());
  #|    throw e;
  #|  }
  #|  return video;
  #|}

///|
extern "js" fn Video::pixels(self : Video) -> Pixels =
  #|(video) => video

///|
extern "js" fn Video::stop(self : Video) -> Unit =
  #|(video) => {
  #|  video.srcObject?.getTracks().forEach((track) => track.stop());
  #|  video.srcObject = null;
  #|}

///|
/// Resolves when there is a new picture.
extern "js" fn Video::next_frame(self : Video) -> @js_async.Promise[Unit] =
  #|(video) => new Promise((resolve) => {
  #|  // Browsers show no new frames in hidden tabs, but the camera goes on.
  #|  const timer = setTimeout(resolve, 200);
  #|  video.requestVideoFrameCallback?.(() => { clearTimeout(timer); resolve(); });
  #|})

///|
/// Pictures from a camera.
struct Webcam {
  video : Video
  /// Height and width
  size : (Int32, Int32)?
  center_crop : Bool
  mut open : Bool
}

///|
/// Starts a camera. The browser asks the user for permission.
///
/// - `video_id`: the id of a `<video>` element that shows the picture. Without it, there
///   has to be a `size`.
/// - `size`: height and width of the pictures
/// - `center_crop`: whether to cut out the center of this size, instead of resizing the
///   whole picture
///
/// ```mbt nocheck
/// let camera = @browser.webcam(video_id="preview", size=(224, 224))
/// let picture = camera.capture()
/// camera.stop()
/// ```
pub async fn webcam(
  video_id~ : String = "",
  size? : (Int32, Int32),
  center_crop~ : Bool = false,
  facing~ : Facing = User,
  device_id~ : String = "",
) -> Webcam {
  if video_id != "" {
    check_element(video_id, ["video"])
  }
  let (height, width) = match size {
    Some(size) => size
    None => {
      guard video_id != "" else {
        raise @tf.TfError::InvalidArgument(
          "Please provide the id of a video element, or the size of a hidden one.",
        )
      }
      (0, 0)
    }
  }
  let facing = match facing {
    User => "user"
    Environment => "environment"
  }
  let video = start_video(video_id, width, height, facing, device_id).wait()
  { video, size, center_crop, open: true, }
}

///|
/// The current picture, as integers from 0 to 255 of shape `[height, width, 3]`. If it had
/// to be resized, these are floats.
pub fn Webcam::capture(self : Webcam) -> @tf.Tensor raise @tf.TfError {
  guard self.open else { raise InvalidArgument("the camera was stopped") }
  @tf.tidy(() => {
    let frame = from_pixels(self.video.pixels())
    match self.size {
      Some((height, width)) if frame.shape[0] != height ||
        frame.shape[1] != width => {
        let box = if self.center_crop {
          let h = height.to_double() / frame.shape[0].to_double()
          let w = width.to_double() / frame.shape[1].to_double()
          [(1.0 - h) / 2, (1.0 - w) / 2, (1.0 + h) / 2, (1.0 + w) / 2]
        } else {
          [0.0, 0.0, 1.0, 1.0]
        }
        frame
        .cast(F32)
        .expand_dims()
        .crop_and_resize(
          @tf.tensor(box, shape=[1, 4]),
          @tf.tensor([0]),
          (height, width),
        )
        .squeeze(axis=[0])
      }
      _ => frame
    }
  })
}

///|
/// All pictures until the camera is stopped.
pub fn Webcam::frames(self : Webcam) -> @data.Dataset[@tf.Tensor] {
  @data.generator(() => {
    let mut first = true
    () => {
      if !first && self.open {
        self.video.next_frame().wait()
      }
      first = false
      if self.open {
        Some(self.capture())
      } else {
        None
      }
    }
  })
}

///|
/// Turns off the camera.
pub fn Webcam::stop(self : Webcam) -> Unit {
  if self.open {
    self.open = false
    self.video.stop()
  }
}
