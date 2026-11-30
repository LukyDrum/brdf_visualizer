use std::{
    f32::consts::PI,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use nokhwa::{
    Camera,
    pixel_format::RgbFormat,
    utils::{CameraIndex, RequestedFormat, RequestedFormatType},
};
use ort::{session::Session, value::Tensor};
use winit::event_loop::EventLoopProxy;

use crate::{app::AppEvent, math::Vec4};

const MODEL_W: usize = 320;
const MODEL_H: usize = 240;
const CONFIDENCE_THRESHOLD: f32 = 0.70;

const FACE_WIDTH_M: f32 = 0.145; // 145 mm average face width
const WEBCAM_FOV_X_DEG: f32 = 65.0;
const DEADZONE_M: f32 = 0.006; // 6 mm deadzone to prevent accumulation thrashing

struct LowPass {
    y: f32,
    initialized: bool,
}

impl LowPass {
    fn new() -> Self {
        Self {
            y: 0.0,
            initialized: false,
        }
    }

    fn filter(&mut self, x: f32, alpha: f32) -> f32 {
        if !self.initialized {
            self.y = x;
            self.initialized = true;
        } else {
            self.y = alpha * x + (1.0 - alpha) * self.y;
        }

        self.y
    }
}

struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_filter: LowPass,
    dx_filter: LowPass,
    prev_raw: f32,
    has_prev: bool,
}

impl OneEuroFilter {
    fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff: 1.0,
            x_filter: LowPass::new(),
            dx_filter: LowPass::new(),
            prev_raw: 0.0,
            has_prev: false,
        }
    }

    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff);
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let dx = if self.has_prev {
            (x - self.prev_raw) / dt.max(1e-4)
        } else {
            self.has_prev = true;
            0.0
        };

        self.prev_raw = x;

        let edx = self.dx_filter.filter(dx, Self::alpha(self.d_cutoff, dt));
        let cutoff = self.min_cutoff + self.beta * edx.abs();

        self.x_filter.filter(x, Self::alpha(cutoff, dt))
    }
}

/// Resizes an RGB8 frame to UltraFace NCHW `[1, 3, 240, 320]` normalized `(v - 127.0) / 128.0`.
fn preprocess_ultraface(rgb: &[u8], src_w: usize, src_h: usize, dst: &mut [f32]) {
    let plane = MODEL_W * MODEL_H;

    for y in 0..MODEL_H {
        let sy = (y * src_h) / MODEL_H;

        for x in 0..MODEL_W {
            let sx = (x * src_w) / MODEL_W;
            let src_idx = (sy * src_w + sx) * 3;
            let dst_idx = y * MODEL_W + x;

            dst[dst_idx] = (rgb[src_idx] as f32 - 127.0) / 128.0;
            dst[plane + dst_idx] = (rgb[src_idx + 1] as f32 - 127.0) / 128.0;
            dst[2 * plane + dst_idx] = (rgb[src_idx + 2] as f32 - 127.0) / 128.0;
        }
    }
}

/// Extracts the highest-confidence normalized bounding box `[x1, y1, x2, y2]` from UltraFace outputs.
fn best_face_box(scores: &[f32], boxes: &[f32]) -> Option<[f32; 4]> {
    let num_anchors = scores.len() / 2;
    let mut best_score = CONFIDENCE_THRESHOLD;
    let mut best_box = None;

    for i in 0..num_anchors {
        let score = scores[i * 2 + 1];
        if score > best_score {
            best_score = score;
            let b = i * 4;
            best_box = Some([boxes[b], boxes[b + 1], boxes[b + 2], boxes[b + 3]]);
        }
    }

    best_box
}

/// Converts normalized `[x1, y1, x2, y2]` to metric `[x, y, z]` relative to the webcam.
fn project_to_3d(bbox: [f32; 4]) -> [f32; 3] {
    let [x1, y1, x2, y2] = bbox;
    let w_norm = (x2 - x1).max(0.02);
    let cx = 0.5 * (x1 + x2);
    let cy = 0.5 * (y1 + y2);

    // Normalized focal length f_x / image_width = 1 / (2 * tan(fov_x / 2))
    let f_norm = 0.5 / (WEBCAM_FOV_X_DEG.to_radians() * 0.5).tan();
    let z = (FACE_WIDTH_M * f_norm) / w_norm;

    // Mirror X because webcam faces the user; invert Y so +Y is up
    let x = -(cx - 0.5) * z / f_norm;
    let y = -(cy - 0.5) * (MODEL_H as f32 / MODEL_W as f32) * z / f_norm;

    [x, y, z]
}

pub fn spawn_head_tracker(
    proxy: EventLoopProxy<AppEvent>,
    shutdown: Arc<AtomicBool>,
    model_path: impl AsRef<Path>,
) -> JoinHandle<()> {
    let model_path: PathBuf = model_path.as_ref().to_path_buf();

    thread::spawn(move || {
        let Ok(env) = ort::init().build() else {
            eprintln!("Failed to init ort!");
            return;
        };

        let Ok(mut session) =
            Session::builder(&env).and_then(|mut b| b.commit_from_file(&model_path))
        else {
            eprintln!(
                "Head tracker: failed to load ONNX model at {}",
                model_path.display()
            );
            return;
        };

        let requested =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
        let Ok(mut camera) = Camera::new(CameraIndex::Index(0), requested) else {
            eprintln!("Head tracker: failed to open webcam index 0");
            return;
        };
        if camera.open_stream().is_err() {
            eprintln!("Head tracker: failed to start webcam stream");
            return;
        }

        let mut input_buf = vec![0.0f32; 3 * MODEL_H * MODEL_W];
        let mut fx = OneEuroFilter::new(0.25, 0.005);
        let mut fy = OneEuroFilter::new(0.25, 0.005);
        let mut fz = OneEuroFilter::new(0.25, 0.005);

        let mut last_time = Instant::now();
        let mut last_sent: Option<Vec4> = None;

        while !shutdown.load(Ordering::Relaxed) {
            let Ok(frame) = camera.frame() else {
                continue;
            };
            let Ok(img) = frame.decode_image::<RgbFormat>() else {
                continue;
            };

            let src_w = img.width() as usize;
            let src_h = img.height() as usize;
            preprocess_ultraface(img.as_raw(), src_w, src_h, &mut input_buf);

            let Ok(tensor) = Tensor::from_array(([1usize, 3, MODEL_H, MODEL_W], input_buf.clone()))
            else {
                continue;
            };
            let Ok(outputs) = session.run(ort::inputs![tensor]) else {
                continue;
            };

            let Ok((_, scores)) = outputs[0].try_extract_tensor::<f32>() else {
                continue;
            };
            let Ok((_, boxes)) = outputs[1].try_extract_tensor::<f32>() else {
                continue;
            };

            let Some(bbox) = best_face_box(scores, boxes) else {
                continue;
            };

            let dt = last_time.elapsed().as_secs_f32();
            last_time = Instant::now();

            let raw = project_to_3d(bbox);
            let smoothed = Vec4::vec3(
                fx.filter(raw[0], dt),
                fy.filter(raw[1], dt),
                fz.filter(raw[2], dt),
            );

            let moved_enough = match last_sent {
                None => true,
                Some(prev) => {
                    let dx = smoothed.x - prev.x;
                    let dy = smoothed.y - prev.y;
                    let dz = smoothed.z - prev.z;

                    (dx * dx + dy * dy + dz * dz).sqrt() > DEADZONE_M
                }
            };

            if moved_enough {
                last_sent = Some(smoothed);

                if proxy.send_event(AppEvent::HeadPosition(smoothed)).is_err() {
                    break;
                }
            }
        }
    })
}
