use std::{sync::Arc, time::Instant};

use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::{core::GpuState, scene::Scene};

const ROTATION_DELTA_RAD: f32 = 360f32.to_radians();

pub struct App {
    state: Option<GpuState>,
    scene: Scene,
    last_frame: Instant,
    pressed_keys: [bool; 4],
}

impl App {
    pub fn new(scene: Scene) -> Self {
        Self {
            state: None,
            scene,
            last_frame: Instant::now(),
            pressed_keys: [false; 4],
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Raytracer")
            .with_inner_size(PhysicalSize::new(1280, 720));
        let window = Arc::new(event_loop.create_window(attrs).unwrap());
        self.state = Some(pollster::block_on(GpuState::new(window, &self.scene)));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::RedrawRequested => {
                let delta_time = self.last_frame.elapsed().as_secs_f32();
                self.last_frame = Instant::now();

                let camera_pitch =
                    (self.pressed_keys[0] as i32 - self.pressed_keys[1] as i32) as f32;
                let camera_yaw = (self.pressed_keys[3] as i32 - self.pressed_keys[2] as i32) as f32;

                if camera_pitch != 0.0 || camera_yaw != 0.0 {
                    self.scene.orbit_camera.rotate(
                        camera_yaw * ROTATION_DELTA_RAD * delta_time,
                        camera_pitch * ROTATION_DELTA_RAD * delta_time,
                    );
                    state.update_from_scene(&self.scene);
                }

                state.render();
                state.window().request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::KeyW) => self.pressed_keys[0] = pressed,
                    PhysicalKey::Code(KeyCode::KeyS) => self.pressed_keys[1] = pressed,
                    PhysicalKey::Code(KeyCode::KeyA) => self.pressed_keys[2] = pressed,
                    PhysicalKey::Code(KeyCode::KeyD) => self.pressed_keys[3] = pressed,
                    _ => {}
                }
            }
            _ => {}
        }
    }
}
