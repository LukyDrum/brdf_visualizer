use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use winit::event_loop::{ControlFlow, EventLoop};

use crate::{
    app::{App, AppEvent},
    loader::{BrdfLoader, ObjLoader},
    math::Vec4,
    scene::{BvhNode, OrbitCamera, Scene},
};

mod app;
mod core;
mod either;
mod head_tracker;
mod loader;
mod math;
mod scene;
mod tui;

fn main() {
    let faces =
        ObjLoader::load_from_file("./scenes/Dragon/Dragon.obj").expect("Failed to load Scene file");
    let bvh = BvhNode::build(faces);
    let (gpu_bvh, faces) = bvh.flatten();

    let scene = Scene {
        faces,
        gpu_bvh,
        orbit_camera: OrbitCamera::new(Vec4::vec3(0.0, 0.5, 0.0), 3.0, 45.0),
        light: Vec4::vec3(2.0, 1.0, 0.5),
        brdf_material: BrdfLoader::load_from_file("../BRDF/UTIA_BRDF_PG14_bin/m072_fabric107.bin")
            .expect("Failed to load BRDF material"),
    };

    let event_loop = EventLoop::<AppEvent>::with_user_event().build().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let shutdown = Arc::new(AtomicBool::new(false));
    let tui_handle = tui::spawn_tui(
        event_loop.create_proxy(),
        shutdown.clone(),
        "../BRDF/UTIA_BRDF_PG14_bin",
        "m072_fabric107",
    );

    let tracker_handle = head_tracker::spawn_head_tracker(
        event_loop.create_proxy(),
        shutdown.clone(),
        "./assets/ultraface-rfb-320.onnx",
    );

    let mut app = App::new(scene, shutdown.clone());
    event_loop.run_app(&mut app).unwrap();

    shutdown.store(true, Ordering::Relaxed);
    let _ = tui_handle.join();
    let _ = tracker_handle.join();
}
