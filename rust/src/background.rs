use crate::{gpu::Gpu, render::*, App};
use eframe::glow;
use khronos_egl as egl;
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_compositor, delegate_layer, delegate_output, delegate_pointer, delegate_registry,
    delegate_seat,
    output::{OutputHandler, OutputState},
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        pointer::{PointerEvent, PointerEventKind, PointerHandler},
        Capability, SeatHandler, SeatState,
    },
    shell::{
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
        WaylandSurface,
    },
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wayland_client::{
    globals::registry_queue_init,
    protocol::{wl_output, wl_pointer, wl_seat, wl_surface},
    Connection, Proxy, QueueHandle,
};

type Egl = egl::DynamicInstance<egl::EGL1_4>;

struct Gl {
    egl: Egl,
    display: egl::Display,
    surface: egl::Surface,
    window: wayland_egl::WlEglSurface,
    gl: glow::Context,
    gpu: Gpu,
}

struct Background {
    registry: RegistryState,
    seats: SeatState,
    outputs: OutputState,
    layer: LayerSurface,
    pointer: Option<wl_pointer::WlPointer>,
    app: App,
    gl: Option<Gl>,
    size: (u32, u32),
    scale: i32,
    frame: Duration,
    last: Instant,
    exit: bool,
    conn: Connection,
}

impl Background {
    fn setup_gl(&self, w: i32, h: i32) -> Gl {
        unsafe {
            let egl = Egl::load_required().expect("libEGL");
            let display = egl
                .get_display(self.conn.backend().display_ptr() as egl::NativeDisplayType)
                .expect("EGL display");
            egl.initialize(display).expect("EGL init");
            egl.bind_api(egl::OPENGL_API).expect("OpenGL");
            let attrs = [
                egl::SURFACE_TYPE,
                egl::WINDOW_BIT,
                egl::RENDERABLE_TYPE,
                egl::OPENGL_BIT,
                egl::RED_SIZE,
                8,
                egl::GREEN_SIZE,
                8,
                egl::BLUE_SIZE,
                8,
                egl::NONE,
            ];
            let config = egl
                .choose_first_config(display, &attrs)
                .expect("config")
                .expect("no config");
            let context = egl
                .create_context(
                    display,
                    config,
                    None,
                    &[
                        egl::CONTEXT_MAJOR_VERSION,
                        3,
                        egl::CONTEXT_MINOR_VERSION,
                        3,
                        egl::NONE,
                    ],
                )
                .expect("context");
            let window =
                wayland_egl::WlEglSurface::new(self.layer.wl_surface().id(), w, h).expect("window");
            let surface = egl
                .create_window_surface(display, config, window.ptr() as egl::NativeWindowType, None)
                .expect("surface");
            egl.make_current(display, Some(surface), Some(surface), Some(context))
                .expect("make current");
            egl.swap_interval(display, 0).ok();
            let gl = glow::Context::from_loader_function(|n| {
                egl.get_proc_address(n)
                    .map_or(std::ptr::null(), |f| f as *const _)
            });
            let gpu = Gpu::new(&gl);
            Gl {
                egl,
                display,
                surface,
                window,
                gl,
                gpu,
            }
        }
    }

    fn draw(&mut self, qh: &QueueHandle<Self>) {
        // frame rate cap
        std::thread::sleep(self.frame.saturating_sub(self.last.elapsed()));
        let dt = self.last.elapsed().as_secs_f32().max(0.001);
        self.last = Instant::now();
        let (w, h) = (
            self.size.0 as i32 * self.scale,
            self.size.1 as i32 * self.scale,
        );
        if self.gl.is_none() {
            self.gl = Some(self.setup_gl(w, h));
        }

        let app = &mut self.app;
        let t = app.start.elapsed().as_secs_f32();
        app.speed = (app.mouse.0 - app.prev.0).hypot(app.mouse.1 - app.prev.1) / dt;
        app.prev = app.mouse;
        app.clicks.retain(|c| t - c < 1.5);
        let params = app.step(t);

        let g = self.gl.as_mut().expect("gl");
        g.window.resize(w, h, 0, 0);
        let surface = self.layer.wl_surface();
        surface.set_buffer_scale(self.scale);
        surface.frame(qh, surface.clone());
        unsafe {
            use glow::HasContext;
            g.gl.viewport(0, 0, w, h);
            g.gl.clear_color(0.0, 0.0, 0.0, 1.0);
            g.gl.clear(glow::COLOR_BUFFER_BIT);
        }
        g.gpu.paint(&g.gl, &app.scene, &params, 0, 0, w, h, None);
        g.egl.swap_buffers(g.display, g.surface).expect("swap");
    }

    fn rebuild(&mut self) {
        let (w, h) = (
            (self.size.0 as i32 * self.scale) as usize,
            (self.size.1 as i32 * self.scale) as usize,
        );
        self.app.scene = Arc::new(Scene::new(w, h));
        let centre = (self.app.scene.w as f32 / 2.0, self.app.scene.h as f32 / 2.0);
        (
            self.app.mouse,
            self.app.prev,
            self.app.gaze,
            self.app.target,
            self.app.offset,
        ) = (centre, centre, centre, centre, (0.0, 0.0));
    }
}

pub fn run(args: &[String]) {
    let number = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<u64>().ok())
    };
    let conn = Connection::connect_to_env().expect("no Wayland session");
    let (globals, mut queue) = registry_queue_init(&conn).expect("registry");
    let qh = queue.handle();
    let compositor = CompositorState::bind(&globals, &qh).expect("compositor");
    let shell = LayerShell::bind(&globals, &qh).expect("this desktop has no layer shell");

    let layer = shell.create_layer_surface(
        &qh,
        compositor.create_surface(&qh),
        Layer::Bottom,
        Some("crimson-eye"),
        None,
    );
    layer.set_anchor(Anchor::TOP | Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT);
    layer.set_exclusive_zone(-1);
    layer.set_keyboard_interactivity(KeyboardInteractivity::None);
    if args.iter().any(|a| a == "--passthrough") {
        let empty = Region::new(&compositor).expect("region");
        layer.wl_surface().set_input_region(Some(empty.wl_region()));
    }
    layer.commit();

    let mut app = App::new(None);
    if let Some(m @ 1..=4) = number("--mode") {
        app.set_mode(m as usize - 1);
    }
    let fps = number("--fps").unwrap_or(30).clamp(5, 144);
    let mut state = Background {
        registry: RegistryState::new(&globals),
        seats: SeatState::new(&globals, &qh),
        outputs: OutputState::new(&globals, &qh),
        layer,
        pointer: None,
        app,
        gl: None,
        size: (0, 0),
        scale: 1,
        frame: Duration::from_secs_f64(1.0 / fps as f64),
        last: Instant::now(),
        exit: false,
        conn: conn.clone(),
    };
    while !state.exit {
        queue.blocking_dispatch(&mut state).expect("wayland");
    }
}

impl LayerShellHandler for Background {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }
    fn configure(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        _: &LayerSurface,
        c: LayerSurfaceConfigure,
        _: u32,
    ) {
        let first = self.size == (0, 0);
        self.size = c.new_size;
        self.rebuild();
        if first {
            self.draw(qh);
        }
    }
}
impl CompositorHandler for Background {
    fn scale_factor_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        scale: i32,
    ) {
        self.scale = scale;
        if self.size != (0, 0) {
            self.rebuild();
        }
    }
    fn transform_changed(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: wl_output::Transform,
    ) {
    }
    fn frame(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {
        self.draw(qh);
    }
    fn surface_enter(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
    fn surface_leave(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_surface::WlSurface,
        _: &wl_output::WlOutput,
    ) {
    }
}
impl PointerHandler for Background {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for e in events {
            match e.kind {
                PointerEventKind::Motion { .. } | PointerEventKind::Enter { .. } => {
                    self.app.mouse = (
                        (e.position.0 * self.scale as f64) as f32,
                        (e.position.1 * self.scale as f64) as f32,
                    );
                }
                PointerEventKind::Press { button: 0x110, .. } => {
                    self.app.clicks.push(self.app.start.elapsed().as_secs_f32())
                }
                _ => {}
            }
        }
    }
}
impl SeatHandler for Background {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seats
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
    fn new_capability(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        seat: wl_seat::WlSeat,
        c: Capability,
    ) {
        if c == Capability::Pointer && self.pointer.is_none() {
            self.pointer = self.seats.get_pointer(qh, &seat).ok();
        }
    }
    fn remove_capability(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        _: wl_seat::WlSeat,
        c: Capability,
    ) {
        if c == Capability::Pointer {
            self.pointer = None;
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}
impl OutputHandler for Background {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}
impl ProvidesRegistryState for Background {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState, SeatState];
}
delegate_compositor!(Background);
delegate_output!(Background);
delegate_layer!(Background);
delegate_seat!(Background);
delegate_pointer!(Background);
delegate_registry!(Background);
