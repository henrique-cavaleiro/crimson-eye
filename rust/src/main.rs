// Wayland background mode is Linux-only.
#[cfg(target_os = "linux")]
mod background;
mod gpu;
mod render;
use eframe::egui::{self, Color32, ColorImage, Key, TextureOptions};
use render::*;
use std::f32::consts::TAU;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MODES: [&str; 4] = ["Horror", "Cyber", "Companion", "Eldritch"];
const MOODS: [&str; 5] = ["Calm", "Curious", "Angry", "Scared", "Unstable"];
const IRIS: [&str; 9] = [
    "Natural",
    "Bloodfire",
    "Fractured",
    "Circuit",
    "Crystal",
    "Soft radial",
    "Starburst",
    "Spiral",
    "Void",
];
const PUPIL: [&str; 6] = [
    "Round",
    "Vertical slit",
    "Horizontal slit",
    "Star",
    "Diamond",
    "Cross",
];
const SLIDERS: [(&str, f32, f32); 19] = [
    ("Iris size", 0.7, 1.6),
    ("Pupil size", 0.6, 1.6),
    ("Vein visibility", 0.0, 2.0),
    ("Vein pulsing", 0.0, 2.0),
    ("Vein spread", 0.0, 2.0),
    ("Vein glow", 0.0, 2.0),
    ("Iris glow", 0.0, 2.0),
    ("Ring detail", 0.0, 2.0),
    ("Radial fibres", 0.0, 2.0),
    ("Pattern complexity", 0.5, 2.0),
    ("Iris rotation", 0.0, 2.0),
    ("Pattern drift", 0.0, 2.0),
    ("Glow pulsing", 0.0, 2.0),
    ("Blink frequency", 0.0, 2.0),
    ("Autonomous activity", 0.0, 2.0),
    ("Gaze response", 0.0, 2.0),
    ("Pupil reactivity", 0.0, 2.0),
    ("Effect intensity", 0.0, 2.0),
    ("Effect frequency", 0.0, 2.0),
];

#[derive(Clone)]
struct Profile {
    v: [f32; 19],
    base: [f32; 3],
    inner: [f32; 3],
    outer: [f32; 3],
    sclera: [f32; 3],
    iris: usize,
    pupil: usize,
    mood: usize,
    auto_mood: bool,
}

fn defaults() -> [Profile; 4] {
    let p = |v, base, inner, outer, sclera, iris, pupil, mood| Profile {
        v,
        base,
        inner,
        outer,
        sclera,
        iris,
        pupil,
        mood,
        auto_mood: true,
    };
    [
        p(
            [
                1.0, 1.12, 1.65, 1.65, 1.45, 1.55, 0.75, 1.15, 1.45, 1.15, 0.35, 0.45, 1.35, 1.35,
                1.35, 1.25, 1.35, 1.45, 1.1,
            ],
            [1.0, 0.07, 0.12],
            [1.0, 0.30, 0.12],
            [0.55, 0.015, 0.035],
            [0.97, 0.82, 0.78],
            1,
            1,
            2,
        ),
        p(
            [
                1.12, 0.82, 0.30, 0.65, 0.35, 1.35, 1.65, 1.65, 1.25, 1.35, 0.65, 1.25, 1.65, 0.75,
                0.85, 0.75, 0.85, 1.35, 1.35,
            ],
            [0.10, 0.68, 1.0],
            [0.45, 0.95, 1.0],
            [0.025, 0.24, 0.95],
            [0.72, 0.88, 1.0],
            3,
            5,
            1,
        ),
        p(
            [
                0.92, 0.82, 0.55, 0.35, 0.30, 0.35, 0.65, 0.65, 0.85, 0.9, 0.12, 0.18, 0.45, 1.0,
                0.65, 1.10, 0.75, 0.45, 0.35,
            ],
            [0.28, 0.72, 1.0],
            [0.55, 0.88, 1.0],
            [0.12, 0.38, 0.82],
            [1.0, 0.98, 0.94],
            5,
            0,
            0,
        ),
        p(
            [
                1.28, 1.22, 1.35, 1.75, 1.70, 1.65, 1.35, 1.45, 1.65, 1.7, 1.15, 1.55, 1.85, 0.55,
                1.65, 0.30, 1.60, 1.70, 1.55,
            ],
            [0.62, 0.18, 0.95],
            [0.95, 0.28, 0.78],
            [0.22, 0.025, 0.52],
            [0.72, 0.66, 0.82],
            7,
            3,
            4,
        ),
    ]
}

struct App {
    profiles: [Profile; 4],
    mode: usize,
    scene: Arc<Scene>,
    use_gpu: bool,
    gpu: Option<Arc<Mutex<gpu::Gpu>>>,
    buf: Vec<Color32>,
    tex: Option<egui::TextureHandle>,
    start: Instant,
    rng: Rng,
    gaze: (f32, f32),
    mouse: (f32, f32),
    prev: (f32, f32),
    speed: f32,
    clicks: Vec<f32>,
    panel: bool,
    full: bool,
    glitch: bool,
    effects: bool,
    autonomous: bool,
    // behaviour
    target: (f32, f32),
    offset: (f32, f32),
    next_event: f32,
    event: Option<(usize, f32, f32)>,
    mood: usize,
    mood_until: f32,
    mood_next: f32,
    fx: Option<(usize, f32, f32)>,
    fx_next: f32,
    stats: (Instant, u32, f32),
}

impl App {
    fn new(gpu: Option<Arc<Mutex<gpu::Gpu>>>) -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
            | 1;
        App {
            profiles: defaults(),
            mode: 0,
            scene: Arc::new(Scene::new(648, 704)),
            use_gpu: gpu.is_some(),
            gpu,
            buf: vec![],
            tex: None,
            start: Instant::now(),
            rng: Rng(seed),
            gaze: (324.0, 352.0),
            mouse: (324.0, 352.0),
            prev: (324.0, 352.0),
            speed: 0.0,
            clicks: vec![],
            panel: true,
            full: false,
            glitch: true,
            effects: true,
            autonomous: true,
            target: (324.0, 352.0),
            offset: (0.0, 0.0),
            next_event: 2.0,
            event: None,
            mood: 0,
            mood_until: 0.0,
            mood_next: 3.0,
            fx: None,
            fx_next: 4.0,
            stats: (Instant::now(), 0, 0.0),
        }
    }
    fn set_mode(&mut self, m: usize) {
        self.mode = m;
        (self.event, self.fx, self.offset, self.mood) = (None, None, (0.0, 0.0), 0);
        (
            self.mood_until,
            self.mood_next,
            self.fx_next,
            self.next_event,
        ) = (0.0, 0.0, 0.0, self.start.elapsed().as_secs_f32() + 1.5);
    }

    /// Advances behaviour and returns this frame's render parameters
    fn step(&mut self, t: f32) -> Params {
        let pr = self.profiles[self.mode].clone();
        let v = pr.v;
        let (ex, ey) = (self.scene.w as f32 / 2.0, self.scene.h as f32 / 2.0);
        let er = 360.0 * self.scene.h as f32 / 704.0;

        // mood
        if !pr.auto_mood {
            self.mood = pr.mood;
        } else {
            if t >= self.mood_next {
                let choices: &[usize] =
                    [&[2, 3, 4, 1][..], &[1, 0, 4, 3], &[0, 1, 3], &[4, 1, 3, 2]][self.mode];
                self.mood = choices[(self.rng.f() * choices.len() as f32) as usize % choices.len()];
                self.mood_until = t + self.rng.range(2.5, 6.0);
                self.mood_next = t + self.rng.range(5.0, 10.0);
            }
            if t >= self.mood_until {
                self.mood = pr.mood;
            }
        }
        let m = self.mood;

        // special effects: 0 glitch, 1 surge, 2 distortion, 3 sparks
        if v[18] > 0.01 && t >= self.fx_next {
            self.fx = Some((
                (self.rng.f() * 4.0) as usize % 4,
                t,
                t + self.rng.range(0.35, 0.9),
            ));
            self.fx_next = t + self.rng.range(4.0, 9.0) / v[18].max(0.25);
        }
        if self.fx.is_some_and(|f| t >= f.2) || v[18] <= 0.01 {
            self.fx = None;
        }
        let (kind, amount) = match self.fx {
            Some((k, a, b)) if self.effects => (
                k as i32,
                (std::f32::consts::PI * clamp((t - a) / (b - a))).sin(),
            ),
            _ => (-1, 0.0),
        };

        // autonomous gaze: 0 glance, 1 blink, 2 twitch, 3 stare
        let (mut mx, mut my) = self.mouse;
        let mut auto = vec![];
        if self.autonomous {
            // (interval, radius, strength, response)
            let cfg = [
                (1.0, 3.0, 0.85, 0.95, 0.22),
                (2.0, 4.5, 0.50, 0.85, 0.12),
                (2.5, 5.0, 0.35, 0.65, 0.16),
                (1.5, 4.0, 0.90, 0.90, 0.045),
            ][self.mode];
            let activity = (v[14] * [0.78, 1.12, 1.22, 1.35, 1.45][m]).clamp(0.0, 2.0);
            if t >= self.next_event && activity > 0.01 {
                let u = self.rng.f();
                let kind = if u < 0.40 {
                    0
                } else if u < 0.60 {
                    1
                } else if u < 0.85 {
                    2
                } else {
                    3
                };
                self.event = Some((kind, t, t + self.rng.range(0.35, 1.5)));
                let (a, d) = (
                    self.rng.range(0.0, TAU),
                    self.rng.range(0.2, 1.0) * er * cfg.2,
                );
                self.target = if kind == 3 {
                    (ex, ey)
                } else {
                    (ex + a.cos() * d, ey + a.sin() * d)
                };
                if kind == 1 {
                    self.clicks.push(t);
                }
                self.next_event = t + self.rng.range(cfg.0, cfg.1) / activity;
            }
            let mut weight = 0.0;
            if let Some((_, a, b)) = self.event {
                if t < b {
                    weight = ((t - a) / 0.2).min(1.0).min((b - t) / 0.35).max(0.0);
                } else {
                    self.event = None;
                }
            }
            let mut resp = cfg.4 * v[15] * [0.82, 1.12, 1.25, 1.42, 1.55][m];
            if self.event.is_some_and(|e| e.0 == 2) {
                resp = (resp * 2.5).min(0.8);
            }
            self.offset.0 +=
                ((self.target.0 - mx) * weight * cfg.3 - self.offset.0) * resp.min(1.0);
            self.offset.1 +=
                ((self.target.1 - my) * weight * cfg.3 - self.offset.1) * resp.min(1.0);
        } else {
            self.offset = (self.offset.0 * 0.88, self.offset.1 * 0.88);
        }
        mx += self.offset.0;
        my += self.offset.1;
        auto.extend_from_slice(&self.clicks);

        self.gaze.0 += (mx - self.gaze.0) * 0.28;
        self.gaze.1 += (my - self.gaze.1) * 0.28;
        let yaw = ((self.gaze.0 - ex).atan2(540.0) * 1.25).clamp(-0.62, 0.62)
            + 0.012 * (t * 37.0).sin() * (t * 3.1).sin();
        let pitch = ((self.gaze.1 - ey).atan2(540.0) * 1.25).clamp(-0.48, 0.48);
        let beat = t % 0.85;
        let pu = (gauss((beat - 0.1) / 0.06) + 0.6 * gauss((beat - 0.26) / 0.05)).min(1.2);

        let drive = if m != pr.mood { 1.0 } else { 0.35 };
        let rate = v[13].clamp(0.0, 2.0) * (1.0 + ([0.82, 1.0, 0.92, 1.45, 1.2][m] - 1.0) * drive);
        let blink = if rate > 0.01 {
            let i = 4.3 / rate;
            gauss((t % i - (i - 0.30)) / 0.065)
        } else {
            0.0
        };
        let mut open = 1.0 - 0.97 * blink;
        let near = clamp(1.25 - (mx - ex).hypot(my - ey) / er);
        let mut pupil = 0.36 + 0.08 * (t * 0.9).sin() - 0.15 * near * v[16]
            + 0.05 * pu
            + 0.12 * v[16] * clamp((self.speed - 200.0) / 1500.0);
        let mut glitch = 0.0f32;
        for &c in &auto {
            open *= 1.0 - 0.78 * gauss((t - c - 0.04) / 0.05);
            pupil += 0.22 * gauss((t - c - 0.2) / 0.22);
            glitch = glitch.max(0.85 * gauss((t - c - 0.05) / 0.09));
        }
        if kind == 0 {
            glitch = glitch.max(0.85 * gauss((0.02 * (1.0 - amount)) / 0.09));
        }
        let surge = if kind == 1 { amount * v[17] } else { 0.0 };

        Params {
            t,
            mouse: (mx, my),
            yaw,
            pitch,
            pu,
            open: open.clamp(0.0, 1.15),
            pr: (pupil * v[1] * [1.0, 1.08, 0.78, 1.28, 1.16][m]).clamp(0.18, 0.96),
            glitch: if self.glitch { glitch } else { 0.0 },
            iris_style: pr.iris,
            pupil_style: pr.pupil,
            iris: 0.4 * v[0],
            complexity: v[9],
            fibres: v[8],
            rings: v[7],
            rotation: v[10],
            drift: v[11],
            veins: v[2] * [0.72, 0.90, 1.30, 1.42, 1.55][m] * (1.0 + surge * 0.85),
            spread: v[4],
            vpulse: v[3],
            vglow: v[5],
            glow: v[6]
                * (1.0 + 0.22 * (t * (1.0 + v[12] * 4.0)).sin() * v[12] / 2.0)
                * (1.0 + surge * 0.65),
            distortion: if kind == 2 {
                0.035 * amount * v[17]
            } else {
                0.0
            },
            sparks: if kind == 3 { amount } else { 0.0 },
            spark_gain: amount * v[17],
            base: pr.base,
            inner: pr.inner,
            outer: pr.outer,
            sclera: pr.sclera,
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        ui.heading("CRIMSON EYE");
        ui.horizontal_wrapped(|ui| {
            for (i, n) in MODES.iter().enumerate() {
                if ui.selectable_label(self.mode == i, *n).clicked() {
                    self.set_mode(i);
                }
            }
        });
        let p = &mut self.profiles[self.mode];
        for (label, list, value) in [
            ("Iris design", &IRIS[..], &mut p.iris),
            ("Pupil shape", &PUPIL[..], &mut p.pupil),
            ("Base mood", &MOODS[..], &mut p.mood),
        ] {
            egui::ComboBox::from_label(label)
                .selected_text(list[*value])
                .show_ui(ui, |ui| {
                    for (i, n) in list.iter().enumerate() {
                        ui.selectable_value(value, i, *n);
                    }
                });
        }
        ui.checkbox(&mut p.auto_mood, "Allow automatic mood changes");
        for (label, c) in [
            ("Base colour", &mut p.base),
            ("Inner iris", &mut p.inner),
            ("Outer iris", &mut p.outer),
            ("Sclera", &mut p.sclera),
        ] {
            ui.horizontal(|ui| {
                ui.color_edit_button_rgb(c);
                ui.label(label);
            });
        }
        for (i, (label, lo, hi)) in SLIDERS.iter().enumerate() {
            ui.add(egui::Slider::new(&mut p.v[i], *lo..=*hi).text(*label));
        }
        ui.checkbox(&mut self.effects, "Automatic special effects");
        ui.checkbox(&mut self.autonomous, "Autonomous eye movement");
        ui.checkbox(&mut self.glitch, "Glitch effects");
        if ui.button("Reset appearance & personality").clicked() {
            self.profiles = defaults();
            self.glitch = true;
            self.set_mode(0);
        }
        ui.label(
            "1-4 personalities, R random, G glitch, B blink, F fullscreen, C panel, V GPU/CPU",
        );
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        let t = self.start.elapsed().as_secs_f32();
        let pressed = |k| ctx.input(|i| i.key_pressed(k));
        if !ctx.wants_keyboard_input() {
            for (i, k) in [Key::Num1, Key::Num2, Key::Num3, Key::Num4]
                .into_iter()
                .enumerate()
            {
                if pressed(k) {
                    self.set_mode(i);
                }
            }
            if pressed(Key::R) {
                let m = (self.rng.f() * 4.0) as usize % 4;
                self.set_mode(m);
            }
            if pressed(Key::G) {
                self.glitch = !self.glitch;
            }
            if pressed(Key::B) {
                self.clicks.push(t);
            }
            if pressed(Key::V) && self.gpu.is_some() {
                self.use_gpu = !self.use_gpu;
            }
            if pressed(Key::C) {
                self.panel = !self.panel;
            }
            if pressed(Key::F) || (self.full && pressed(Key::Escape)) {
                self.full = !self.full;
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.full));
            }
        }
        if self.panel {
            egui::SidePanel::right("panel")
                .exact_width(310.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| self.settings(ui))
                });
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ctx, |ui| {
                let (rect, resp) =
                    ui.allocate_exact_size(ui.available_size(), egui::Sense::click());
                // render at physical pixels so the picture is never stretched
                let ppp = ctx.pixels_per_point();
                let (w, h) = (
                    (rect.width() * ppp) as usize,
                    (rect.height() * ppp) as usize,
                );
                if (w / CW).max(1) != self.scene.c || (h / CH).max(1) != self.scene.r {
                    self.scene = Arc::new(Scene::new(w, h));
                    self.mouse = (self.scene.w as f32 / 2.0, self.scene.h as f32 / 2.0);
                    (self.gaze, self.prev, self.target, self.offset) =
                        (self.mouse, self.mouse, self.mouse, (0.0, 0.0));
                }
                let dt = ctx.input(|i| i.stable_dt).max(0.001);
                if let Some(p) = resp.hover_pos() {
                    self.mouse = ((p.x - rect.left()) * ppp, (p.y - rect.top()) * ppp);
                }
                self.speed = (self.mouse.0 - self.prev.0).hypot(self.mouse.1 - self.prev.1) / dt;
                self.prev = self.mouse;
                if resp.clicked() {
                    self.clicks.push(t);
                }
                self.clicks.retain(|c| t - c < 1.5);

                let params = self.step(t);
                let begin = Instant::now();
                if self.use_gpu {
                    let (gpu, scene) = (self.gpu.clone().expect("gpu"), self.scene.clone());
                    let callback = eframe::egui_glow::CallbackFn::new(move |info, painter| {
                        let v = info.viewport_in_pixels();
                        gpu.lock().expect("lock").paint(
                            painter.gl(),
                            &scene,
                            &params,
                            v.left_px,
                            v.from_bottom_px,
                            v.width_px,
                            v.height_px,
                            painter.intermediate_fbo(),
                        );
                    });
                    ui.painter().add(egui::PaintCallback {
                        rect,
                        callback: Arc::new(callback),
                    });
                    return;
                }
                render(&self.scene, &params, &mut self.buf);
                self.stats.2 += begin.elapsed().as_secs_f32();

                let image = ColorImage {
                    size: [self.scene.w, self.scene.h],
                    pixels: std::mem::take(&mut self.buf),
                };
                let tex = self.tex.get_or_insert_with(|| {
                    ctx.load_texture(
                        "eye",
                        ColorImage::new([1, 1], Color32::BLACK),
                        TextureOptions::NEAREST,
                    )
                });
                tex.set(image, TextureOptions::NEAREST);
                let size = egui::vec2(self.scene.w as f32, self.scene.h as f32) / ppp;
                ui.painter().image(
                    tex.id(),
                    egui::Rect::from_min_size(rect.min, size),
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            });
        self.stats.1 += 1;
        let secs = self.stats.0.elapsed().as_secs_f32();
        if secs >= 2.0 {
            print!("{} ", if self.use_gpu { "GPU" } else { "CPU" });
            println!(
                "{}x{}  FPS: {:.1}  Renderer: {:.1} ms",
                self.scene.w,
                self.scene.h,
                self.stats.1 as f32 / secs,
                self.stats.2 * 1000.0 / self.stats.1 as f32
            );
            self.stats = (Instant::now(), 0, 0.0);
        }
        ctx.request_repaint();
    }
}

fn export() {
    let s = Scene::new(1920, 1080);
    let put = |n: &str, head: String, d: Vec<u8>| {
        let mut o = head.into_bytes();
        o.extend(d);
        std::fs::write(n, o).unwrap();
    };
    let q = |x: f32| (x.clamp(0.0, 1.0) * 255.0) as u8;
    put(
        "samples.ppm",
        format!("P6 {} {} 255\n", s.c * 2, s.r * 2),
        s.samples
            .iter()
            .flat_map(|p| [q(p.skin), q(p.svein), q(p.grain)])
            .collect(),
    );
    put(
        "veins.pgm",
        "P5 360 360 255\n".into(),
        s.veins.d.iter().map(|&x| q(x)).collect(),
    );
    let mut a = vec![0u8; 1152 * 16];
    for (ch, g) in s.lut.iter().enumerate() {
        for y in 0..16 {
            a[y * 1152 + ch * 9..][..9].copy_from_slice(&g[y * 9..][..9]);
        }
    }
    put("font.pgm", "P5 1152 16 255\n".into(), a);
}

fn main() -> eframe::Result {
    if std::env::args().any(|a| a == "--export") {
        export();
        return Ok(());
    }
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--background") {
        background::run(&args);
        return Ok(());
    }
    // Linux: launch the Wayland background.
    #[cfg(target_os = "linux")]
    if args.iter().any(|a| a == "--background") {
        background::run(&args);
        return Ok(());
    }

    // Other platforms: background mode is not supported.
    #[cfg(not(target_os = "linux"))]
    if args.iter().any(|a| a == "--background") {
        eprintln!("Background mode is currently only supported on Linux.");
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([958.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Crimson Eye",
        options,
        Box::new(|cc| {
            Ok(Box::new(App::new(
                cc.gl
                    .as_ref()
                    .map(|gl| Arc::new(Mutex::new(gpu::Gpu::new(gl)))),
            )))
        }),
    )
}
