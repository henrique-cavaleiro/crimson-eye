use crate::render::{Params, Scene};
use eframe::glow::{self, HasContext};
use std::sync::Arc;

const VERT: &str = "#version 330 core
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }";
const TEXT: &str = "#version 330 core
uniform sampler2D cells, font; uniform ivec2 grid; uniform vec2 origin; out vec4 frag;
void main() {
    ivec2 p = ivec2(floor(vec2(gl_FragCoord.x - origin.x, origin.y - gl_FragCoord.y)));
    frag = vec4(0.0, 0.0, 0.0, 1.0);
    if (p.x < 0 || p.y < 0 || p.x >= grid.x * 9 || p.y >= grid.y * 16) return;
    vec4 c = texelFetch(cells, p / ivec2(9, 16), 0);
    int ch = int(c.a * 255.0 + 0.5);
    frag.rgb = c.rgb * texelFetch(font, ivec2(ch * 9 + p.x % 9, p.y % 16), 0).r;
}";

pub struct Gpu {
    shade: glow::Program,
    text: glow::Program,
    vao: glow::VertexArray,
    fbo: glow::Framebuffer,
    tex: [glow::Texture; 6], // cells, samples, veins, ph, rnd, font
    scene: Option<Arc<Scene>>,
}

unsafe fn program(gl: &glow::Context, frag: &str) -> glow::Program {
    let p = gl.create_program().expect("program");
    for (kind, src) in [(glow::VERTEX_SHADER, VERT), (glow::FRAGMENT_SHADER, frag)] {
        let s = gl.create_shader(kind).expect("shader");
        gl.shader_source(s, src);
        gl.compile_shader(s);
        assert!(
            gl.get_shader_compile_status(s),
            "{}",
            gl.get_shader_info_log(s)
        );
        gl.attach_shader(p, s);
    }
    gl.link_program(p);
    assert!(
        gl.get_program_link_status(p),
        "{}",
        gl.get_program_info_log(p)
    );
    p
}

unsafe fn upload(
    gl: &glow::Context,
    t: glow::Texture,
    internal: u32,
    w: usize,
    h: usize,
    format: u32,
    kind: u32,
    data: Option<&[u8]>,
) {
    gl.bind_texture(glow::TEXTURE_2D, Some(t));
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        internal as i32,
        w as i32,
        h as i32,
        0,
        format,
        kind,
        glow::PixelUnpackData::Slice(data),
    );
    for name in [glow::TEXTURE_MIN_FILTER, glow::TEXTURE_MAG_FILTER] {
        gl.tex_parameter_i32(glow::TEXTURE_2D, name, glow::NEAREST as i32);
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

impl Gpu {
    pub fn new(gl: &glow::Context) -> Self {
        unsafe {
            Gpu {
                shade: program(gl, include_str!("shade.frag")),
                text: program(gl, TEXT),
                vao: gl.create_vertex_array().expect("vao"),
                fbo: gl.create_framebuffer().expect("fbo"),
                tex: std::array::from_fn(|_| gl.create_texture().expect("texture")),
                scene: None,
            }
        }
    }

    unsafe fn load(&mut self, gl: &glow::Context, s: &Arc<Scene>) {
        let [cells, samples, veins, ph, rnd, font] = self.tex;
        upload(
            gl,
            cells,
            glow::RGBA8,
            s.c,
            s.r,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            None,
        );
        let data: Vec<f32> = s
            .samples
            .iter()
            .flat_map(|p| [p.skin, p.svein, p.grain])
            .collect();
        upload(
            gl,
            samples,
            glow::RGB32F,
            s.c * 2,
            s.r * 2,
            glow::RGB,
            glow::FLOAT,
            Some(&bytes(&data)),
        );
        upload(
            gl,
            veins,
            glow::R32F,
            360,
            360,
            glow::RED,
            glow::FLOAT,
            Some(&bytes(&s.veins.d)),
        );
        upload(
            gl,
            ph,
            glow::R32F,
            s.c,
            s.r,
            glow::RED,
            glow::FLOAT,
            Some(&bytes(&s.ph)),
        );
        upload(
            gl,
            rnd,
            glow::R32F,
            s.r,
            64,
            glow::RED,
            glow::FLOAT,
            Some(&bytes(&s.rnd)),
        );
        let mut atlas = vec![0u8; 128 * 9 * 16];
        for (ch, g) in s.lut.iter().enumerate() {
            for y in 0..16 {
                atlas[y * 1152 + ch * 9..][..9].copy_from_slice(&g[y * 9..][..9]);
            }
        }
        upload(
            gl,
            font,
            glow::R8,
            1152,
            16,
            glow::RED,
            glow::UNSIGNED_BYTE,
            Some(&atlas),
        );
        self.scene = Some(s.clone());
    }

    /// Pass 1 computes one texel per character cell; pass 2 stamps the glyphs on screen
    pub fn paint(
        &mut self,
        gl: &glow::Context,
        s: &Arc<Scene>,
        p: &Params,
        left: i32,
        bottom: i32,
        w: i32,
        h: i32,
        screen: Option<glow::Framebuffer>,
    ) {
        unsafe {
            if !self.scene.as_ref().is_some_and(|old| Arc::ptr_eq(old, s)) {
                self.load(gl, s);
            }
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.bind_vertex_array(Some(self.vao));
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(self.tex[0]),
                0,
            );
            gl.viewport(0, 0, s.c as i32, s.r as i32);
            let prog = self.shade;
            gl.use_program(Some(prog));
            let loc = |n: &str| gl.get_uniform_location(prog, n);
            for (unit, name) in ["samples", "veinmap", "phmap", "rndmap"].iter().enumerate() {
                gl.active_texture(glow::TEXTURE0 + unit as u32);
                gl.bind_texture(glow::TEXTURE_2D, Some(self.tex[unit + 1]));
                gl.uniform_1_i32(loc(name).as_ref(), unit as i32);
            }
            gl.uniform_2_i32(loc("grid").as_ref(), s.c as i32, s.r as i32);
            for (n, v) in [
                ("t", p.t),
                ("yaw", p.yaw),
                ("pitch", p.pitch),
                ("pr", p.pr),
                ("pu", p.pu),
                ("open_", p.open),
                ("glitch", p.glitch),
                ("iris", p.iris),
                ("complexity", p.complexity),
                ("fibres", p.fibres),
                ("rings", p.rings),
                ("rotation", p.rotation),
                ("drift", p.drift),
                ("veins", p.veins),
                ("spread", p.spread),
                ("vpulse", p.vpulse),
                ("vglow", p.vglow),
                ("glow", p.glow),
                ("distortion", p.distortion),
                ("sparks", p.sparks),
                ("spark_gain", p.spark_gain),
            ] {
                gl.uniform_1_f32(loc(n).as_ref(), v);
            }
            gl.uniform_1_i32(loc("iris_style").as_ref(), p.iris_style as i32);
            gl.uniform_1_i32(loc("pupil_style").as_ref(), p.pupil_style as i32);
            gl.uniform_2_f32(loc("mouse").as_ref(), p.mouse.0, p.mouse.1);
            for (n, c) in [
                ("base", p.base),
                ("inner_", p.inner),
                ("outer_", p.outer),
                ("sclera", p.sclera),
            ] {
                gl.uniform_3_f32(loc(n).as_ref(), c[0], c[1], c[2]);
            }
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            gl.bind_framebuffer(glow::FRAMEBUFFER, screen);
            gl.viewport(left, bottom, w, h);
            gl.enable(glow::SCISSOR_TEST);
            let prog = self.text;
            gl.use_program(Some(prog));
            for (unit, (name, t)) in [("cells", self.tex[0]), ("font", self.tex[5])]
                .into_iter()
                .enumerate()
            {
                gl.active_texture(glow::TEXTURE0 + unit as u32);
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.uniform_1_i32(gl.get_uniform_location(prog, name).as_ref(), unit as i32);
            }
            gl.uniform_2_i32(
                gl.get_uniform_location(prog, "grid").as_ref(),
                s.c as i32,
                s.r as i32,
            );
            gl.uniform_2_f32(
                gl.get_uniform_location(prog, "origin").as_ref(),
                left as f32,
                (bottom + h) as f32,
            );
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
            gl.active_texture(glow::TEXTURE0);
        }
    }
}
