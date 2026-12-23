use ab_glyph::{Font, FontRef, FontVec, PxScale};
use eframe::egui::{Color32, FontDefinitions};
use rayon::prelude::*;
use std::f32::consts::TAU;

pub const CW: usize = 9;
pub const CH: usize = 16;
const RAMP: &[u8] = b" .`:-=+*#%&@";
const SCR: &[u8] = b"01#$%&*@!?/\\|<>";

pub fn clamp(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}
pub fn gauss(x: f32) -> f32 {
    (-x * x).exp()
}
fn smooth(x: f32) -> f32 {
    let x = clamp(x);
    x * x * (3.0 - 2.0 * x)
}

pub struct Rng(pub u64);
impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / 16777216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

pub struct Map {
    w: usize,
    h: usize,
    pub d: Vec<f32>,
}
impl Map {
    fn new(w: usize, h: usize) -> Self {
        Map {
            w,
            h,
            d: vec![0.0; w * h],
        }
    }
    fn at(&self, x: f32, y: f32) -> f32 {
        self.d
            [(y.max(0.0) as usize).min(self.h - 1) * self.w + (x.max(0.0) as usize).min(self.w - 1)]
    }
    fn line(&mut self, a: (f32, f32), b: (f32, f32), width: f32, v: f32) {
        let n = (b.0 - a.0).hypot(b.1 - a.1).ceil().max(1.0) as usize * 2;
        let k = (width as i32).max(1);
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let (x, y) = (
                (a.0 + (b.0 - a.0) * t) as i32,
                (a.1 + (b.1 - a.1) * t) as i32,
            );
            for yy in y - k / 2..y - k / 2 + k {
                for xx in x - k / 2..x - k / 2 + k {
                    if xx >= 0 && yy >= 0 && (xx as usize) < self.w && (yy as usize) < self.h {
                        self.d[yy as usize * self.w + xx as usize] = v;
                    }
                }
            }
        }
    }
    fn walk(
        &mut self,
        r: &mut Rng,
        mut p: (f32, f32),
        mut hd: f32,
        mut w: f32,
        steps: usize,
        step: f32,
        jitter: f32,
    ) {
        for _ in 0..steps {
            hd += r.range(-jitter, jitter) * 1.7;
            let n = (p.0 + hd.cos() * step, p.1 + hd.sin() * step);
            self.line(p, n, w, 1.0);
            p = n;
            if r.f() < 0.06 && w > 1.0 {
                w *= 0.8;
                let h2 = hd + r.range(-1.2, 1.2);
                self.walk(r, p, h2, w * 0.75, steps / 2, step, jitter);
            }
        }
    }
}

pub struct Sample {
    px: f32,
    py: f32,
    pub grain: f32,
    pub skin: f32,
    pub svein: f32,
}

pub struct Scene {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub r: usize,
    pub samples: Vec<Sample>,
    pub veins: Map,
    pub lut: Vec<[u8; CW * CH]>,
    pub ph: Vec<f32>,
    pub rnd: Vec<f32>,
}

fn glyphs() -> Vec<[u8; CW * CH]> {
    fn raster<F: Font>(font: &F) -> Vec<[u8; CW * CH]> {
        let upm = font.units_per_em().unwrap_or(1000.0);
        let scale = PxScale::from(14.0 * font.height_unscaled() / upm);
        let base = font.ascent_unscaled() * 14.0 / upm;
        (0..128u8)
            .map(|code| {
                let mut g = [0u8; CW * CH];
                let glyph = font
                    .glyph_id(code as char)
                    .with_scale_and_position(scale, ab_glyph::point(1.0, base));
                if let Some(o) = font.outline_glyph(glyph) {
                    let b = o.px_bounds();
                    o.draw(|x, y, v| {
                        let (x, y) = (b.min.x as i32 + x as i32, b.min.y as i32 + y as i32);
                        if x >= 0 && y >= 0 && x < CW as i32 && y < CH as i32 {
                            g[y as usize * CW + x as usize] = (v * 255.0) as u8;
                        }
                    });
                }
                g
            })
            .collect()
    }
    for p in [
        "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf",
    ] {
        if let Ok(f) = std::fs::read(p)
            .map_err(|_| ())
            .and_then(|d| FontVec::try_from_vec(d).map_err(|_| ()))
        {
            return raster(&f);
        }
    }
    let defs = FontDefinitions::default();
    raster(&FontRef::try_from_slice(&defs.font_data["Hack"].font).expect("font"))
}

impl Scene {
    pub fn new(width: usize, height: usize) -> Self {
        let (c, r) = ((width / CW).max(1), (height / CH).max(1));
        let (w, h) = (c * CW, r * CH);
        let (ex, ey, er) = (w as f32 / 2.0, h as f32 / 2.0, 360.0 * h as f32 / 704.0);
        let mut g = Rng(13);
        let mut veins = Map::new(360, 360);
        for _ in 0..56 {
            let a = g.range(0.0, TAU);
            let rad = 180.0 * g.range(0.92, 1.0);
            let (hd, wd, k) = (
                a + 3.14159 + g.range(-0.5, 0.5),
                g.range(1.5, 3.0),
                g.range(16.0, 34.0),
            );
            veins.walk(
                &mut g,
                (180.0 + a.cos() * rad, 180.0 + a.sin() * rad),
                hd,
                wd,
                k as usize,
                4.0,
                0.28,
            );
        }
        let (mut cracks, mut under) = (Map::new(c * 2, r * 2), Map::new(c * 2, r * 2));
        for _ in 0..22 {
            let p = (g.range(0.0, (c * 2) as f32), g.range(0.0, (r * 2) as f32));
            let (hd, wd, k) = (g.range(0.0, TAU), g.range(1.0, 2.5), g.range(15.0, 45.0));
            cracks.walk(&mut g, p, hd, wd, k as usize, 3.0, 0.55);
        }
        for _ in 0..26 {
            let a = g.range(0.0, TAU);
            let p = (
                (ex + a.cos() * er * 0.95) / 4.5,
                (ey + a.sin() * er * 0.95) / 8.0,
            );
            let k = g.range(20.0, 45.0);
            under.walk(&mut g, p, a, 2.0, k as usize, 4.0, 0.25);
        }
        let (nw, nh) = (c * 2 / 6 + 2, r * 2 / 6 + 2);
        let noise = Map {
            w: nw,
            h: nh,
            d: (0..nw * nh).map(|_| g.f()).collect(),
        };
        let mut samples = Vec::with_capacity(c * r * 4);
        for sy in 0..r * 2 {
            for sx in 0..c * 2 {
                let (px, py) = ((sx as f32 + 0.5) * 4.5, (sy as f32 + 0.5) * 8.0);
                let (fx, fy) = (sx as f32 / 6.0, sy as f32 / 6.0);
                let (tx, ty) = (fx.fract(), fy.fract());
                let big = (noise.at(fx, fy) * (1.0 - tx) + noise.at(fx + 1.0, fy) * tx)
                    * (1.0 - ty)
                    + (noise.at(fx, fy + 1.0) * (1.0 - tx) + noise.at(fx + 1.0, fy + 1.0) * tx)
                        * ty;
                let pore = g.f();
                let mut crease = 0.0;
                for k in 0..9 {
                    let (dir, off) = if k < 5 {
                        (-1.0, 0.62 + 0.11 * k as f32)
                    } else {
                        (1.0, 0.6 + 0.12 * (k - 5) as f32)
                    };
                    let yy = ey + dir * er * off * (1.0 - ((px - ex) / (er * 1.05)).powi(2) * 0.35);
                    crease += gauss((py - yy) / 4.5) * (0.6 + 0.4 * (px * 0.02 + k as f32).sin());
                }
                let fall = (1.35 - ((px - ex) / 540.0).hypot((py - ey) / 460.0)).clamp(0.35, 1.0);
                let skin = (0.5 + 0.25 * big + if pore > 0.86 { 0.12 } else { 0.0 }
                    - 0.18 * crease)
                    * fall
                    * (1.0 - 0.95 * cracks.at(sx as f32, sy as f32))
                    * (1.0 - 0.5 * under.at(sx as f32, sy as f32))
                    * 0.5;
                samples.push(Sample {
                    px,
                    py,
                    grain: 0.78 + 0.22 * pore,
                    skin,
                    svein: under.at(sx as f32, sy as f32),
                });
            }
        }
        let ph = (0..c * r).map(|_| g.f()).collect();
        let rnd = (0..64 * r).map(|_| g.f()).collect();
        Scene {
            w,
            h,
            c,
            r,
            samples,
            veins,
            lut: glyphs(),
            ph,
            rnd,
        }
    }
}

#[derive(Default)]
pub struct Params {
    pub t: f32,
    pub mouse: (f32, f32),
    pub yaw: f32,
    pub pitch: f32,
    pub pr: f32,
    pub pu: f32,
    pub open: f32,
    pub glitch: f32,
    pub iris_style: usize,
    pub pupil_style: usize,
    pub iris: f32,
    pub complexity: f32,
    pub fibres: f32,
    pub rings: f32,
    pub rotation: f32,
    pub drift: f32,
    pub veins: f32,
    pub spread: f32,
    pub vpulse: f32,
    pub vglow: f32,
    pub glow: f32,
    pub distortion: f32,
    pub sparks: f32,
    pub spark_gain: f32,
    pub base: [f32; 3],
    pub inner: [f32; 3],
    pub outer: [f32; 3],
    pub sclera: [f32; 3],
}

fn pupil_shape(style: usize, phi: f32) -> f32 {
    let (s, c) = (phi.sin().abs(), phi.cos().abs());
    match style {
        1 => ((c / 0.30).powf(0.68) + (s / 2.25).powf(0.68)).powf(-1.0 / 0.68) / 0.88,
        2 => 0.24 + 0.76 * c.powf(0.72),
        3 => 0.70 + 0.30 * (0.5 + 0.5 * (phi * 8.0).cos()),
        4 => 1.0 / (c + s).max(1.0),
        5 => 0.34 + 0.66 * c.max(s).powi(5),
        _ => 1.0,
    }
}

fn cell(sc: &Scene, p: &Params, i: usize, j: usize) -> (u8, [f32; 3]) {
    let (ex, ey, er) = (
        sc.w as f32 / 2.0,
        sc.h as f32 / 2.0,
        360.0 * sc.h as f32 / 704.0,
    );
    let (cy, sy, cp, sp) = (p.yaw.cos(), p.yaw.sin(), p.pitch.cos(), p.pitch.sin());
    let (iris, pup) = (p.iris, p.pr * p.iris);
    let (mut l, mut k, mut icount, mut scount, mut irgb) = (0.0, 0.0, 0.0f32, 0.0, [0.0f32; 3]);
    let (mut open_n, mut th_sum) = (0.0, 0.0);
    for n in 0..4 {
        let s = &sc.samples[(j * 2 + n / 2) * sc.c * 2 + i * 2 + n % 2];
        let (px, py) = (s.px, s.py);
        let shape = clamp(1.0 - ((px - ex) / (er * 0.86)).clamp(-1.0, 1.0).powi(2)).powf(0.85);
        let up = ey - er * 0.5 * shape * (0.06 + 0.94 * p.open) - 4.0;
        let lo = (ey + er * 0.36 * shape * (0.2 + 0.8 * p.open) + 3.0).max(up + 1.0);
        let in_hw = (px - ex).abs() < er * 0.86;
        let opening = py > up && py < lo && in_hw;
        let (ux, uy) = ((px - ex) / er, (py - ey) / er);
        let rr = ux * ux + uy * uy;
        let nz = (1.0 - rr).max(0.0).sqrt();
        let (x1, z1) = (ux * cy - nz * sy, ux * sy + nz * cy);
        let (y2, z2) = (uy * cp - z1 * sp, uy * sp + z1 * cp);
        let th = z2.clamp(-1.0, 1.0).acos();
        th_sum += th;
        if opening {
            open_n += 1.0;
        }
        let (mut lum, mut red);
        if opening && rr < 1.0 {
            let phi = y2.atan2(x1);
            let sth = th.sin();
            let wob =
                1.0 + 0.07 * (phi * 5.0 + p.t * 6.3).sin() + 0.045 * (phi * 9.0 - p.t * 9.1).sin();
            let rn = sth / (pup.sin() * pupil_shape(p.pupil_style, phi)) / wob;
            let inpup = rn < 1.0 && th < iris;
            lum = 0.0;
            red = 0.0;
            if !inpup {
                let n_ = 359.0;
                let raw = sc.veins.at(
                    (sth * phi.cos() * 0.5 + 0.5) * n_,
                    (sth * phi.sin() * 0.5 + 0.5) * n_,
                );
                let wave = 0.78 + 0.22 * (p.t * (2.1 + p.vpulse * 2.8) + raw * 5.0).sin();
                let vein = smooth((raw - (0.30 - 0.105 * p.spread)) / 0.42)
                    * smooth((th - 0.46) / 0.35)
                    * (0.6 + 0.55 * p.pu)
                    * p.veins
                    * (1.0 + (wave - 1.0) * p.vpulse / 2.0);
                let mut rim = 0.0;
                if th < iris {
                    let a = phi + p.t * p.rotation + (phi * 6.0 + p.t * 9.0).sin() * p.distortion;
                    let tw =
                        (0.25 * (p.t * 1.7).sin() + 0.9 * (p.pr - 0.36)) * clamp(1.0 - th / iris);
                    let wav = match p.iris_style {
                        1 => ((a + tw) * 13.0 + 3.2 * (a * 3.0 + th * 5.0).sin() + th * 27.0
                            - p.pr * 8.0)
                            .sin(),
                        2 => (a * 17.0 + 2.8 * (a * 5.0).sin() + th * 23.0).sin(),
                        3 => (0.68 * (a * 30.0 + 0.7 * (a * 6.0).sin()).sin()
                            + 0.32 * (th * 48.0 + a * 2.0).sin())
                        .clamp(-1.0, 1.0),
                        4 => (a * 11.0 + th * 31.0 + 1.8 * (a * 4.0).sin()).sin(),
                        5 => (a * 9.0 + 1.2 * (a * 3.0).sin() + th * 13.0).sin(),
                        6 => (a * 22.0 + 1.4 * (a * 7.0).sin() + th * 17.0).sin(),
                        7 => (a * 7.0 + th * 38.0 + 2.4 * (a * 2.0 + th * 5.0).sin()).sin(),
                        8 => (a * 5.0 + th * 54.0 + 3.0 * (a * 3.0 - th * 8.0).sin()).sin(),
                        _ => {
                            ((a + tw) * 70.0 + 3.0 * (a * 9.0).sin() + th * 8.0 - p.pr * 6.0).sin()
                        }
                    };
                    let fine = 0.5
                        + 0.5
                            * (a * 46.0 * p.complexity
                                + th * 18.0 * p.complexity
                                + 1.8 * (a * 7.0 + th * 11.0).sin())
                            .sin();
                    let mix = 0.21 * p.fibres;
                    let fib = clamp((0.5 + 0.5 * wav) * (1.0 - mix) + fine * mix);
                    let q = clamp((th - pup) / (iris - pup));
                    let ring = 0.5
                        + 0.5 * (q * (7.0 + 7.0 * p.complexity) * TAU + p.t * p.drift * 2.0).sin();
                    let il = (0.38 + 0.62 * fib)
                        * (0.65 + 0.5 * gauss((q - 0.35) / 0.25))
                        * (1.0 + (ring - 0.5) * 0.31 * p.rings)
                        * (1.0 - 0.75 * smooth((th - (iris - 0.05)) / 0.05));
                    lum = il;
                    red = 0.7 + 0.3 * fib;
                    rim = gauss((rn - 1.16) / 0.16) * (0.7 + 0.5 * p.pu) * p.glow;
                    icount += 1.0;
                    let (e, light) = (smooth(q), clamp(0.35 + 0.95 * il));
                    for m in 0..3 {
                        irgb[m] += (p.inner[m] * (1.0 - e) + p.outer[m] * e) * light;
                    }
                } else {
                    lum = 0.98 * (0.55 + 0.45 * nz.sqrt()) * s.grain * (1.0 - 0.45 * vein);
                    red = clamp(vein * 1.8 + 0.08);
                    scount += 1.0;
                }
                lum = clamp(lum + 0.95 * rim + (vein * (0.08 + 0.16 * p.vglow)).clamp(0.0, 0.42));
                red = clamp(red + 0.95 * rim);
            }
            let h1 = (-(((px - (ex - 72.0)) / 20.0).powi(2) + ((py - (ey - 56.0)) / 16.0).powi(2)))
                .exp();
            let (gx, gy) = (
                px - (ex + (p.mouse.0 - ex) * 0.18),
                py - (ey + (p.mouse.1 - ey) * 0.18),
            );
            let hl = h1 + 0.75 * (-(gx * gx + gy * gy) / 49.0).exp();
            lum = clamp(lum + hl * 0.95) * (1.0 - 0.75 * clamp(1.0 - (py - up) / 65.0).powf(1.6));
            red *= 1.0 - clamp(hl);
        } else {
            let dist = (py - up).abs().min((py - lo).abs());
            lum = s.skin * clamp(0.45 + dist / 90.0);
            red = clamp(0.35 + 0.4 * (-dist / 26.0).exp() + s.svein * (0.5 + 0.5 * p.pu));
        }
        if in_hw && ((py - up).abs() < 3.5 || (py - lo).abs() < 3.0) {
            lum = 0.06;
        }
        l += lum * 0.25;
        k += red * 0.25;
    }
    let l = clamp(l).powf(0.85);
    let k = clamp(k);
    let mut ch = if l > 0.06 {
        RAMP[((l * 12.0) as usize).min(11)]
    } else {
        b' '
    };
    let bright = clamp(0.45 + 0.9 * l);
    let mut col = [0.0; 3];
    for m in 0..3 {
        let mut v = ([0.97, 0.94, 0.88][m] * (1.0 - k) + p.base[m] * k) * bright;
        if icount > 0.0 {
            v = v * (1.0 - icount / 4.0) + irgb[m] / 4.0 * bright;
        }
        col[m] = v * (1.0 - scount / 4.0) + p.sclera[m] * bright * scount / 4.0;
    }
    let ph = sc.ph[j * sc.c + i];
    if p.sparks > 0.02
        && ph > 0.997 - 0.035 * p.sparks
        && open_n > 1.4
        && th_sum / 4.0 < iris * 1.25
    {
        ch = SCR[(ph * 97.0 + p.t * 53.0) as usize % SCR.len()];
        for v in &mut col {
            *v = clamp(*v + p.spark_gain * 0.45);
        }
    }
    (ch, col)
}

pub fn render(sc: &Scene, p: &Params, out: &mut Vec<Color32>) {
    let mut cells: Vec<(u8, [f32; 3])> = (0..sc.c * sc.r)
        .into_par_iter()
        .map(|n| cell(sc, p, n % sc.c, n / sc.c))
        .collect();
    if p.glitch > 0.05 {
        let g = p.glitch;
        for (j, row) in cells.chunks_mut(sc.c).enumerate() {
            let rnd = sc.rnd[((p.t * 23.0) as usize % 64) * sc.r + j];
            if rnd <= 1.0 - 0.35 * g {
                continue;
            }
            let shift = (((rnd * 97.0) as i32 % 15 - 7) as f32 * (1.0 + 2.0 * g)) as i32;
            let old = row.to_vec();
            for i in 0..sc.c {
                row[i] = old[(i as i32 - shift).rem_euclid(sc.c as i32) as usize];
                let ph = sc.ph[j * sc.c + i];
                if ph > 1.0 - 0.25 * g {
                    row[i].0 = SCR[(ph * 91.0 + p.t * 30.0) as usize % SCR.len()];
                }
            }
        }
    }
    out.resize(sc.w * sc.h, Color32::BLACK);
    out.par_chunks_mut(sc.w * CH)
        .zip(cells.par_chunks(sc.c))
        .for_each(|(band, row)| {
            for (i, (ch, col)) in row.iter().enumerate() {
                let glyph = &sc.lut[*ch as usize];
                for y in 0..CH {
                    for x in 0..CW {
                        let v = glyph[y * CW + x] as f32;
                        band[y * sc.w + i * CW + x] = Color32::from_rgb(
                            (v * col[0]) as u8,
                            (v * col[1]) as u8,
                            (v * col[2]) as u8,
                        );
                    }
                }
            }
        });
}
