#version 440
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 frag;
layout(std140, binding = 0) uniform buf {
    mat4 qt_Matrix; float qt_Opacity;
    float t, yaw, pitch, pr, pu, open_, iris, complexity, fibres, rings, spin, drift;
    float veins, spread, vpulse, vglow, glow;
    int iris_style, pupil_style;
    float glitch, distortion, sparks, spark_gain;
    vec2 gridSize, mouse;
    vec3 base, inner_, outer_, sclera;
};
layout(binding = 1) uniform sampler2D samples;
layout(binding = 2) uniform sampler2D veinmap;
float sat(float x) { return clamp(x, 0.0, 1.0); }
float gauss(float x) { return exp(-x * x); }
float smoothv(float x) { x = sat(x); return x * x * (3.0 - 2.0 * x); }
float pupil_shape(float phi) {
    float s = abs(sin(phi)), c = abs(cos(phi));
    if (pupil_style == 1) return pow(pow(c / 0.30, 0.68) + pow(s / 2.25, 0.68), -1.0 / 0.68) / 0.88;
    if (pupil_style == 2) return 0.24 + 0.76 * pow(c, 0.72);
    if (pupil_style == 3) return 0.70 + 0.30 * (0.5 + 0.5 * cos(phi * 8.0));
    if (pupil_style == 4) return 1.0 / max(c + s, 1.0);
    if (pupil_style == 5) return 0.34 + 0.66 * pow(max(c, s), 5.0);
    return 1.0;
}
float iris_wave(float a, float th, float tw) {
    if (iris_style == 1) return sin((a + tw) * 13.0 + 3.2 * sin(a * 3.0 + th * 5.0) + th * 27.0 - pr * 8.0);
    if (iris_style == 2) return sin(a * 17.0 + 2.8 * sin(a * 5.0) + th * 23.0);
    if (iris_style == 3) return clamp(0.68 * sin(a * 30.0 + 0.7 * sin(a * 6.0)) + 0.32 * sin(th * 48.0 + a * 2.0), -1.0, 1.0);
    if (iris_style == 4) return sin(a * 11.0 + th * 31.0 + 1.8 * sin(a * 4.0));
    if (iris_style == 5) return sin(a * 9.0 + 1.2 * sin(a * 3.0) + th * 13.0);
    if (iris_style == 6) return sin(a * 22.0 + 1.4 * sin(a * 7.0) + th * 17.0);
    if (iris_style == 7) return sin(a * 7.0 + th * 38.0 + 2.4 * sin(a * 2.0 + th * 5.0));
    if (iris_style == 8) return sin(a * 5.0 + th * 54.0 + 3.0 * sin(a * 3.0 - th * 8.0));
    return sin((a + tw) * 70.0 + 3.0 * sin(a * 9.0) + th * 8.0 - pr * 6.0);
}

float hash(vec2 v) { return fract(sin(dot(v, vec2(12.9898, 78.233))) * 43758.5453); }

void main() {
    ivec2 grid = ivec2(gridSize);
    ivec2 at = ivec2(floor(qt_TexCoord0 * gridSize));
    int i = at.x, j = at.y;
    float row = glitch > 0.05 ? hash(vec2(float(j), floor(mod(t * 23.0, 64.0)))) : 0.0;
    bool band = glitch > 0.05 && row > 1.0 - 0.35 * glitch;
    if (band) {
        int shift = int(float(int(row * 97.0) % 15 - 7) * (1.0 + 2.0 * glitch));
        i = (i - shift + grid.x * 64) % grid.x;
    }
    vec2 size = vec2(grid) * vec2(9.0, 16.0), e_ = size / 2.0;
    float er = 360.0 * size.y / 704.0, pup = pr * iris;
    float l = 0.0, k = 0.0, icount = 0.0, scount = 0.0, open_n = 0.0, th_sum = 0.0;
    vec3 irgb = vec3(0.0);
    for (int n = 0; n < 4; n++) {
        ivec2 sp = ivec2(i * 2 + n % 2, j * 2 + n / 2);
        vec3 s = texture(samples, (vec2(sp) + 0.5) / (gridSize * 2.0)).rgb;
        vec2 p = (vec2(sp) + 0.5) * vec2(4.5, 8.0);
        float xr = clamp((p.x - e_.x) / (er * 0.86), -1.0, 1.0);
        float shape = pow(sat(1.0 - xr * xr), 0.85);
        float up = e_.y - er * 0.5 * shape * (0.06 + 0.94 * open_) - 4.0;
        float lo = max(e_.y + er * 0.36 * shape * (0.2 + 0.8 * open_) + 3.0, up + 1.0);
        bool in_hw = abs(p.x - e_.x) < er * 0.86;
        bool opening = p.y > up && p.y < lo && in_hw;
        vec2 u = (p - e_) / er;
        float rr = dot(u, u), nz = sqrt(max(1.0 - rr, 0.0));
        float x1 = u.x * cos(yaw) - nz * sin(yaw), z1 = u.x * sin(yaw) + nz * cos(yaw);
        float y2 = u.y * cos(pitch) - z1 * sin(pitch), z2 = u.y * sin(pitch) + z1 * cos(pitch);
        float th = acos(clamp(z2, -1.0, 1.0));
        th_sum += th;
        if (opening) open_n += 1.0;
        float lum = 0.0, red = 0.0;
        if (opening && rr < 1.0) {
            float phi = atan(y2, x1), sth = sin(th);
            float wob = 1.0 + 0.07 * sin(phi * 5.0 + t * 6.3) + 0.045 * sin(phi * 9.0 - t * 9.1);
            float rn = sth / (sin(pup) * pupil_shape(phi)) / wob;
            if (!(rn < 1.0 && th < iris)) {
                ivec2 v = ivec2(clamp((sth * vec2(cos(phi), sin(phi)) * 0.5 + 0.5) * 359.0, 0.0, 359.0));
                float raw = texture(veinmap, (vec2(v) + 0.5) / 360.0).r;
                float wave = 0.78 + 0.22 * sin(t * (2.1 + vpulse * 2.8) + raw * 5.0);
                float vein = smoothv((raw - (0.30 - 0.105 * spread)) / 0.42) * smoothv((th - 0.46) / 0.35)
                    * (0.6 + 0.55 * pu) * veins * (1.0 + (wave - 1.0) * vpulse / 2.0);
                float rim = 0.0;
                if (th < iris) {
                    float a = phi + t * spin + sin(phi * 6.0 + t * 9.0) * distortion;
                    float tw = (0.25 * sin(t * 1.7) + 0.9 * (pr - 0.36)) * sat(1.0 - th / iris);
                    float fine = 0.5 + 0.5 * sin(a * 46.0 * complexity + th * 18.0 * complexity + 1.8 * sin(a * 7.0 + th * 11.0));
                    float fib = sat(mix(0.5 + 0.5 * iris_wave(a, th, tw), fine, 0.21 * fibres));
                    float q = sat((th - pup) / (iris - pup));
                    float ring = 0.5 + 0.5 * sin(q * (7.0 + 7.0 * complexity) * 6.2831853 + t * drift * 2.0);
                    lum = (0.38 + 0.62 * fib) * (0.65 + 0.5 * gauss((q - 0.35) / 0.25))
                        * (1.0 + (ring - 0.5) * 0.31 * rings) * (1.0 - 0.75 * smoothv((th - (iris - 0.05)) / 0.05));
                    red = 0.7 + 0.3 * fib;
                    rim = gauss((rn - 1.16) / 0.16) * (0.7 + 0.5 * pu) * glow;
                    icount += 1.0;
                    irgb += mix(inner_, outer_, smoothv(q)) * sat(0.35 + 0.95 * lum);
                } else {
                    lum = 0.98 * (0.55 + 0.45 * sqrt(nz)) * s.b * (1.0 - 0.45 * vein);
                    red = sat(vein * 1.8 + 0.08);
                    scount += 1.0;
                }
                lum = sat(lum + 0.95 * rim + clamp(vein * (0.08 + 0.16 * vglow), 0.0, 0.42));
                red = sat(red + 0.95 * rim);
            }
            vec2 h = (p - (e_ - vec2(72.0, 56.0))) / vec2(20.0, 16.0);
            vec2 g = p - (e_ + (mouse - e_) * 0.18);
            float hl = exp(-dot(h, h)) + 0.75 * exp(-dot(g, g) / 49.0);
            lum = sat(lum + hl * 0.95) * (1.0 - 0.75 * pow(sat(1.0 - (p.y - up) / 65.0), 1.6));
            red *= 1.0 - sat(hl);
        } else {
            float dist = min(abs(p.y - up), abs(p.y - lo));
            lum = s.r * sat(0.45 + dist / 90.0);
            red = sat(0.35 + 0.4 * exp(-dist / 26.0) + s.g * (0.5 + 0.5 * pu));
        }
        if (in_hw && (abs(p.y - up) < 3.5 || abs(p.y - lo) < 3.0)) lum = 0.06;
        l += lum * 0.25;
        k += red * 0.25;
    }
    l = pow(sat(l), 0.85);
    k = sat(k);
    int ramp[12] = int[](32, 46, 96, 58, 45, 61, 43, 42, 35, 37, 38, 64);
    int scr[16] = int[](48, 49, 35, 36, 37, 38, 42, 64, 33, 63, 47, 92, 124, 60, 62, 47);
    int ch = l > 0.06 ? ramp[min(int(l * 12.0), 11)] : 32;
    float bright = sat(0.45 + 0.9 * l);
    vec3 col = mix(vec3(0.97, 0.94, 0.88), base, k) * bright;
    if (icount > 0.0) col = col * (1.0 - icount / 4.0) + irgb / 4.0 * bright;
    col = mix(col, sclera * bright, scount / 4.0);
    float ph = hash(vec2(at) + 0.37);
    int burst[15] = int[](48, 49, 35, 36, 37, 38, 42, 64, 33, 63, 47, 92, 124, 60, 62);
    if (sparks > 0.02 && ph > 0.997 - 0.035 * sparks && open_n > 1.4 && th_sum / 4.0 < iris * 1.25) {
        ch = burst[int(ph * 97.0 + t * 53.0) % 15];
        col = clamp(col + spark_gain * 0.45, 0.0, 1.0);
    }
    if (band && ph > 1.0 - 0.25 * glitch) ch = burst[int(ph * 91.0 + t * 30.0) % 15];
    frag = vec4(col, float(ch) / 255.0);
}
