
# crimson_eye.py -- Interactive real-time 3D ASCII eyeball that follows your mouse

import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Display dimensions (updated dynamically)
W, H = 648, 704

# ASCII character dimensions
CW, CH = 9, 16

R, C = H // CH, W // CW

EX, EY = W / 2.0, H / 2.0
ER = 360.0

RAMP = np.array([ord(c) for c in " .`:-=+*#%&@"], dtype=np.int32)
SCR = np.array([ord(c) for c in "01#$%&*@!?/\\|<>"], dtype=np.int32)

CRIMSON = np.array([1.0, 0.07, 0.12], dtype=np.float32)
BONE = np.array([0.97, 0.94, 0.88], dtype=np.float32)

FRAME_TIME = 1.0 / 60.0

# Profiling statistics
PROFILE_TOTALS = {
    "frames": 0
}



# Numba compiles the full-screen glyph-to-RGB loop to native machine code.
# This avoids NumPy's large temporary/broadcasting overhead at fullscreen sizes.
try:
    from numba import njit, prange

    @njit(parallel=True, cache=False, fastmath=True)
    def _paint_glyphs(glyphs, colours, canvas):
        rows, glyph_h, cols, glyph_w = glyphs.shape

        for r in prange(rows):
            for y in range(glyph_h):
                for c in range(cols):
                    cr = colours[r, c, 0]
                    cg = colours[r, c, 1]
                    cb = colours[r, c, 2]

                    for x in range(glyph_w):
                        value = glyphs[r, y, c, x]
                        canvas[r, y, c, x, 0] = value * cr
                        canvas[r, y, c, x, 1] = value * cg
                        canvas[r, y, c, x, 2] = value * cb

    # Fuse the many iris texture operations into one compiled pass. This
    # avoids allocating a long chain of temporary full-frame NumPy arrays.
    @njit(parallel=True, cache=False, fastmath=True)
    def _iris_pattern(iris_phi, th, tw, pr, style, complexity,
                      fibre_strength, ring_strength, pup, iris, t, drift):
        fib = np.empty_like(th)
        q = np.empty_like(th)
        iris_l = np.empty_like(th)
        iris_red = np.empty_like(th)
        rows, cols = th.shape
        ring_frequency = 7.0 + 7.0 * complexity
        fibre_mix = 0.42 * (fibre_strength / 2.0)
        two_pi = 2.0 * np.pi

        for r in prange(rows):
            for c in range(cols):
                a = iris_phi[r, c]
                angle = th[r, c]
                twist = tw[r, c]

                if style == 1:  # Bloodfire
                    f = 0.5 + 0.5 * np.sin(
                        (a + twist) * 13.0
                        + 3.2 * np.sin(a * 3.0 + angle * 5.0)
                        + angle * 27.0 - pr * 8.0
                    )
                elif style == 2:  # Fractured
                    f = 0.5 + 0.5 * np.sin(
                        a * 17.0 + 2.8 * np.sin(a * 5.0) + angle * 23.0
                    )
                elif style == 3:  # Circuit
                    spokes = np.sin(a * 30.0 + 0.7 * np.sin(a * 6.0))
                    rings = np.sin(angle * 48.0 + a * 2.0)
                    f = min(1.0, max(0.0, 0.5 + 0.34 * spokes + 0.16 * rings))
                elif style == 4:  # Crystal
                    f = 0.5 + 0.5 * np.sin(
                        a * 11.0 + angle * 31.0 + 1.8 * np.sin(a * 4.0)
                    )
                elif style == 5:  # Soft radial
                    f = 0.5 + 0.5 * np.sin(
                        a * 9.0 + 1.2 * np.sin(a * 3.0) + angle * 13.0
                    )
                elif style == 6:  # Starburst
                    f = 0.5 + 0.5 * np.sin(
                        a * 22.0 + 1.4 * np.sin(a * 7.0) + angle * 17.0
                    )
                elif style == 7:  # Spiral
                    f = 0.5 + 0.5 * np.sin(
                        a * 7.0 + angle * 38.0
                        + 2.4 * np.sin(a * 2.0 + angle * 5.0)
                    )
                elif style == 8:  # Void
                    f = 0.5 + 0.5 * np.sin(
                        a * 5.0 + angle * 54.0
                        + 3.0 * np.sin(a * 3.0 - angle * 8.0)
                    )
                else:  # Natural
                    f = 0.5 + 0.5 * np.sin(
                        (a + twist) * 70.0 + 3.0 * np.sin(a * 9.0)
                        + angle * 8.0 - pr * 6.0
                    )

                fine = 0.5 + 0.5 * np.sin(
                    a * (46.0 * complexity)
                    + angle * (18.0 * complexity)
                    + 1.8 * np.sin(a * 7.0 + angle * 11.0)
                )
                f = min(1.0, max(0.0, f * (1.0 - fibre_mix) + fine * fibre_mix))
                fib[r, c] = f

                radial = min(1.0, max(0.0, (angle - pup) / (iris - pup)))
                q[r, c] = radial
                light = (0.38 + 0.62 * f) * (
                    0.65 + 0.5 * np.exp(-(((radial - 0.35) / 0.25) ** 2))
                )
                ring = 0.5 + 0.5 * np.sin(
                    radial * ring_frequency * two_pi + t * drift * 2.0
                )
                light *= 1.0 + (ring - 0.5) * 0.62 * (ring_strength / 2.0)
                limb_x = min(1.0, max(0.0, (angle - (iris - 0.05)) / 0.05))
                limb = limb_x * limb_x * (3.0 - 2.0 * limb_x)
                light *= 1.0 - 0.75 * limb
                iris_l[r, c] = light
                iris_red[r, c] = 0.7 + 0.3 * f
                

        return fib, q, iris_l, iris_red

    @njit(parallel=True, cache=False, fastmath=True)
    def _cells(L, Rd, th, q, iris_l, opening, inball, inpup, iris,
               ramp, bone, crimson, inner, outer, sclera):
        rows, cols = L.shape[0] // 2, L.shape[1] // 2
        G = np.empty((rows, cols), np.int32)
        col = np.empty((rows, cols, 3), np.float32)
        n = len(ramp)

        for r in prange(rows):
            for c in range(cols):
                lsum = 0.0
                rsum = 0.0
                icount = 0
                scount = 0
                ir = 0.0
                ig = 0.0
                ib = 0.0
                for y in range(2 * r, 2 * r + 2):
                    for x in range(2 * c, 2 * c + 2):
                        lsum += L[y, x]
                        rsum += Rd[y, x]
                        if not (opening[y, x] and inball[y, x]):
                            continue
                        if th[y, x] >= iris:
                            scount += 1
                        elif not inpup[y, x]:
                            icount += 1
                            e = min(1.0, max(0.0, q[y, x]))
                            e = e * e * (3.0 - 2.0 * e)
                            light = min(1.0, max(0.0, 0.35 + 0.95 * iris_l[y, x]))
                            ir += (inner[0] * (1.0 - e) + outer[0] * e) * light
                            ig += (inner[1] * (1.0 - e) + outer[1] * e) * light
                            ib += (inner[2] * (1.0 - e) + outer[2] * e) * light

                lc = min(1.0, max(0.0, lsum * 0.25)) ** 0.85
                k = min(1.0, max(0.0, rsum * 0.25))
                G[r, c] = ramp[min(n - 1, int(lc * n))] if lc > 0.06 else 32
                bright = min(1.0, max(0.0, 0.45 + 0.9 * lc))
                icov = icount * 0.25
                scov = scount * 0.25
                for i in range(3):
                    v = (bone[i] * (1.0 - k) + crimson[i] * k) * bright
                    if icount:
                        total = ir if i == 0 else (ig if i == 1 else ib)
                        v = v * (1.0 - icov) + total / icount * bright * icov
                    col[r, c, i] = v * (1.0 - scov) + sclera[i] * bright * scov

        return G, col

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def bump(t, t0, w):
    return np.exp(-(((t - t0) / w) ** 2))


def _get_font(ch_size):
    for name in (
        "DejaVuSansMono-Bold.ttf",
        "consolab.ttf",
        "courbd.ttf",
        "lucon.ttf"
    ):
        try:
            return ImageFont.truetype(name, ch_size - 2)
        except Exception:
            continue

    return ImageFont.load_default()


def _build_lut(cw, ch):
    font = _get_font(ch)
    # Store glyph pixels as 8-bit integers instead of normalized float32.
    # This reduces the lookup table's memory use by 75%.
    lut = np.zeros((128, ch, cw), dtype=np.uint8)

    for code in range(33, 127):
        im = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im).text(
            (1, 0),
            chr(code),
            fill=255,
            font=font
        )
        lut[code] = np.asarray(im, dtype=np.uint8)

    return lut


def _veins(rng, n=56, size=360):
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)

    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        r = size * 0.5 * rng.uniform(0.92, 1.0)

        x = size / 2 + np.cos(ang) * r
        y = size / 2 + np.sin(ang) * r

        hd = ang + np.pi + rng.normal(0, 0.35)
        w = rng.uniform(1.5, 3.0)

        stack = [(x, y, hd, w, rng.integers(16, 34))]

        while stack:
            x, y, hd, w, k = stack.pop()

            for _ in range(int(k)):
                hd += rng.normal(0, 0.28)

                nx = x + np.cos(hd) * 4
                ny = y + np.sin(hd) * 4

                d.line(
                    [(x, y), (nx, ny)],
                    fill=int(255 * min(1, w / 2.2)),
                    width=max(1, int(w))
                )

                x, y = nx, ny
                w *= 0.97

                if np.hypot(
                    x - size / 2,
                    y - size / 2
                ) < size * 0.2:
                    break

                if rng.random() < 0.07 and w > 1.0:
                    stack.append((
                        x,
                        y,
                        hd + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0),
                        w * 0.75,
                        k * 0.65
                    ))

    return np.asarray(im, np.float32) / 255.0


def setup():
    rng = np.random.default_rng(13)

    veins = _veins(rng)
    lut = _build_lut(CW, CH)

    sy, sx = np.mgrid[
        0: R * 2,
        0: C * 2
    ].astype(np.float32)

    px = (sx + 0.5) * (CW / 2.0)
    py = (sy + 0.5) * (CH / 2.0)

    # Precompute static eyeball sphere geometry
    ux = (px - EX) / ER
    uy = (py - EY) / ER

    rr = ux * ux + uy * uy
    inball = rr < 1.0

    nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    scl = 0.98 * (0.55 + 0.45 * (nz ** 0.5))

    hw = ER * 0.86

    xr = np.clip((px - EX) / hw, -1.0, 1.0)
    shape = np.clip(1.0 - xr * xr, 0.0, 1.0) ** 0.85

    in_hw = np.abs(px - EX) < hw

    # Skin base textures
    n1 = rng.random((
        R * 2 // 6 + 2,
        C * 2 // 6 + 2
    )).astype(np.float32)

    big = np.asarray(
        Image.fromarray((n1 * 255).astype(np.uint8)).resize(
            (C * 2, R * 2),
            Image.BILINEAR
        ),
        np.float32
    ) / 255.0

    pores = rng.random((R * 2, C * 2)).astype(np.float32)

    crease = np.zeros((R * 2, C * 2), np.float32)

    for k in range(9):
        up = k < 5

        off = (
            (0.62 + 0.11 * k)
            if up
            else (0.6 + 0.12 * (k - 5))
        )

        yy_ = EY + (-1 if up else 1) * ER * off * (
            1.0 - ((px - EX) / (ER * 1.05)) ** 2 * 0.35
        )

        crease += (
            np.exp(-(((py - yy_) / 4.5) ** 2))
            * (0.6 + 0.4 * np.sin(px * 0.02 + k))
        )

    # Cracks
    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)

    for _ in range(22):
        x = rng.uniform(0, C * 2)
        y = rng.uniform(0, R * 2)

        hd = rng.uniform(0, 2 * np.pi)
        w = rng.uniform(1.0, 2.5)

        for _ in range(int(rng.integers(15, 45))):
            hd += rng.normal(0, 0.55)

            nx = x + np.cos(hd) * 3
            ny = y + np.sin(hd) * 3

            d.line(
                [(x, y), (nx, ny)],
                fill=255,
                width=max(1, int(w))
            )

            x, y = nx, ny

            if rng.random() < 0.06:
                hd += rng.choice([-1, 1]) * 1.2

    cracks = np.asarray(im, np.float32) / 255.0

    # Under-skin veins
    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)

    for _ in range(26):
        ang = rng.uniform(0, 2 * np.pi)

        x = (
            EX + np.cos(ang) * ER * 0.95
        ) / (CW / 2.0)

        y = (
            EY + np.sin(ang) * ER * 0.95
        ) / (CH / 2.0)

        hd = ang + rng.normal(0, 0.3)

        for _ in range(int(rng.integers(20, 45))):
            hd += rng.normal(0, 0.25)

            nx = x + np.cos(hd) * 4
            ny = y + np.sin(hd) * 4

            d.line(
                [(x, y), (nx, ny)],
                fill=255,
                width=2
            )

            x, y = nx, ny

    sveins = np.asarray(im, np.float32) / 255.0

    # Precompute static skin darkening
    skin_base = (
        0.5
        + 0.25 * big
        + 0.12 * (pores > 0.86)
        - 0.18 * crease
    )

    skin_base *= np.clip(
        1.35 - np.hypot(
            (px - EX) / 540.0,
            (py - EY) / 460.0
        ),
        0.35,
        1.0
    )

    skin_base = (
        skin_base
        * (1.0 - 0.95 * cracks)
        * (1.0 - 0.5 * sveins)
        * 0.5
    )

    # Static lash x-offsets
    lash_xk = EX - hw * 0.92 + np.arange(38) * (
        hw * 1.84 / 37.0
    )

    lash_sk = np.clip(
        1.0 - ((lash_xk - EX) / hw) ** 2,
        0.0,
        1.0
    ) ** 0.85

    lash_dirx = (lash_xk - EX) / hw * 0.8

    return dict(
        lut=lut,
        veins=veins,
        px=px,
        py=py,
        ux=ux,
        uy=uy,
        inball=inball,
        nz=nz,
        scl=scl,
        grain=0.78 + 0.22 * pores,
        hw=hw,
        shape=shape,
        in_hw=in_hw,
        skin_base=skin_base,
        sveins=sveins,
        lash_xk=lash_xk,
        lash_sk=lash_sk,
        lash_dirx=lash_dirx,
        ph=rng.random((R, C)).astype(np.float32),
        rnd=rng.random((64, R)).astype(np.float32),

        # Reuse the RGB output buffer between frames. It is recreated by
        # setup() whenever the renderer is resized.
        canvas=np.empty((R, CH, C, CW, 3), dtype=np.uint8),

        gx=EX,
        gy=EY,
    )


def resize_renderer(width, height):
    global W, H, R, C, EX, EY, ER

    # Keep dimensions aligned with ASCII character cells
    C = max(1, width // CW)
    R = max(1, height // CH)

    W = C * CW
    H = R * CH

    # Update eye geometry
    EX = W / 2.0
    EY = H / 2.0

    # Scale the eyeball relative to screen height
    ER = 360.0 * (H / 704.0)

    print(f"[CRIMSON] Renderer resized: {W}x{H}")

    # Rebuild precomputed rendering geometry
    return setup()

def half(a):
    a = a.astype(np.float32, copy=False)
    return (a[0::2, 0::2] + a[1::2, 0::2]
            + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25

def render_live(t, mx, my, speed, clicks, s, glitch_enabled=True, custom=None):
    custom = custom or {}
    # Profiling helper
    profile_last = time.perf_counter()
    profile_parts = []

    def mark(name):
        nonlocal profile_last

        now = time.perf_counter()

        profile_parts.append((
            name,
            (now - profile_last) * 1000
        ))

        profile_last = now

    px, py = s["px"], s["py"]

    mood = custom.get("_mood", custom.get("mood", "Calm"))
    mood_drive = float(np.clip(custom.get("_mood_drive", 0.0), 0.0, 1.0))
    effect_type = custom.get("_effect_type")
    effect_amount = float(np.clip(custom.get("_effect_amount", 0.0), 0.0, 1.0))
    effects_enabled = bool(custom.get("_effects_enabled", True))
    mood_pupil = {"Calm": 1.0, "Curious": 1.08, "Angry": 0.78,
                  "Scared": 1.28, "Unstable": 1.16}.get(mood, 1.0)
    mood_blink = {"Calm": 0.82, "Curious": 1.0, "Angry": 0.92,
                  "Scared": 1.45, "Unstable": 1.2}.get(mood, 1.0)

    # Smooth gaze lag toward real mouse position
    s["gx"] += (mx - s["gx"]) * 0.28
    s["gy"] += (my - s["gy"]) * 0.28

    yaw = float(np.clip(
        np.arctan2(s["gx"] - EX, 540.0) * 1.25,
        -0.62,
        0.62
    ))

    pitch = float(np.clip(
        np.arctan2(s["gy"] - EY, 540.0) * 1.25,
        -0.48,
        0.48
    ))

    yaw += 0.012 * np.sin(t * 37.0) * np.sin(t * 3.1)

    # Periodic heartbeat + blink + click flinch
    beat_phase = t % 0.85

    pu = float(min(
        np.exp(-((beat_phase - 0.1) / 0.06) ** 2)
        + 0.6 * np.exp(-((beat_phase - 0.26) / 0.05) ** 2),
        1.2
    ))

    blink_rate = float(np.clip(custom.get("blink_rate", 1.0), 0.0, 2.0))
    blink_rate *= 1.0 + (mood_blink - 1.0) * (0.35 + 0.65 * mood_drive)
    if blink_rate > 0.01:
        blink_interval = 4.3 / blink_rate
        blink_t = t % blink_interval
        blink_amount = np.exp(-((blink_t - (blink_interval - 0.30)) / 0.065) ** 2)
    else:
        blink_amount = 0.0

    op = 1.0 - 0.97 * blink_amount

    for tc in clicks:
        op *= 1.0 - 0.78 * np.exp(
            -((t - (tc + 0.04)) / 0.05) ** 2
        )

    op = float(np.clip(op, 0.0, 1.15))

    # Pupil reacts to mouse proximity, speed, and clicks
    d_mouse = np.hypot(mx - EX, my - EY) / ER

    near = np.clip(1.25 - d_mouse, 0.0, 1.0)
    pupil_reactivity = float(np.clip(custom.get("pupil_reactivity", 1.0), 0.0, 2.0))

    pr = (
        0.36
        + 0.08 * np.sin(t * 0.9)
        - 0.15 * near * pupil_reactivity
        + 0.05 * pu
    )

    pr += 0.12 * pupil_reactivity * float(np.clip(
        (speed - 200.0) / 1500.0,
        0.0,
        1.0
    ))

    for tc in clicks:
        pr += 0.22 * np.exp(
            -((t - (tc + 0.2)) / 0.22) ** 2
        )

    pr = float(np.clip(pr * custom.get("pupil", 1.0) * mood_pupil, 0.18, 0.96))

    mark("Gaze + pupil")

    # Rotate eyeball normal
    cyw, syw = np.float32(np.cos(yaw)), np.float32(np.sin(yaw))
    cp, sp = np.float32(np.cos(pitch)), np.float32(np.sin(pitch))

    ux, uy, nz = s["ux"], s["uy"], s["nz"]

    x1 = ux * cyw - nz * syw
    z1 = ux * syw + nz * cyw

    y2 = uy * cp - z1 * sp
    z2 = uy * sp + z1 * cp

    th = np.arccos(np.clip(z2, -1.0, 1.0))
    phi = np.arctan2(y2, x1)

    mark("Sphere rotation")

    IRIS = 0.4 * custom.get("iris", 1.0)
    LIMB = 0.05

    pup = pr * IRIS

    tw_ = float(
        0.25 * np.sin(t * 1.7)
        + 0.9 * (pr - 0.36)
    ) * np.clip(1.0 - th / IRIS, 0.0, 1.0)

    # Animate only the iris texture; gaze, pupil and eye geometry stay stable.
    iris_rotation = float(np.clip(custom.get("rotation_speed", 0.0), 0.0, 2.0))
    pattern_drift = float(np.clip(custom.get("pattern_drift", 0.0), 0.0, 2.0))
    iris_phi = phi + t * iris_rotation
    if effects_enabled and effect_type == "distortion" and effect_amount > 0.0:
        distortion = 0.035 * effect_amount * float(custom.get("effect_intensity", 1.0))
        iris_phi = iris_phi + np.sin(phi * 6.0 + t * 9.0) * distortion

    iris_style = custom.get("iris_style", "Natural")
    iris_style_id = {
        "Natural": 0, "Bloodfire": 1, "Fractured": 2, "Circuit": 3,
        "Crystal": 4, "Soft radial": 5, "Starburst": 6,
        "Spiral": 7, "Void": 8,
    }.get(iris_style, 0)

    detail_complexity = float(np.clip(custom.get("complexity", 1.0), 0.5, 2.0))
    fibre_strength = float(np.clip(custom.get("fibres", 1.0), 0.0, 2.0))
    ring_strength = float(np.clip(custom.get("rings", 0.8), 0.0, 2.0))

    if NUMBA_AVAILABLE:
        fib, q, iris_l, iris_red = _iris_pattern(
            iris_phi, th, tw_, pr, iris_style_id, detail_complexity,
            fibre_strength, ring_strength, pup, IRIS, t, pattern_drift
        )
    else:
        # NumPy fallback for installations without Numba.
        if iris_style == "Bloodfire":
            fib = 0.5 + 0.5 * np.sin((iris_phi + tw_) * 13.0 + 3.2 * np.sin(iris_phi * 3.0 + th * 5.0) + th * 27.0 - pr * 8.0)
        elif iris_style == "Fractured":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 17.0 + 2.8 * np.sin(iris_phi * 5.0) + th * 23.0)
        elif iris_style == "Circuit":
            spokes = np.sin(iris_phi * 30.0 + 0.7 * np.sin(iris_phi * 6.0))
            rings = np.sin(th * 48.0 + iris_phi * 2.0)
            fib = np.clip(0.5 + 0.34 * spokes + 0.16 * rings, 0.0, 1.0)
        elif iris_style == "Crystal":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 11.0 + th * 31.0 + 1.8 * np.sin(iris_phi * 4.0))
        elif iris_style == "Soft radial":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 9.0 + 1.2 * np.sin(iris_phi * 3.0) + th * 13.0)
        elif iris_style == "Starburst":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 22.0 + 1.4 * np.sin(iris_phi * 7.0) + th * 17.0)
        elif iris_style == "Spiral":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 7.0 + th * 38.0 + 2.4 * np.sin(iris_phi * 2.0 + th * 5.0))
        elif iris_style == "Void":
            fib = 0.5 + 0.5 * np.sin(iris_phi * 5.0 + th * 54.0 + 3.0 * np.sin(iris_phi * 3.0 - th * 8.0))
        else:
            fib = 0.5 + 0.5 * np.sin((iris_phi + tw_) * 70.0 + 3.0 * np.sin(iris_phi * 9.0) + th * 8.0 - pr * 6.0)
        fine_fibres = 0.5 + 0.5 * np.sin(iris_phi * (46.0 * detail_complexity) + th * (18.0 * detail_complexity) + 1.8 * np.sin(iris_phi * 7.0 + th * 11.0))
        fibre_mix = 0.42 * (fibre_strength / 2.0)
        fib = np.clip(fib * (1.0 - fibre_mix) + fine_fibres * fibre_mix, 0.0, 1.0)
        q = np.clip((th - pup) / (IRIS - pup), 0.0, 1.0)
        iris_l = (0.38 + 0.62 * fib) * (0.65 + 0.5 * np.exp(-(((q - 0.35) / 0.25) ** 2)))
        ring_frequency = 7.0 + 7.0 * detail_complexity
        ring_pattern = 0.5 + 0.5 * np.sin(q * ring_frequency * 2.0 * np.pi + t * pattern_drift * 2.0)
        iris_l *= 1.0 + (ring_pattern - 0.5) * 0.62 * (ring_strength / 2.0)
        iris_l *= 1.0 - 0.75 * sm((th - (IRIS - LIMB)) / LIMB)
        iris_red = 0.7 + 0.3 * fib
    
    mark("Iris pattern")
    
    vmap = s["veins"]
    n_ = vmap.shape[0]

    sth = np.sin(th)

    vu = np.clip(
        (sth * np.cos(phi) * 0.5 + 0.5) * (n_ - 1),
        0,
        n_ - 1
    ).astype(np.int32)

    vv = np.clip(
        (sth * np.sin(phi) * 0.5 + 0.5) * (n_ - 1),
        0,
        n_ - 1
    ).astype(np.int32)

    raw_vein = vmap[vv, vu]
    vein_spread = float(np.clip(custom.get("vein_spread", 0.7), 0.0, 2.0))
    vein_pulse = float(np.clip(custom.get("vein_pulse", 0.8), 0.0, 2.0))
    vein_glow = float(np.clip(custom.get("vein_glow", 0.8), 0.0, 2.0))
    mood_vein = {"Calm": 0.72, "Curious": 0.90, "Angry": 1.30,
                 "Scared": 1.42, "Unstable": 1.55}.get(mood, 1.0)
    pulse_wave = 0.78 + 0.22 * np.sin(t * (2.1 + vein_pulse * 2.8) + raw_vein * 5.0)
    pulse_factor = 1.0 + (pulse_wave - 1.0) * (vein_pulse / 2.0)
    spread_threshold = 0.30 - 0.105 * vein_spread
    spread_map = sm(np.clip((raw_vein - spread_threshold) / 0.42, 0.0, 1.0))
    vein = (
        spread_map
        * sm((th - 0.46) / 0.35)
        * (0.6 + 0.55 * pu)
        * custom.get("veins", 1.0)
        * pulse_factor
        * mood_vein
    )
    if effects_enabled and effect_type == "surge":
        vein *= 1.0 + effect_amount * 0.85 * float(custom.get("effect_intensity", 1.0))

    pr_ = float(np.sin(pup))

    wob = (
        1.0
        + 0.07 * np.sin(phi * 5.0 + t * 6.3)
        + 0.045 * np.sin(phi * 9.0 - t * 9.1)
    )

    # Shape the pupil in polar coordinates while keeping its size animated.
    # All shapes share the same centre and react to the existing pupil dilation.
    pupil_style = custom.get("pupil_style", "Round")
    if pupil_style == "Vertical slit":
        # Keep the original pointed superellipse approach, but make the
        # vertical slit more prominent. Any part extending beyond the iris
        # is clipped by the iris mask below, rather than shrinking the slit.
        slit_width = 0.30
        slit_height = 2.25
        slit_exponent = 0.68
        radial_boundary = np.power(
            np.power(np.abs(np.cos(phi)) / slit_width, slit_exponent)
            + np.power(np.abs(np.sin(phi)) / slit_height, slit_exponent),
            -1.0 / slit_exponent,
        )
        pupil_shape = radial_boundary / 0.88
    elif pupil_style == "Horizontal slit":
        pupil_shape = 0.24 + 0.76 * np.power(np.abs(np.cos(phi)), 0.72)
    elif pupil_style == "Star":
        pupil_shape = 0.70 + 0.30 * (0.5 + 0.5 * np.cos(phi * 8.0))
    elif pupil_style == "Diamond":
        pupil_shape = 1.0 / np.maximum(
            np.abs(np.cos(phi)) + np.abs(np.sin(phi)), 1.0
        )
    elif pupil_style == "Cross":
        axis = np.maximum(np.abs(np.cos(phi)), np.abs(np.sin(phi)))
        pupil_shape = 0.34 + 0.66 * np.power(axis, 5.0)
    else:
        pupil_shape = np.ones_like(phi)

    rn = (sth / (pr_ * pupil_shape)) / wob
    # The pupil is only drawn over the iris. This cleanly hides overflow at
    # the iris edge while allowing the vertical slit itself to remain large.
    inpup = (rn < 1.0) & (th < IRIS)

    lum = np.where(
        inpup,
        0.0,
        np.where(
            th < IRIS,
            iris_l,
            s["scl"] * s["grain"] * (1.0 - 0.45 * vein)
        )
    )

    red = np.where(
        inpup,
        0.0,
        np.where(
            th < IRIS,
            iris_red,
            np.clip(vein * 1.8 + 0.08, 0.0, 1.0)
        )
    )

    glow_pulse_speed = float(np.clip(custom.get("glow_pulse", 0.0), 0.0, 2.0))
    glow_pulse = 1.0 + 0.22 * np.sin(t * (1.0 + glow_pulse_speed * 4.0)) * (glow_pulse_speed / 2.0)
    if effects_enabled and effect_type == "surge":
        glow_pulse *= 1.0 + effect_amount * 0.65 * float(custom.get("effect_intensity", 1.0))
    glow_pulse = float(glow_pulse)
    rim = (
        np.exp(-(((rn - 1.16) / 0.16) ** 2))
        * (th < IRIS)
        * (0.7 + 0.5 * pu)
        * custom.get("glow", 1.0)
        * glow_pulse
    )

    vein_light = np.clip(vein * (0.08 + 0.16 * vein_glow), 0.0, 0.42)
    lum = np.where(
        inpup,
        lum,
        np.clip(lum + 0.95 * rim + vein_light, 0.0, 1.0)
    )

    red = np.where(
        inpup,
        red,
        np.clip(red + 0.95 * rim, 0.0, 1.0)
    )

    mark("Iris + veins + lighting")

    # Wet highlights + mouse reflection on the cornea
    hl = np.exp(
        -(
            ((px - (EX - 72)) / 20.0) ** 2
            + ((py - (EY - 56)) / 16.0) ** 2
        )
    )

    hl += 0.75 * np.exp(
        -(
            ((px - (EX + (mx - EX) * 0.18)) / 7.0) ** 2
            + ((py - (EY + (my - EY) * 0.18)) / 7.0) ** 2
        )
    )

    lum = np.clip(lum + hl * 0.95, 0.0, 1.0)
    red = red * (1.0 - np.clip(hl, 0.0, 1.0))

    # Eyelids
    up_y = (
        EY
        - ER * 0.5 * s["shape"] * (0.06 + 0.94 * op)
        - 4
    )

    lo_y = np.maximum(
        EY + ER * 0.36 * s["shape"] * (0.2 + 0.8 * op) + 3,
        up_y + 1
    )

    opening = (
        (py > up_y)
        & (py < lo_y)
        & s["in_hw"]
    )

    shadow = np.clip(
        1.0 - (py - up_y) / 65.0,
        0.0,
        1.0
    ) ** 1.6

    lum *= 1.0 - 0.75 * shadow

    dist_lid = np.minimum(
        np.abs(py - up_y),
        np.abs(py - lo_y)
    )

    skin = (
        s["skin_base"]
        * np.clip(0.45 + dist_lid / 90.0, 0.0, 1.0)
    )

    skin_red = np.clip(
        0.35
        + 0.4 * np.exp(-dist_lid / 26.0)
        + s["sveins"] * (0.5 + 0.5 * pu),
        0.0,
        1.0
    )

    L = np.where(
        opening & s["inball"],
        lum,
        skin
    )

    Rd = np.where(
        opening & s["inball"],
        red,
        skin_red
    )

    rim_lid = (
        (np.abs(py - up_y) < 3.5)
        | (np.abs(py - lo_y) < 3.0)
    )

    L = np.where(
        rim_lid & s["in_hw"],
        0.06,
        L
    )

    mark("Highlights + eyelids + skin")

    # Downsample 2x2 samples to cell grid (compiled)
    G, col = _cells(
        L, Rd, th, q, iris_l, opening, s["inball"], inpup, IRIS,
        RAMP, BONE, CRIMSON,
        np.asarray(custom.get("iris_inner", (1.0, 0.16, 0.20)), dtype=np.float32),
        np.asarray(custom.get("iris_outer", tuple(CRIMSON)), dtype=np.float32),
        np.asarray(custom.get("sclera_colour", tuple(BONE)), dtype=np.float32),
    )

    mark("Downsampling + ASCII + colour")

    # Short-lived sparks are sparse and use the renderer's precomputed noise map.
    if effects_enabled and effect_type == "sparks" and effect_amount > 0.02:
        spark_threshold = 0.997 - 0.035 * effect_amount
        spark_mask = s["ph"] > spark_threshold
        spark_mask &= opening.reshape(R, 2, C, 2).mean((1, 3)) > 0.35
        spark_mask &= (th.reshape(R, 2, C, 2).mean((1, 3)) < IRIS * 1.25)
        spark_gain = effect_amount * float(custom.get("effect_intensity", 1.0))
        G = np.where(spark_mask, SCR[((s["ph"] * 97 + t * 53).astype(np.int32)) % len(SCR)], G)
        col = np.where(spark_mask[..., None], np.clip(col + spark_gain * 0.45, 0.0, 1.0), col)

    # Special glitch bursts use the same safe row-shift path as click glitches.
    # The optional effects switch keeps this separate from the manual G toggle.
    if effects_enabled and effect_type == "glitch":
        clicks = list(clicks) + [t - 0.05 - (1.0 - effect_amount) * 0.02]

    # Brief glitch on click
    g = 0.0

    if glitch_enabled:
        for tc in clicks:
            g = max(
                g,
                0.85 * float(
                    np.exp(-((t - (tc + 0.05)) / 0.09) ** 2)
                )
            )

    if g > 0.05:
        rnd = s["rnd"][int(t * 23) % 64]

        band = rnd > 1.0 - 0.35 * g

        shift = (
            ((rnd * 97).astype(np.int32) % 15 - 7)
            * band
            * (1.0 + 2.0 * g)
        )

        cols = np.arange(C)[None, :]

        indices = (
            cols - shift[:, None]
        ).astype(np.int32) % C

        G = np.take_along_axis(
            G,
            indices,
            axis=1
        )

        col = np.take_along_axis(
            col,
            indices[..., None],
            axis=1
        )

        scr = (
            (s["ph"] > 1.0 - 0.25 * g)
            & band[:, None]
        )

        G = np.where(
            scr,
            SCR[((s["ph"] * 91 + t * 30).astype(np.int32)) % len(SCR)],
            G
        )

    mark("Glitch processing")

    # Stamp ASCII glyphs onto RGB canvas
    glyphs = s["lut"][G].transpose(0, 2, 1, 3)
    mark("Glyph lookup")

    # Reuse the output buffer created by setup(). This avoids allocating
    # a new full-screen RGB array on every frame.
    canvas = s["canvas"]

    # Paint each glyph directly into the reusable RGB buffer. Numba's
    # compiled loop avoids the expensive full-screen NumPy broadcast.
    if NUMBA_AVAILABLE:
        _paint_glyphs(glyphs, col, canvas)
    else:
        np.multiply(
            glyphs[..., None],
            col[:, None, :, None, :],
            out=canvas,
            casting="unsafe"
        )
    mark("Canvas multiplication")

    result = canvas.reshape(H, W, 3)
    mark("Canvas reshape")

    # Accumulate profiling results
    for name, elapsed_ms in profile_parts:
        PROFILE_TOTALS[name] = (
            PROFILE_TOTALS.get(name, 0.0) + elapsed_ms
        )

    PROFILE_TOTALS["frames"] += 1

    return result


class BehaviorEngine:
    MODES = {
        "horror": {"rotation_speed": 0.35, "pattern_drift": 0.45, "glow_pulse": 1.35, "rings": 1.15, "fibres": 1.45, "complexity": 1.15, 
            "interval": (1.0, 3.0),
            "radius": 0.85,
            "strength": 0.95,
            "response": 0.22,
        },
        "cyber": {"rotation_speed": 0.65, "pattern_drift": 1.25, "glow_pulse": 1.65, "rings": 1.65, "fibres": 1.25, "complexity": 1.35, 
            "interval": (2.0, 4.5),
            "radius": 0.50,
            "strength": 0.85,
            "response": 0.12,
        },
        "companion": {"rotation_speed": 0.12, "pattern_drift": 0.18, "glow_pulse": 0.45, "rings": 0.65, "fibres": 0.85, "complexity": 0.9, 
            "interval": (2.5, 5.0),
            "radius": 0.35,
            "strength": 0.65,
            "response": 0.16,
        },
        "eldritch": {"rotation_speed": 1.15, "pattern_drift": 1.55, "glow_pulse": 1.85, "rings": 1.45, "fibres": 1.65, "complexity": 1.7, 
            "interval": (1.5, 4.0),
            "radius": 0.90,
            "strength": 0.90,
            "response": 0.045,
        },
    }

    def __init__(self):
        self.rng = np.random.default_rng()
        self.mode = "horror"

        self.target_x = EX
        self.target_y = EY

        self.offset_x = 0.0
        self.offset_y = 0.0

        self.next_event = 2.0
        self.event_start = 0.0
        self.event_end = 0.0
        self.event_type = None

        self.auto_clicks = []
        self.current_mood = "Calm"
        self.mood_until = 0.0
        self.mood_next = 3.0
        self.effect_type = None
        self.effect_start = 0.0
        self.effect_end = 0.0
        self.effect_next = 4.0

    def update_ambience(self, t, custom=None):
        custom = custom or {}
        base_mood = custom.get("mood", "Calm")
        if custom.get("auto_mood", True):
            if t >= self.mood_next:
                choices = {
                    "horror": ["Angry", "Scared", "Unstable", "Curious"],
                    "cyber": ["Curious", "Calm", "Unstable", "Scared"],
                    "companion": ["Calm", "Curious", "Scared"],
                    "eldritch": ["Unstable", "Curious", "Scared", "Angry"],
                }
                self.current_mood = str(self.rng.choice(choices.get(self.mode, [base_mood])))
                self.mood_until = t + self.rng.uniform(2.5, 6.0)
                self.mood_next = t + self.rng.uniform(5.0, 10.0)
            if t >= self.mood_until:
                self.current_mood = base_mood
        else:
            self.current_mood = base_mood

        frequency = float(np.clip(custom.get("effect_frequency", 0.0), 0.0, 2.0))
        if frequency > 0.01 and t >= self.effect_next:
            self.effect_type = str(self.rng.choice(["glitch", "surge", "distortion", "sparks"]))
            self.effect_start = t
            self.effect_end = t + self.rng.uniform(0.35, 0.9)
            self.effect_next = t + self.rng.uniform(4.0, 9.0) / max(0.25, frequency)
        elif frequency <= 0.01:
            self.effect_type = None
            self.effect_next = t + 0.5

        if self.effect_type and t < self.effect_end:
            progress = (t - self.effect_start) / max(0.01, self.effect_end - self.effect_start)
            amount = float(np.sin(np.pi * np.clip(progress, 0.0, 1.0)))
        else:
            self.effect_type = None
            amount = 0.0

        return self.current_mood, amount

    def set_mode(self, mode):
        if mode not in self.MODES:
            return

        self.mode = mode
        self.event_type = None

        self.offset_x = 0.0
        self.offset_y = 0.0
        self.current_mood = "Calm"
        self.mood_until = 0.0
        self.mood_next = 0.0
        self.effect_type = None
        self.effect_start = 0.0
        self.effect_end = 0.0
        self.effect_next = 0.0

        self.next_event = 1.5

        print(
            f"[CRIMSON] Personality changed: {mode.upper()}"
        )

    def random_mode(self):
        self.set_mode(
            self.rng.choice(list(self.MODES.keys()))
        )

    def update(self, t, mx, my, custom=None):
        custom = custom or {}
        cfg = self.MODES[self.mode]
        idle_activity = float(np.clip(custom.get("idle_activity", 1.0), 0.0, 2.0))

        # Mood subtly changes how active and reactive the eye feels.
        mood_for_motion = self.current_mood if custom.get("auto_mood", True) else custom.get("mood", "Calm")
        mood_activity = {"Calm": 0.78, "Curious": 1.12, "Angry": 1.22,
                         "Scared": 1.35, "Unstable": 1.45}.get(mood_for_motion, 1.0)
        idle_activity = float(np.clip(idle_activity * mood_activity, 0.0, 2.0))

        # Schedule autonomous glances, twitches and stares.
        if t >= self.next_event and idle_activity > 0.01:
            self.event_type = self.rng.choice(
                ["glance", "blink", "twitch", "stare"],
                p=[0.40, 0.20, 0.25, 0.15]
            )

            self.event_start = t
            self.event_end = t + self.rng.uniform(0.35, 1.5)

            radius = ER * cfg["radius"]

            if self.event_type == "stare":
                self.target_x = EX
                self.target_y = EY

            else:
                angle = self.rng.uniform(0, 2 * np.pi)
                distance = self.rng.uniform(0.2, 1.0) * radius

                self.target_x = EX + np.cos(angle) * distance
                self.target_y = EY + np.sin(angle) * distance

            if self.event_type == "blink":
                self.auto_clicks.append(t)

            self.next_event = t + self.rng.uniform(
                *cfg["interval"]
            ) / idle_activity
        elif idle_activity <= 0.01:
            self.event_type = None
            self.next_event = t + 0.5

        # Remove old autonomous clicks
        self.auto_clicks = [
            c for c in self.auto_clicks
            if t - c < 1.5
        ]

        # Calculate event intensity
        weight = 0.0

        if self.event_type and t < self.event_end:
            elapsed = t - self.event_start

            fade_in = min(elapsed / 0.2, 1.0)

            fade_out = min(
                (self.event_end - t) / 0.35,
                1.0
            )

            weight = max(
                0.0,
                min(fade_in, fade_out)
            )

        else:
            self.event_type = None

        # Blend autonomous gaze with mouse tracking
        target_x = (
            mx
            + (self.target_x - mx)
            * weight
            * cfg["strength"]
        )

        target_y = (
            my
            + (self.target_y - my)
            * weight
            * cfg["strength"]
        )

        # Personality-specific movement response
        mood_response = {"Calm": 0.82, "Curious": 1.12, "Angry": 1.25,
                         "Scared": 1.42, "Unstable": 1.55}.get(mood_for_motion, 1.0)
        response = cfg["response"] * float(np.clip(custom.get("gaze_response", 1.0), 0.0, 2.0)) * mood_response

        if self.event_type == "twitch":
            response = min(response * 2.5, 0.8)

        self.offset_x += (
            target_x - mx - self.offset_x
        ) * response

        self.offset_y += (
            target_y - my - self.offset_y
        ) * response

        return (
            mx + self.offset_x,
            my + self.offset_y,
            self.auto_clicks
        )


if __name__ == "__main__":
    import tkinter as tk
    from PIL import ImageTk

    import pygame
    from types import SimpleNamespace
    pygame.init()
    pygame.display.set_mode((W, H), pygame.RESIZABLE)
    pygame.display.set_caption("Crimson Eye")
    view = {"full": False, "size": (W, H)}

    s = setup()
    behavior = BehaviorEngine()

    profiles = {
        "horror": {"blink_rate": 1.35, "idle_activity": 1.35, "gaze_response": 1.25, "pupil_reactivity": 1.35, "rotation_speed": 0.35, "pattern_drift": 0.45, "glow_pulse": 1.35, "rings": 1.15, "fibres": 1.45, "complexity": 1.15, "colour": (1.00, 0.07, 0.12), "iris_inner": (1.00, 0.30, 0.12), "iris_outer": (0.55, 0.015, 0.035), "sclera_colour": (0.97, 0.82, 0.78), "iris": 1.00, "pupil": 1.12, "veins": 1.65, "glow": 0.75, "iris_style": "Bloodfire", "pupil_style": "Vertical slit"},
        "cyber": {"blink_rate": 0.75, "idle_activity": 0.85, "gaze_response": 0.75, "pupil_reactivity": 0.85, "rotation_speed": 0.65, "pattern_drift": 1.25, "glow_pulse": 1.65, "rings": 1.65, "fibres": 1.25, "complexity": 1.35, "colour": (0.10, 0.68, 1.00), "iris_inner": (0.45, 0.95, 1.00), "iris_outer": (0.025, 0.24, 0.95), "sclera_colour": (0.72, 0.88, 1.00), "iris": 1.12, "pupil": 0.82, "veins": 0.30, "glow": 1.65, "iris_style": "Circuit", "pupil_style": "Cross"},
        "companion": {"blink_rate": 1.00, "idle_activity": 0.65, "gaze_response": 1.10, "pupil_reactivity": 0.75, "rotation_speed": 0.12, "pattern_drift": 0.18, "glow_pulse": 0.45, "rings": 0.65, "fibres": 0.85, "complexity": 0.9, "colour": (0.28, 0.72, 1.00), "iris_inner": (0.55, 0.88, 1.00), "iris_outer": (0.12, 0.38, 0.82), "sclera_colour": (1.00, 0.98, 0.94), "iris": 0.92, "pupil": 0.82, "veins": 0.55, "glow": 0.65, "iris_style": "Soft radial", "pupil_style": "Round"},
        "eldritch": {"blink_rate": 0.55, "idle_activity": 1.65, "gaze_response": 0.30, "pupil_reactivity": 1.60, "rotation_speed": 1.15, "pattern_drift": 1.55, "glow_pulse": 1.85, "rings": 1.45, "fibres": 1.65, "complexity": 1.7, "colour": (0.62, 0.18, 0.95), "iris_inner": (0.95, 0.28, 0.78), "iris_outer": (0.22, 0.025, 0.52), "sclera_colour": (0.72, 0.66, 0.82), "iris": 1.28, "pupil": 1.22, "veins": 1.35, "glow": 1.35, "iris_style": "Spiral", "pupil_style": "Star"},
    }

    # New systems share the same controls across all personalities, while
    # each personality starts with its own distinct defaults.
    ambience_defaults = {
        "horror": {"vein_pulse": 1.65, "vein_spread": 1.45, "vein_glow": 1.55,
                   "effect_intensity": 1.45, "effect_frequency": 1.10,
                   "mood": "Angry", "auto_mood": True},
        "cyber": {"vein_pulse": 0.65, "vein_spread": 0.35, "vein_glow": 1.35,
                  "effect_intensity": 1.35, "effect_frequency": 1.35,
                  "mood": "Curious", "auto_mood": True},
        "companion": {"vein_pulse": 0.35, "vein_spread": 0.30, "vein_glow": 0.35,
                      "effect_intensity": 0.45, "effect_frequency": 0.35,
                      "mood": "Calm", "auto_mood": True},
        "eldritch": {"vein_pulse": 1.75, "vein_spread": 1.70, "vein_glow": 1.65,
                     "effect_intensity": 1.70, "effect_frequency": 1.55,
                     "mood": "Unstable", "auto_mood": True},
    }
    for _mode, _values in ambience_defaults.items():
        profiles[_mode].update(_values)

    state = {
        "mx": EX,
        "my": EY,
        "prev_mx": EX,
        "prev_my": EY,
        "prev_t": time.perf_counter(),
        "speed": 0.0,
        "clicks": [],
        "glitch_enabled": True,
    }

    root = tk.Tk()
    root.title("Crimson Eye — Customization")
    root.configure(bg="#090810")
    root.geometry(f"{W + 310}x{min(max(H, 720), max(600, root.winfo_screenheight() - 100))}")
    root.minsize(520, 420)
    root.grid_rowconfigure(0, weight=1)
    root.grid_columnconfigure(0, weight=1)

    # Grid keeps the display and panel layout stable when the panel is hidden
    # and shown again. The renderer measures only the eye label.
    eye_frame = tk.Frame(root, bg="black")
    eye_frame.grid(row=0, column=0, sticky="nsew")

    lbl = tk.Label(
        eye_frame,
        bg="black",
        cursor="crosshair",
        bd=0
    )
    lbl.pack(fill="both", expand=True)

    # The settings panel is scrollable so every control remains reachable on
    # shorter displays instead of being cut off at the bottom.
    panel = tk.Frame(root, bg="#151321", width=310)
    panel.grid(row=0, column=1, sticky="nsew")
    panel.grid_propagate(False)
    panel.grid_rowconfigure(0, weight=1)
    panel.grid_columnconfigure(0, weight=1)

    panel_canvas = tk.Canvas(panel, bg="#151321", bd=0, highlightthickness=0)
    panel_scrollbar = tk.Scrollbar(panel, orient="vertical", command=panel_canvas.yview)
    panel_canvas.configure(yscrollcommand=panel_scrollbar.set)
    panel_canvas.grid(row=0, column=0, sticky="nsew")
    panel_scrollbar.grid(row=0, column=1, sticky="ns")

    panel_content = tk.Frame(panel_canvas, bg="#151321", padx=16, pady=14)
    panel_window = panel_canvas.create_window((0, 0), window=panel_content, anchor="nw")

    def update_panel_scrollregion(_event=None):
        panel_canvas.configure(scrollregion=panel_canvas.bbox("all"))

    def resize_panel_content(event):
        panel_canvas.itemconfigure(panel_window, width=event.width)

    panel_content.bind("<Configure>", update_panel_scrollregion)
    panel_canvas.bind("<Configure>", resize_panel_content)

    # Pixel-based wheel movement avoids the coarse, jumpy "units" scrolling.
    # Bind globally so the wheel also works while the pointer is over sliders,
    # buttons, labels, and dropdowns inside the panel (but not over the eye).
    def panel_mousewheel(event):
        widget = event.widget
        while widget is not None and widget is not panel:
            widget = getattr(widget, "master", None)
        if widget is not panel:
            return

        if getattr(event, "num", None) == 4:
            pixels = -52
        elif getattr(event, "num", None) == 5:
            pixels = 52
        else:
            delta = getattr(event, "delta", 0)
            if not delta:
                return "break"
            # Windows sends multiples of 120; macOS commonly sends small deltas.
            pixels = (-delta / 120.0 * 52.0) if abs(delta) >= 120 else (-delta * 2.0)

        region = panel_canvas.bbox("all")
        if region:
            content_height = max(1, region[3] - region[1])
            view_height = max(1, panel_canvas.winfo_height())
            max_scroll = max(0, content_height - view_height)
            if max_scroll:
                current = panel_canvas.canvasy(0) - region[1]
                target = min(max(current + pixels, 0), max_scroll)
                panel_canvas.yview_moveto(target / content_height)
        return "break"

    root.bind_all("<MouseWheel>", panel_mousewheel, add="+")
    root.bind_all("<Button-4>", panel_mousewheel, add="+")
    root.bind_all("<Button-5>", panel_mousewheel, add="+")

    eye_frame.grid_remove()
    root.minsize(310, 420)
    root.geometry("330x800")
    panel_visible = {"value": True}
    accent = "#a78bfa"
    muted = "#aaa5bd"

    tk.Label(
        panel_content, text="CRIMSON EYE", bg="#151321", fg="#f4efff",
        font=("DejaVu Sans", 15, "bold")
    ).pack(anchor="w")
    tk.Label(
        panel_content, text="LIVE CUSTOMIZATION  •  C to hide", bg="#151321",
        fg=muted, font=("DejaVu Sans", 8, "bold")
    ).pack(anchor="w", pady=(2, 16))

    def section(title):
        tk.Label(
            panel_content, text=title.upper(), bg="#151321", fg=accent,
            font=("DejaVu Sans", 9, "bold")
        ).pack(anchor="w", pady=(10, 5))

    def make_button(parent, text, command, *, selected=False):
        return tk.Button(
            parent, text=text, command=command,
            bg="#342b4c" if selected else "#242033",
            fg="#ffffff", activebackground="#51416f",
            activeforeground="#ffffff", relief="flat", bd=0,
            padx=9, pady=7, font=("DejaVu Sans", 9),
            cursor="hand2"
        )

    profile_vars = {}
    profile_scales = {}
    iris_style_var = None
    pupil_style_var = None
    style_vars = {"iris": None, "pupil": None}
    active_mode = {"name": behavior.mode}
    mood_choice_var = None
    auto_mood_var = None
    ambience_vars = {}

    def set_personality(mode):
        behavior.set_mode(mode)
        active_mode["name"] = mode
        for name, button in personality_buttons.items():
            button.configure(bg="#51416f" if name == mode else "#242033")
        load_profile_controls(mode)
        if behavior_area.winfo_exists():
            load_behavior_controls(mode)
        if mood_area.winfo_exists():
            load_mood_controls(mode)

    section("Personality")
    personality_buttons = {}
    personality_grid = tk.Frame(panel_content, bg="#151321")
    personality_grid.pack(fill="x")
    for index, mode in enumerate(("horror", "cyber", "companion", "eldritch")):
        button = make_button(
            personality_grid, mode.title(),
            lambda m=mode: set_personality(m),
            selected=(mode == behavior.mode)
        )
        button.grid(row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3)
        personality_buttons[mode] = button
    personality_grid.columnconfigure(0, weight=1)
    personality_grid.columnconfigure(1, weight=1)

    section("Personality appearance")
    profile_area = tk.Frame(panel_content, bg="#151321")
    profile_area.pack(fill="x")

    # Each personality keeps its own colour and visual tuning values.
    # The same controls and names are shown for every personality. Profiles
    # still store independent values, so each personality keeps its own setup.
    control_specs = [
        ("Red", "r", 0, 1, "Amount of red in the base iris colour."),
        ("Green", "g", 0, 1, "Amount of green in the base iris colour."),
        ("Blue", "b", 0, 1, "Amount of blue in the base iris colour."),
        ("Iris size", "iris", 0.7, 1.6, "Changes how large the coloured iris appears."),
        ("Pupil size", "pupil", 0.6, 1.6, "Changes the size of the pupil."),
        ("Vein visibility", "veins", 0, 2, "0 hides veins; higher values make them more visible."),
        ("Vein pulsing", "vein_pulse", 0, 2, "Controls how strongly the veins rhythmically pulse."),
        ("Vein spread", "vein_spread", 0, 2, "Controls how thick and widespread the visible vein network becomes."),
        ("Vein glow", "vein_glow", 0, 2, "Controls the brightness of light emitted by the veins."),
        ("Iris glow", "glow", 0, 2, "Controls the strength of the light around the iris."),
        ("Ring detail", "rings", 0, 2, "Controls the visibility and amount of iris ring detail."),
        ("Radial fibres", "fibres", 0, 2, "Controls the fine lines radiating through the iris."),
        ("Pattern complexity", "complexity", 0.5, 2, "Controls how intricate the iris pattern looks."),
        ("Iris rotation", "rotation_speed", 0, 2, "Controls how quickly the iris pattern rotates; 0 stops it."),
        ("Pattern drift", "pattern_drift", 0, 2, "Controls how quickly rings and pattern details move; 0 stops them."),
        ("Glow pulsing", "glow_pulse", 0, 2, "Controls rhythmic glow breathing; 0 makes the glow steady."),
    ]

    # Every personality can use every iris design.
    iris_styles = (
        "Natural", "Bloodfire", "Fractured", "Circuit",
        "Crystal", "Soft radial", "Starburst", "Spiral", "Void"
    )

    # Pupil shapes are also universal; each personality has its own default.
    pupil_styles = (
        "Round", "Vertical slit", "Horizontal slit",
        "Star", "Diamond", "Cross"
    )

    def update_profile(_value=None):
        mode = active_mode["name"]
        vals = profiles[mode]
        vals["colour"] = tuple(profile_vars[k].get() for k in ("r", "g", "b"))
        for key in ("iris", "pupil", "veins", "vein_pulse", "vein_spread", "vein_glow", "glow", "rings", "fibres", "complexity", "rotation_speed", "pattern_drift", "glow_pulse"):
            vals[key] = profile_vars[key].get()
        for key in ("blink_rate", "idle_activity", "gaze_response", "pupil_reactivity"):
            vals[key] = behavior_vars[key].get()
        for key, variable in ambience_vars.items():
            vals[key] = variable.get()
        if mood_choice_var is not None:
            vals["mood"] = mood_choice_var.get()
        if auto_mood_var is not None:
            vals["auto_mood"] = auto_mood_var.get()
        if style_vars["iris"] is not None:
            vals["iris_style"] = style_vars["iris"].get()
        if style_vars["pupil"] is not None:
            vals["pupil_style"] = style_vars["pupil"].get()

    def load_profile_controls(mode):
        for child in profile_area.winfo_children():
            child.destroy()
        profile_vars.clear()
        profile_scales.clear()
        profile = profiles[mode]
        rgb = profile["colour"]
        values = {"r": rgb[0], "g": rgb[1], "b": rgb[2], **{k: profile[k] for k in ("iris", "pupil", "veins", "glow", "rings", "fibres", "complexity", "rotation_speed", "pattern_drift", "glow_pulse", "blink_rate", "idle_activity", "gaze_response", "pupil_reactivity", "vein_pulse", "vein_spread", "vein_glow", "effect_intensity", "effect_frequency")}}

        style_line = tk.Frame(profile_area, bg="#151321")
        style_line.pack(fill="x", pady=(0, 7))
        tk.Label(style_line, text="Iris design", width=15, anchor="w", bg="#151321", fg=muted,
                 font=("DejaVu Sans", 8)).pack(side="left")
        iris_style_var = tk.StringVar(value=profile.get("iris_style", "Natural"))
        style_vars["iris"] = iris_style_var
        style_menu = tk.OptionMenu(style_line, iris_style_var, *iris_styles, command=update_profile)
        style_menu.configure(bg="#342b4c", fg="#ffffff", activebackground="#51416f",
                             activeforeground="#ffffff", relief="flat", bd=0,
                             highlightthickness=0, font=("DejaVu Sans", 8))
        style_menu["menu"].configure(bg="#242033", fg="#ffffff", activebackground="#51416f",
                                     activeforeground="#ffffff")
        style_menu.pack(side="right", fill="x", expand=True)

        pupil_line = tk.Frame(profile_area, bg="#151321")
        pupil_line.pack(fill="x", pady=(0, 7))
        tk.Label(pupil_line, text="Pupil shape", width=15, anchor="w", bg="#151321", fg=muted,
                 font=("DejaVu Sans", 8)).pack(side="left")
        pupil_style_var = tk.StringVar(value=profile.get("pupil_style", "Round"))
        style_vars["pupil"] = pupil_style_var
        pupil_menu = tk.OptionMenu(pupil_line, pupil_style_var, *pupil_styles, command=update_profile)
        pupil_menu.configure(bg="#342b4c", fg="#ffffff", activebackground="#51416f",
                             activeforeground="#ffffff", relief="flat", bd=0,
                             highlightthickness=0, font=("DejaVu Sans", 8))
        pupil_menu["menu"].configure(bg="#242033", fg="#ffffff", activebackground="#51416f",
                                     activeforeground="#ffffff")
        pupil_menu.pack(side="right", fill="x", expand=True)

        # Dedicated colour pickers for the two iris zones and the sclera.
        colour_line = tk.Frame(profile_area, bg="#151321")
        colour_line.pack(fill="x", pady=(2, 6))
        tk.Label(colour_line, text="Eye colours", bg="#151321", fg=accent,
                 font=("DejaVu Sans", 8, "bold")).pack(anchor="w")

        def rgb_hex(rgb):
            return "#%02x%02x%02x" % tuple(int(max(0, min(1, float(v))) * 255) for v in rgb)

        def choose_profile_colour(key, label):
            # A compact modern HSV picker: click the colour field, adjust hue,
            # type a hex value, or choose one of the quick swatches.
            import colorsys
            from tkinter import ttk

            initial = profiles[mode].get(key, (1.0, 1.0, 1.0))
            initial_hex = rgb_hex(initial)
            rr, gg, bb = (float(v) for v in initial)
            hue, sat, val = colorsys.rgb_to_hsv(rr, gg, bb)

            picker = tk.Toplevel(root)
            picker.title(f"{label} colour")
            picker.configure(bg="#171522")
            picker.resizable(False, False)
            picker.transient(root)
            picker.grab_set()
            picker.geometry("360x490")

            tk.Label(picker, text=f"{label.upper()} COLOUR", bg="#171522", fg="#f4efff",
                     font=("DejaVu Sans", 12, "bold")).pack(anchor="w", padx=18, pady=(16, 2))
            tk.Label(picker, text="Pick a shade or enter a HEX colour", bg="#171522", fg="#aaa5bd",
                     font=("DejaVu Sans", 8)).pack(anchor="w", padx=18, pady=(0, 12))

            picker_state = {"h": hue, "s": sat, "v": val, "hex_valid": True}
            field_size = (300, 180)
            field = tk.Canvas(picker, width=field_size[0], height=field_size[1],
                              bg="#242033", bd=0, highlightthickness=0, cursor="crosshair")
            field.pack(padx=18, anchor="w")
            field_image = {"photo": None}
            marker = {"id": None}

            def hsv_hex(h, s, v):
                rgb = colorsys.hsv_to_rgb(h % 1.0, max(0, min(1, s)), max(0, min(1, v)))
                return rgb_hex(rgb)

            def draw_field():
                from PIL import ImageTk
                fw, fh = field_size
                image = Image.new("RGB", (fw, fh))
                px = image.load()
                for yy in range(fh):
                    vv = 1.0 - yy / max(1, fh - 1)
                    for xx in range(fw):
                        ss = xx / max(1, fw - 1)
                        px[xx, yy] = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(
                            picker_state["h"], ss, vv))
                photo = ImageTk.PhotoImage(image)
                field_image["photo"] = photo
                field.delete("gradient")
                field.create_image(0, 0, image=photo, anchor="nw", tags="gradient")
                field.tag_lower("gradient")
                update_marker()

            def current_rgb():
                return colorsys.hsv_to_rgb(picker_state["h"], picker_state["s"], picker_state["v"])

            def update_preview(update_entry=True):
                rgb = current_rgb()
                hex_value = rgb_hex(rgb)
                preview.configure(bg=hex_value)
                hex_var.set(hex_value.upper()) if update_entry else None

            def update_marker():
                x = picker_state["s"] * (field_size[0] - 1)
                y = (1.0 - picker_state["v"]) * (field_size[1] - 1)
                if marker["id"] is not None:
                    field.delete(marker["id"])
                field.delete("marker_inner")
                marker["id"] = field.create_oval(x-6, y-6, x+6, y+6,
                                                  outline="#ffffff", width=2)
                field.create_oval(x-4, y-4, x+4, y+4, outline="#171522", width=1,
                                  tags="marker_inner")
                field.tag_raise(marker["id"])
                field.tag_raise("marker_inner")

            def select_from_field(event):
                picker_state["s"] = max(0.0, min(1.0, event.x / (field_size[0] - 1)))
                picker_state["v"] = 1.0 - max(0.0, min(1.0, event.y / (field_size[1] - 1)))
                update_preview()
                update_marker()

            field.bind("<Button-1>", select_from_field)
            field.bind("<B1-Motion>", select_from_field)

            hue_row = tk.Frame(picker, bg="#171522")
            hue_row.pack(fill="x", padx=18, pady=(12, 4))
            tk.Label(hue_row, text="HUE", bg="#171522", fg="#aaa5bd",
                     font=("DejaVu Sans", 8, "bold")).pack(side="left")
            hue_var = tk.DoubleVar(value=hue * 360)
            hue_scale = tk.Scale(hue_row, from_=0, to=360, resolution=1, orient="horizontal",
                                 variable=hue_var, showvalue=False, length=235,
                                 bg="#171522", fg="#eee9fa", troughcolor="#393149",
                                 highlightthickness=0, bd=0, activebackground="#a78bfa")
            hue_scale.pack(side="right")

            def hue_changed(value):
                picker_state["h"] = float(value) / 360.0
                draw_field()
                update_preview()
            hue_scale.configure(command=hue_changed)

            bottom = tk.Frame(picker, bg="#171522")
            bottom.pack(fill="x", padx=18, pady=(10, 4))
            preview = tk.Label(bottom, bg=initial_hex, width=5, height=2, relief="flat")
            preview.pack(side="left")
            tk.Label(bottom, text="HEX", bg="#171522", fg="#aaa5bd",
                     font=("DejaVu Sans", 8, "bold")).pack(side="left", padx=(12, 6))
            hex_var = tk.StringVar(value=initial_hex.upper())
            hex_entry = tk.Entry(bottom, textvariable=hex_var, width=10, bg="#242033",
                                 fg="#f4efff", insertbackground="#ffffff", relief="flat",
                                 highlightthickness=1, highlightbackground="#393149",
                                 highlightcolor="#a78bfa", font=("DejaVu Sans Mono", 10))
            hex_entry.pack(side="left", ipady=6)

            def hex_changed(_event=None):
                raw = hex_var.get().strip()
                if not raw.startswith("#"):
                    raw = "#" + raw
                try:
                    parsed = tuple(int(raw[i:i+2], 16) / 255.0 for i in (1, 3, 5))
                    if len(raw) != 7:
                        raise ValueError
                except ValueError:
                    return
                picker_state["h"], picker_state["s"], picker_state["v"] = colorsys.rgb_to_hsv(*parsed)
                hue_var.set(picker_state["h"] * 360)
                draw_field()
                update_preview(update_entry=False)

            hex_entry.bind("<Return>", hex_changed)
            hex_entry.bind("<FocusOut>", hex_changed)

            tk.Label(picker, text="QUICK COLOURS", bg="#171522", fg="#aaa5bd",
                     font=("DejaVu Sans", 8, "bold")).pack(anchor="w", padx=18, pady=(10, 5))
            quick = tk.Frame(picker, bg="#171522")
            quick.pack(anchor="w", padx=18)
            quick_colours = ("#ff334f", "#ff8a36", "#ffd447", "#72df9b", "#36c9d8",
                             "#3987ff", "#8b5cf6", "#d65bdb", "#f4efff", "#242033")
            def choose_quick(colour):
                picker_state["h"], picker_state["s"], picker_state["v"] = colorsys.rgb_to_hsv(
                    *(int(colour[i:i+2], 16) / 255.0 for i in (1, 3, 5)))
                hue_var.set(picker_state["h"] * 360)
                draw_field()
                update_preview()
            for i, colour in enumerate(quick_colours):
                tk.Button(quick, bg=colour, activebackground=colour, relief="flat", bd=0,
                          width=3, height=1, cursor="hand2",
                          command=lambda c=colour: choose_quick(c)).grid(
                              row=i // 5, column=i % 5, padx=3, pady=3)

            actions = tk.Frame(picker, bg="#171522")
            actions.pack(fill="x", padx=18, pady=(14, 16))
            def apply_colour():
                profiles[mode][key] = tuple(float(v) for v in current_rgb())
                swatches[key].configure(bg=rgb_hex(profiles[mode][key]))
                picker.destroy()
            tk.Button(actions, text="Cancel", command=picker.destroy, bg="#302b3d", fg="#eee9fa",
                      activebackground="#49415b", relief="flat", bd=0, padx=14, pady=7,
                      cursor="hand2").pack(side="right", padx=(6, 0))
            tk.Button(actions, text="Apply colour", command=apply_colour, bg="#7956c7", fg="#ffffff",
                      activebackground="#9272db", relief="flat", bd=0, padx=14, pady=7,
                      cursor="hand2").pack(side="right")

            draw_field()
            update_preview()
            hex_entry.focus_set()

        swatches = {}
        for key, label in (("iris_inner", "Inner iris"), ("iris_outer", "Outer iris"),
                           ("sclera_colour", "Sclera")):
            row = tk.Frame(profile_area, bg="#151321")
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label, width=15, anchor="w", bg="#151321", fg=muted,
                     font=("DejaVu Sans", 8)).pack(side="left")
            swatch = tk.Button(row, text="Choose colour", width=12, relief="flat", bd=0,
                               bg=rgb_hex(profile.get(key, (1, 1, 1))), fg="#ffffff",
                               activebackground="#51416f",
                               command=lambda k=key, title=label: choose_profile_colour(k, title))
            swatch.pack(side="right", fill="x", expand=True)
            swatches[key] = swatch

        for label, key, low, high, description in control_specs:
            line = tk.Frame(profile_area, bg="#151321")
            line.pack(fill="x", pady=1)
            label_area = tk.Frame(line, bg="#151321")
            label_area.pack(side="left", fill="x", expand=True)
            tk.Label(label_area, text=label, anchor="w", bg="#151321", fg=muted,
                     font=("DejaVu Sans", 8)).pack(anchor="w")
            tk.Label(label_area, text=description, anchor="w", justify="left",
                     wraplength=190, bg="#151321", fg="#777287",
                     font=("DejaVu Sans", 7)).pack(anchor="w")
            variable = tk.DoubleVar(value=values[key])
            profile_vars[key] = variable
            scale = tk.Scale(
                line, from_=low, to=high, resolution=0.01, orient="horizontal",
                variable=variable, command=update_profile, showvalue=False,
                bg="#151321", fg="#eee9fa", troughcolor="#393149",
                highlightthickness=0, activebackground=accent, bd=0, length=145
            )
            scale.pack(side="right", fill="x", expand=True)
            profile_scales[key] = scale

    load_profile_controls(behavior.mode)

    # Personality-specific behaviour controls. These settings are kept in each
    # profile, just like its colours and iris design.
    section("Behaviour")
    behavior_area = tk.Frame(panel_content, bg="#151321")
    behavior_area.pack(fill="x")
    behavior_vars = {}
    behavior_specs = [
        ("Blink frequency", "blink_rate", 0, 2,
         "How often the eye blinks on its own. 0 disables automatic blinking."),
        ("Autonomous activity", "idle_activity", 0, 2,
         "How often it glances, twitches, stares or makes idle movements. 0 disables these events."),
        ("Gaze response", "gaze_response", 0, 2,
         "How quickly the eye moves toward its target during gaze events. 0 removes that extra response."),
        ("Pupil reactivity", "pupil_reactivity", 0, 2,
         "How strongly the pupil reacts to mouse proximity and movement. 0 disables this reaction."),
    ]

    def load_behavior_controls(mode):
        for child in behavior_area.winfo_children():
            child.destroy()
        behavior_vars.clear()
        for label, key, low, high, description in behavior_specs:
            line = tk.Frame(behavior_area, bg="#151321")
            line.pack(fill="x", pady=1)
            label_area = tk.Frame(line, bg="#151321")
            label_area.pack(side="left", fill="x", expand=True)
            tk.Label(label_area, text=label, anchor="w", bg="#151321", fg=muted,
                     font=("DejaVu Sans", 8)).pack(anchor="w")
            tk.Label(label_area, text=description, anchor="w", justify="left",
                     wraplength=190, bg="#151321", fg="#777287",
                     font=("DejaVu Sans", 7)).pack(anchor="w")
            variable = tk.DoubleVar(value=profiles[mode][key])
            behavior_vars[key] = variable
            scale = tk.Scale(
                line, from_=low, to=high, resolution=0.01, orient="horizontal",
                variable=variable, command=update_profile, showvalue=False,
                bg="#151321", fg="#eee9fa", troughcolor="#393149",
                highlightthickness=0, activebackground=accent, bd=0, length=145
            )
            scale.pack(side="right", fill="x", expand=True)

    load_behavior_controls(behavior.mode)

    section("Mood")
    mood_area = tk.Frame(panel_content, bg="#151321")
    mood_area.pack(fill="x")
    mood_choice_var = tk.StringVar(value=profiles[behavior.mode]["mood"])
    auto_mood_var = tk.BooleanVar(value=profiles[behavior.mode]["auto_mood"])
    ambience_vars = {}

    def load_mood_controls(mode):
        global mood_choice_var, auto_mood_var
        for child in mood_area.winfo_children():
            child.destroy()
        mood_choice_var = tk.StringVar(value=profiles[mode].get("mood", "Calm"))
        auto_mood_var = tk.BooleanVar(value=profiles[mode].get("auto_mood", True))
        for key, variable in ambience_vars.items():
            variable.set(profiles[mode][key])
        mood_row = tk.Frame(mood_area, bg="#151321")
        mood_row.pack(fill="x", pady=(0, 4))
        tk.Label(mood_row, text="Base mood", width=15, anchor="w", bg="#151321", fg=muted,
                 font=("DejaVu Sans", 8)).pack(side="left")
        mood_menu = tk.OptionMenu(mood_row, mood_choice_var,
                                  "Calm", "Curious", "Angry", "Scared", "Unstable",
                                  command=update_profile)
        mood_menu.configure(bg="#342b4c", fg="#ffffff", activebackground="#51416f",
                            activeforeground="#ffffff", relief="flat", bd=0,
                            highlightthickness=0, font=("DejaVu Sans", 8))
        mood_menu["menu"].configure(bg="#242033", fg="#ffffff", activebackground="#51416f",
                                    activeforeground="#ffffff")
        mood_menu.pack(side="right", fill="x", expand=True)
        mood_check = tk.Checkbutton(
            mood_area, text="Allow automatic mood changes", variable=auto_mood_var,
            command=update_profile, bg="#151321", fg="#eee9fa",
            activebackground="#151321", activeforeground="#ffffff",
            selectcolor="#342b4c", highlightthickness=0, font=("DejaVu Sans", 8)
        )
        mood_check.pack(anchor="w")
        tk.Label(
            mood_area,
            text="Moods influence pupil size, blinking and vein activity. Automatic changes let the eye shift mood over time.",
            anchor="w", justify="left", wraplength=250,
            bg="#151321", fg="#777287", font=("DejaVu Sans", 7)
        ).pack(anchor="w", pady=(0, 5))

    load_mood_controls(behavior.mode)

    section("Special effects")
    effect_area = tk.Frame(panel_content, bg="#151321")
    effect_area.pack(fill="x")
    effect_specs = [
        ("Effect intensity", "effect_intensity", 0, 2,
         "Controls how strong glitch, energy, distortion and spark bursts appear."),
        ("Effect frequency", "effect_frequency", 0, 2,
         "Controls how often automatic special effects happen. 0 disables them."),
    ]
    for label, key, low, high, description in effect_specs:
        line = tk.Frame(effect_area, bg="#151321")
        line.pack(fill="x", pady=1)
        label_area = tk.Frame(line, bg="#151321")
        label_area.pack(side="left", fill="x", expand=True)
        tk.Label(label_area, text=label, anchor="w", bg="#151321", fg=muted,
                 font=("DejaVu Sans", 8)).pack(anchor="w")
        tk.Label(label_area, text=description, anchor="w", justify="left",
                 wraplength=190, bg="#151321", fg="#777287",
                 font=("DejaVu Sans", 7)).pack(anchor="w")
        variable = tk.DoubleVar(value=profiles[behavior.mode][key])
        ambience_vars[key] = variable
        tk.Scale(line, from_=low, to=high, resolution=0.01, orient="horizontal",
                 variable=variable, command=update_profile, showvalue=False,
                 bg="#151321", fg="#eee9fa", troughcolor="#393149",
                 highlightthickness=0, activebackground=accent, bd=0, length=145
                 ).pack(side="right", fill="x", expand=True)

    effects_enabled_var = tk.BooleanVar(value=True)
    effects_enabled_check = tk.Checkbutton(
        effect_area, text="Enable automatic special effects", variable=effects_enabled_var,
        bg="#151321", fg="#eee9fa", activebackground="#151321",
        activeforeground="#ffffff", selectcolor="#342b4c",
        highlightthickness=0, font=("DejaVu Sans", 8)
    )
    effects_enabled_check.pack(anchor="w", pady=(2, 4))

    auto_behavior_var = tk.BooleanVar(value=True)
    auto_behavior_check = tk.Checkbutton(
        panel_content, text="Autonomous eye movement", variable=auto_behavior_var,
        bg="#151321", fg="#eee9fa", activebackground="#151321",
        activeforeground="#ffffff", selectcolor="#342b4c",
        highlightthickness=0, font=("DejaVu Sans", 9)
    )
    auto_behavior_check.pack(anchor="w", pady=(2, 4))

    section("Effects")
    glitch_var = tk.BooleanVar(value=True)
    glitch_check = tk.Checkbutton(
        panel_content, text="Glitch effects", variable=glitch_var,
        command=lambda: state.update(glitch_enabled=glitch_var.get()),
        bg="#151321", fg="#eee9fa", activebackground="#151321",
        activeforeground="#ffffff", selectcolor="#342b4c",
        highlightthickness=0, font=("DejaVu Sans", 9)
    )
    glitch_check.pack(anchor="w")

    def reset_customization():
        defaults = {
            "horror": {"blink_rate": 1.35, "idle_activity": 1.35, "gaze_response": 1.25, "pupil_reactivity": 1.35, "rotation_speed": 0.35, "pattern_drift": 0.45, "glow_pulse": 1.35, "rings": 1.15, "fibres": 1.45, "complexity": 1.15, "colour": (1.00, 0.07, 0.12), "iris_inner": (1.00, 0.30, 0.12), "iris_outer": (0.55, 0.015, 0.035), "sclera_colour": (0.97, 0.82, 0.78), "iris": 1.00, "pupil": 1.12, "veins": 1.65, "glow": 0.75, "iris_style": "Bloodfire", "pupil_style": "Vertical slit"},
            "cyber": {"blink_rate": 0.75, "idle_activity": 0.85, "gaze_response": 0.75, "pupil_reactivity": 0.85, "rotation_speed": 0.65, "pattern_drift": 1.25, "glow_pulse": 1.65, "rings": 1.65, "fibres": 1.25, "complexity": 1.35, "colour": (0.10, 0.68, 1.00), "iris_inner": (0.45, 0.95, 1.00), "iris_outer": (0.025, 0.24, 0.95), "sclera_colour": (0.72, 0.88, 1.00), "iris": 1.12, "pupil": 0.82, "veins": 0.30, "glow": 1.65, "iris_style": "Circuit", "pupil_style": "Cross"},
            "companion": {"blink_rate": 1.00, "idle_activity": 0.65, "gaze_response": 1.10, "pupil_reactivity": 0.75, "rotation_speed": 0.12, "pattern_drift": 0.18, "glow_pulse": 0.45, "rings": 0.65, "fibres": 0.85, "complexity": 0.9, "colour": (0.28, 0.72, 1.00), "iris_inner": (0.55, 0.88, 1.00), "iris_outer": (0.12, 0.38, 0.82), "sclera_colour": (1.00, 0.98, 0.94), "iris": 0.92, "pupil": 0.82, "veins": 0.55, "glow": 0.65, "iris_style": "Soft radial", "pupil_style": "Round"},
            "eldritch": {"blink_rate": 0.55, "idle_activity": 1.65, "gaze_response": 0.30, "pupil_reactivity": 1.60, "rotation_speed": 1.15, "pattern_drift": 1.55, "glow_pulse": 1.85, "rings": 1.45, "fibres": 1.65, "complexity": 1.7, "colour": (0.62, 0.18, 0.95), "iris_inner": (0.95, 0.28, 0.78), "iris_outer": (0.22, 0.025, 0.52), "sclera_colour": (0.72, 0.66, 0.82), "iris": 1.28, "pupil": 1.22, "veins": 1.35, "glow": 1.35, "iris_style": "Spiral", "pupil_style": "Star"},
        }
        profiles.update(defaults)
        for _mode, _values in ambience_defaults.items():
            profiles[_mode].update(_values)
        set_personality("horror")
        glitch_var.set(True)
        state["glitch_enabled"] = True

    make_button(panel_content, "Reset appearance & personality", reset_customization).pack(
        fill="x", pady=(16, 5)
    )
    tk.Label(
        panel_content,
        text="Shortcuts: 1–4 personalities  •  R random\nG glitch  •  B blink  •  F fullscreen  •  C panel",
        justify="left", bg="#151321", fg=muted,
        font=("DejaVu Sans", 8), wraplength=250
    ).pack(anchor="w", pady=(10, 0))


    def toggle_panel():
        if panel_visible["value"]:
            root.withdraw()
        else:
            root.deiconify()
        panel_visible["value"] = not panel_visible["value"]


    def set_fullscreen(on):
        if on == view["full"]:
            return
        if on:
            view["size"] = pygame.display.get_surface().get_size()
            pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            pygame.display.set_mode(view["size"], pygame.RESIZABLE)
        view["full"] = on

    def on_move(e):
        now = time.perf_counter()

        dt = max(
            now - state["prev_t"],
            1e-3
        )

        state["speed"] = np.hypot(
            e.x - state["prev_mx"],
            e.y - state["prev_my"]
        ) / dt

        state["mx"] = float(e.x)
        state["my"] = float(e.y)

        state["prev_mx"] = float(e.x)
        state["prev_my"] = float(e.y)
        state["prev_t"] = now

    def on_click(e):
        t_now = time.perf_counter() - t0

        state["clicks"] = [
            c for c in state["clicks"]
            if t_now - c < 1.5
        ] + [t_now]

    lbl.bind("<Motion>", on_move)
    lbl.bind("<Button-1>", on_click)

    def on_key(e):
        key = e.keysym.lower()

        modes = {
            "1": "horror",
            "2": "cyber",
            "3": "companion",
            "4": "eldritch",
        }

        if key in modes:
            set_personality(modes[key])
            root.title(f"Crimson Eye 2.0 — {behavior.mode.upper()}")

        elif key == "r":
            behavior.random_mode()
            active_mode["name"] = behavior.mode
            for name, button in personality_buttons.items():
                button.configure(bg="#51416f" if name == behavior.mode else "#242033")
            load_profile_controls(behavior.mode)
            load_behavior_controls(behavior.mode)
            root.title(f"Crimson Eye 2.0 — {behavior.mode.upper()}")

        elif key == "g":
            state["glitch_enabled"] = not state["glitch_enabled"]
            glitch_var.set(state["glitch_enabled"])

            print(
                f"[CRIMSON] Glitch: "
                f"{'ON' if state['glitch_enabled'] else 'OFF'}"
            )

        elif key == "c":
            toggle_panel()

        elif key == "b":
            state["clicks"].append(
                time.perf_counter() - t0
            )

        elif key == "f":
            set_fullscreen(not view["full"])

        elif key == "escape":
            set_fullscreen(False)

    root.bind_all("<KeyPress>", on_key)
    root.focus_set()

    t0 = time.perf_counter()

    def tick():
        global s

        frame_start = time.perf_counter()
        t_now = frame_start - t0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                root.destroy()
                return
            if event.type == pygame.MOUSEMOTION:
                on_move(SimpleNamespace(x=event.pos[0], y=event.pos[1]))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                on_click(None)
            elif event.type == pygame.KEYDOWN:
                on_key(SimpleNamespace(keysym=pygame.key.name(event.key)))

        # Remove expired click events
        state["clicks"] = [
            c for c in state["clicks"]
            if t_now - c < 1.5
        ]

        state["speed"] *= 0.85

        width, height = pygame.display.get_surface().get_size()

        new_c = max(1, width // CW)
        new_r = max(1, height // CH)

        if new_c != C or new_r != R:
            s = resize_renderer(width, height)

            state["mx"] = EX
            state["my"] = EY

            behavior.target_x = EX
            behavior.target_y = EY

            behavior.offset_x = 0.0
            behavior.offset_y = 0.0

        active_profile = profiles[behavior.mode]
        if auto_behavior_var.get():
            mx, my, auto_clicks = behavior.update(
                t_now, state["mx"], state["my"], active_profile
            )
        else:
            behavior.event_type = None
            behavior.offset_x *= 0.88
            behavior.offset_y *= 0.88
            mx = state["mx"] + behavior.offset_x
            my = state["my"] + behavior.offset_y
            auto_clicks = []

        clicks = state["clicks"] + auto_clicks

        # Mood and visual effects keep running even when autonomous gaze is disabled.
        current_mood, effect_amount = behavior.update_ambience(t_now, active_profile)
        frame_profile = active_profile.copy()
        frame_profile["_mood"] = current_mood
        frame_profile["_mood_drive"] = 1.0 if current_mood != active_profile.get("mood", "Calm") else 0.0
        frame_profile["_effect_type"] = behavior.effect_type
        frame_profile["_effect_amount"] = effect_amount
        frame_profile["_effects_enabled"] = effects_enabled_var.get()

        # Measure rendering
        render_start = time.perf_counter()

        CRIMSON[:] = profiles[behavior.mode]["colour"]
        frame = render_live(
            t_now,
            mx,
            my,
            state["speed"],
            clicks,
            s,
            glitch_enabled=state["glitch_enabled"],
            custom=frame_profile
        )

        render_end = time.perf_counter()

        # Measure PIL -> Tkinter conversion
        surf = pygame.image.frombuffer(frame, (W, H), "RGB")
        image_end = time.perf_counter()

        screen = pygame.display.get_surface()
        screen.fill((0, 0, 0))
        screen.blit(surf, (0, 0))
        pygame.display.flip()

        display_end = time.perf_counter()

        # Performance statistics
        if not hasattr(tick, "frames"):
            tick.frames = 0
            tick.last_fps = time.perf_counter()

            tick.render_times = []
            tick.image_times = []
            tick.display_times = []

        tick.frames += 1

        tick.render_times.append(
            (render_end - render_start) * 1000
        )

        tick.image_times.append(
            (image_end - render_end) * 1000
        )

        tick.display_times.append(
            (display_end - image_end) * 1000
        )

        if display_end - tick.last_fps >= 2.0:
            print(
                f"\n[CRIMSON] Performance at {W}x{H}"
            )

            print(
                f"FPS: {tick.frames / (display_end - tick.last_fps):.1f}"
            )

            print(
                f"Renderer: {np.mean(tick.render_times):.1f} ms"
            )

            print(
                f"Image conversion: {np.mean(tick.image_times):.1f} ms"
            )

            print(
                f"Display: {np.mean(tick.display_times):.1f} ms"
            )

            # Detailed renderer profiling
            frames = PROFILE_TOTALS["frames"]

            if frames:
                print("\n--- Renderer breakdown ---")

                for name, total in PROFILE_TOTALS.items():
                    if name != "frames":
                        print(
                            f"{name}: {total / frames:.2f} ms"
                        )

                PROFILE_TOTALS.clear()
                PROFILE_TOTALS["frames"] = 0

            tick.frames = 0
            tick.last_fps = display_end

            tick.render_times.clear()
            tick.image_times.clear()
            tick.display_times.clear()

        elapsed = time.perf_counter() - frame_start

        delay = max(
            1,
            int((1 / 60 - elapsed) * 1000)
        )

        root.after(delay, tick)

    tick()
    root.mainloop()
    pygame.quit()
