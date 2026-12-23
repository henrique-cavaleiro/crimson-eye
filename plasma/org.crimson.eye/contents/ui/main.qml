import QtQuick
import QtQuick.Window
import org.kde.plasma.plasmoid
import "profiles.js" as Profiles

WallpaperItem {
    id: root

    readonly property int mode: Math.max(0, Math.min(3, root.configuration.Mode))
    readonly property var p: Profiles.load(mode, root.configuration.Custom)
    onModeChanged: resetBehaviour()
    readonly property real dpr: Screen.devicePixelRatio
    readonly property vector2d res: Qt.vector2d(Math.round(width * dpr), Math.round(height * dpr))
    readonly property vector2d grid: Qt.vector2d(Math.max(1, Math.floor(res.x / 9)), Math.max(1, Math.floor(res.y / 16)))

    property point last: Qt.point(width / 2, height / 2)
    property point gaze: Qt.point(width / 2, height / 2)
    property real start: Date.now()
    property real previous: 0
    property point before: last
    property real speed: 0

    // behaviour state
    property var auto: ({ target: null, ox: 0, oy: 0, next: 2, event: null, mood: 0, moodUntil: 0, moodNext: 3, fx: null, fxNext: 4, clicks: [] })

    function gauss(x) { return Math.exp(-x * x) }
    function clamp(x, a, b) { return Math.max(a, Math.min(b, x)) }
    function rand(a, b) { return a + (b - a) * Math.random() }
    function vec(c) { const q = Qt.color(c); return Qt.vector3d(q.r, q.g, q.b) }

    function resetBehaviour() {
        const s = auto, t = (Date.now() - start) / 1000
        s.event = null; s.fx = null; s.ox = 0; s.oy = 0; s.mood = p.mood
        s.moodUntil = 0; s.moodNext = 0; s.fxNext = 0; s.next = t + 1.5
    }

    function tick() {
        const t = (Date.now() - start) / 1000, dt = Math.max(0.001, t - previous), s = auto, c = root.configuration
        previous = t
        speed = Math.hypot(last.x - before.x, last.y - before.y) * dpr / dt
        before = last
        const w = grid.x * 9, h = grid.y * 16, er = 360 * h / 704
        let mx = last.x * dpr, my = last.y * dpr

        // moods
        if (!p.autoMood) s.mood = p.mood
        else {
            if (t >= s.moodNext) {
                const choices = [[2, 3, 4, 1], [1, 0, 4, 3], [0, 1, 3], [4, 1, 3, 2]][mode]
                s.mood = choices[Math.floor(Math.random() * choices.length)]
                s.moodUntil = t + rand(2.5, 6)
                s.moodNext = t + rand(5, 10)
            }
            if (t >= s.moodUntil) s.mood = p.mood
        }
        const m = s.mood

        // special effects: 0 glitch, 1 surge, 2 distortion, 3 sparks
        if (p.fxfreq > 0.01 && t >= s.fxNext) {
            s.fx = { kind: Math.floor(Math.random() * 4), a: t, b: t + rand(0.35, 0.9) }
            s.fxNext = t + rand(4, 9) / Math.max(0.25, p.fxfreq)
        }
        if (p.fxfreq <= 0.01 || (s.fx && t >= s.fx.b)) s.fx = null
        const on = s.fx && c.Effects
        const kind = on ? s.fx.kind : -1
        const amount = on ? Math.sin(Math.PI * clamp((t - s.fx.a) / (s.fx.b - s.fx.a), 0, 1)) : 0

        // autonomous glances, blinks, twitches and stares
        if (c.Autonomous) {
            const cfg = [[1, 3, 0.85, 0.95, 0.22], [2, 4.5, 0.5, 0.85, 0.12], [2.5, 5, 0.35, 0.65, 0.16], [1.5, 4, 0.9, 0.9, 0.045]][mode]
            const activity = clamp(p.activity * [0.78, 1.12, 1.22, 1.35, 1.45][m], 0, 2)
            if (t >= s.next && activity > 0.01) {
                const u = Math.random(), k = u < 0.4 ? 0 : u < 0.6 ? 1 : u < 0.85 ? 2 : 3
                s.event = { kind: k, a: t, b: t + rand(0.35, 1.5) }
                const ang = rand(0, 2 * Math.PI), dist = rand(0.2, 1) * er * cfg[2]
                s.target = k === 3 ? Qt.point(w / 2, h / 2) : Qt.point(w / 2 + Math.cos(ang) * dist, h / 2 + Math.sin(ang) * dist)
                if (k === 1) s.clicks.push(t)
                s.next = t + rand(cfg[0], cfg[1]) / activity
            }
            let weight = 0
            if (s.event) {
                if (t < s.event.b) weight = Math.max(0, Math.min(1, (t - s.event.a) / 0.2, (s.event.b - t) / 0.35))
                else s.event = null
            }
            let resp = cfg[4] * p.gaze * [0.82, 1.12, 1.25, 1.42, 1.55][m]
            if (s.event && s.event.kind === 2) resp = Math.min(resp * 2.5, 0.8)
            resp = Math.min(resp, 1)
            const tx = s.target ? s.target.x : mx, ty = s.target ? s.target.y : my
            s.ox += ((tx - mx) * weight * cfg[3] - s.ox) * resp
            s.oy += ((ty - my) * weight * cfg[3] - s.oy) * resp
        } else { s.ox *= 0.88; s.oy *= 0.88; s.clicks = [] }
        mx += s.ox
        my += s.oy
        s.clicks = s.clicks.filter(x => t - x < 1.5)

        gaze = Qt.point(gaze.x + (mx - gaze.x) * 0.28, gaze.y + (my - gaze.y) * 0.28)
        const beat = t % 0.85
        const pu = Math.min(1.2, gauss((beat - 0.1) / 0.06) + 0.6 * gauss((beat - 0.26) / 0.05))
        const drive = m !== p.mood ? 1 : 0.35
        const rate = p.blink * (1 + ([0.82, 1.0, 0.92, 1.45, 1.2][m] - 1) * drive)
        let open = 1
        if (rate > 0.01) { const iv = 4.3 / rate; open -= 0.97 * gauss((t % iv - (iv - 0.3)) / 0.065) }
        const near = clamp(1.25 - Math.hypot(mx - w / 2, my - h / 2) / er, 0, 1)
        let pr = 0.36 + 0.08 * Math.sin(t * 0.9) - 0.15 * near * p.react + 0.05 * pu + 0.12 * p.react * clamp((speed - 200) / 1500, 0, 1)
        let glitch = 0
        for (const x of s.clicks) {
            open *= 1 - 0.78 * gauss((t - x - 0.04) / 0.05)
            pr += 0.22 * gauss((t - x - 0.2) / 0.22)
            glitch = Math.max(glitch, 0.85 * gauss((t - x - 0.05) / 0.09))
        }
        if (kind === 0) glitch = Math.max(glitch, 0.85 * gauss(0.02 * (1 - amount) / 0.09))
        const surge = kind === 1 ? amount * p.fxint : 0

        eye.t = t
        eye.pu = pu
        eye.open_ = clamp(open, 0, 1.15)
        eye.pr = clamp(pr * p.pupil * [1.0, 1.08, 0.78, 1.28, 1.16][m], 0.18, 0.96)
        eye.mouse = Qt.vector2d(mx, my)
        eye.yaw = clamp(Math.atan2(gaze.x - w / 2, 540) * 1.25, -0.62, 0.62) + 0.012 * Math.sin(t * 37) * Math.sin(t * 3.1)
        eye.pitch = clamp(Math.atan2(gaze.y - h / 2, 540) * 1.25, -0.48, 0.48)
        eye.veins = p.veins * [0.72, 0.90, 1.30, 1.42, 1.55][m] * (1 + surge * 0.85)
        eye.glow = p.glow * (1 + 0.11 * p.glowpulse * Math.sin(t * (1 + p.glowpulse * 4))) * (1 + surge * 0.65)
        eye.glitch = c.Glitch ? glitch : 0
        eye.distortion = kind === 2 ? 0.035 * amount * p.fxint : 0
        eye.sparks = kind === 3 ? amount : 0
        eye.spark_gain = amount * p.fxint
    }

    // gaze is kept in physical pixels
    Component.onCompleted: gaze = Qt.point(width * dpr / 2, height * dpr / 2)

    Loader { id: cover; source: "Covered.qml" }
    Timer { interval: 33; running: true; repeat: true; triggeredOnStart: true
        onTriggered: if (!(cover.item && cover.item.covered())) root.tick() }

    // invisible layer above the icons; passive handlers do not take clicks
    Item {
        parent: root.Window.contentItem
        anchors.fill: parent
        z: 9999
        HoverHandler { onPointChanged: if (hovered) root.last = point.position }
    }

    Image { id: samplesImage; source: "samples.png"; visible: false; smooth: false }
    Image { id: veinsImage; source: "veins.png"; visible: false; smooth: false }
    Image { id: fontImage; source: "font.png"; visible: false; smooth: false }

    // pass 1: one pixel per character cell
    ShaderEffect {
        id: eye
        width: root.grid.x; height: root.grid.y
        blending: false
        property var samples: samplesImage
        property var veinmap: veinsImage
        property real t: 0
        property real yaw: 0
        property real pitch: 0
        property real pr: 0.4
        property real pu: 0
        property real open_: 1
        property real glow: 1
        property real iris: 0.4 * root.p.iris
        property real veins: 1
        property real vpulse: root.p.vpulse
        property real spread: root.p.spread
        property real vglow: root.p.vglow
        property real rings: root.p.rings
        property real fibres: root.p.fibres
        property real complexity: root.p.complexity
        property real spin: root.p.rotation
        property real drift: root.p.drift
        property real glitch: 0
        property real distortion: 0
        property real sparks: 0
        property real spark_gain: 0
        property int iris_style: root.p.irisStyle
        property int pupil_style: root.p.pupilStyle
        property vector2d gridSize: root.grid
        property vector2d mouse: Qt.vector2d(0, 0)
        property vector3d base: root.vec(root.p.base)
        property vector3d inner_: root.vec(root.p.inner)
        property vector3d outer_: root.vec(root.p.outer)
        property vector3d sclera: root.vec(root.p.sclera)
        fragmentShader: "cells.frag.qsb"
    }
    ShaderEffectSource {
        id: cellTexture
        sourceItem: eye
        hideSource: true
        textureSize: Qt.size(root.grid.x, root.grid.y)
        smooth: false
        visible: false
    }

    // pass 2: stamp the characters at physical pixel size
    ShaderEffect {
        width: root.res.x / root.dpr; height: root.res.y / root.dpr
        property var cells: cellTexture
        property var font: fontImage
        property vector2d res: root.res
        property vector2d gridSize: root.grid
        fragmentShader: "text.frag.qsb"
    }
}
