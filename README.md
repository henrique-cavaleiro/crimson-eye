# Crimson Eye

A real-time 3D ASCII eyeball that follows your mouse, with four personalities
(Horror, Cyber, Companion, Eldritch).

![Crimson Eye, Horror personality](img/image.png)
  
| Folder | What it is |
| --- | --- |
| `python/` | The original version: NumPy + Numba rendering, pygame display, Tk settings |
| `rust/` | Rust port with an egui settings panel and GPU (OpenGL) or CPU rendering |
| `plasma/` | KDE Plasma 6 wallpaper that sits under the desktop icons |

## Python
  
```sh
cd python
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python crimson_eye.py
```

Keys: `1`–`4` personality, `R` random, `G` glitch, `B` blink, `F` fullscreen, `C` settings.

## Rust

Needs Rust 1.85 or newer.

```sh
cd rust
cargo run --release
```

`V` switches between GPU and CPU. On Wayland compositors with layer shell,
`cargo run --release -- --background` draws it as a background layer
(options: `--mode 1-4`, `--fps N`, `--passthrough`).

## Plasma wallpaper

```sh
mkdir -p ~/.local/share/plasma/wallpapers
cp -r plasma/org.crimson.eye ~/.local/share/plasma/wallpapers/
systemctl --user restart plasma-plasmashell
```

Then choose **Crimson Eye** under *Desktop and Wallpaper*.

Limitations: it follows the mouse only over the visible desktop, does not react
to clicks, and pausing under maximised windows is experimental.

The shader sources are in `plasma/*.frag`. After editing them, rebuild with:

```sh
cd plasma
for n in cells text; do
  qsb --glsl "300 es,330" -o org.crimson.eye/contents/ui/$n.frag.qsb $n.frag
done
```

`qsb` is part of Qt Shader Tools.

---

## Personalities

| Horror | Eldritch |
| --- | --- |
| ![Horror](img/image-4.png) | ![Eldritch](img/image-1.png) |
| **Companion** | **Cyber** |
| ![Companion](img/image-2.png) | ![Cyber](img/image-3.png) |

## Credits

The wallpaper's character atlas was rendered from DejaVu Sans Mono Bold.

## License

[MIT](LICENSE)
