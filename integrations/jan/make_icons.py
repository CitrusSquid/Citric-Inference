#!/usr/bin/env python3
"""Generate the Citric Inference application icon from avatar-source.jpg.

    python integrations/jan/make_icons.py [OUT_DIR]     # default: integrations/jan/icons/

Produces crisp multi-size PNGs, a Windows .ico, a macOS .icns, citric-icon.png, and an SVG wrapper
(rulith-icon.svg) from the Citrus Squid avatar by removing the outer black background with an
edge-seeded flood fill while preserving dark outlines, pupils, and eyes. Needs Pillow and numpy.
"""
import base64
import collections
import io
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SOURCE = os.path.join(HERE, "icons", "avatar-source.jpg")

# What Tauri's bundle.icon list and the Windows Store tiles expect
NAMED = {
    32: "32x32.png",
    64: "64x64.png",
    128: "128x128.png",
    256: "128x128@2x.png",
    512: "icon.png",
}
TILES = {
    30: "Square30x30Logo.png",
    44: "Square44x44Logo.png",
    71: "Square71x71Logo.png",
    89: "Square89x89Logo.png",
    107: "Square107x107Logo.png",
    142: "Square142x142Logo.png",
    150: "Square150x150Logo.png",
    284: "Square284x284Logo.png",
    310: "Square310x310Logo.png",
    50: "StoreLogo.png",
}
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICNS_SIZES = (16, 32, 64, 128, 256, 512)


def cutout_avatar(source_path, pad_ratio=0.05):
    """Load avatar image, remove outer black background via flood fill, trim and center on square."""
    im = Image.open(source_path).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    h, w, _ = arr.shape

    # Identify near-black pixels (JPEG artifacts around pure black can reach ~18-24)
    lum = arr.max(axis=2)
    is_dark = lum <= 28

    # Edge-seeded BFS flood fill so dark interior details (eyes, outlines) stay opaque
    bg = np.zeros((h, w), dtype=bool)
    q = collections.deque()

    def push(y, x):
        if 0 <= y < h and 0 <= x < w and not bg[y, x] and is_dark[y, x]:
            bg[y, x] = True
            q.append((y, x))

    for x in range(w):
        push(0, x)
        push(h - 1, x)
    for y in range(h):
        push(y, 0)
        push(y, w - 1)

    while q:
        y, x = q.popleft()
        push(y - 1, x)
        push(y + 1, x)
        push(y, x - 1)
        push(y, x + 1)

    alpha = np.where(bg, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L")
    # Gentle edge feathering for crisp anti-aliasing against light and dark taskbars
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    alpha_arr = np.asarray(alpha_img, dtype=np.float32) / 255.0
    # Push solidly opaque core back to 1.0 and tiny noise to 0.0
    alpha_arr = np.clip((alpha_arr - 0.12) / (0.88 - 0.12), 0.0, 1.0)
    # Also ensure strictly background pixels remain transparent
    alpha_u8 = np.rint(alpha_arr * 255.0).astype(np.uint8)

    rgba = np.dstack([arr, alpha_u8])
    cut = Image.fromarray(rgba, mode="RGBA")

    # Trim tightly to non-transparent bounding box
    bbox = cut.getbbox()
    if bbox:
        cut = cut.crop(bbox)

    cw, ch = cut.size
    side = max(cw, ch)
    pad = int(round(side * pad_ratio))
    canvas_size = side + 2 * pad
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    canvas.paste(cut, ((canvas_size - cw) // 2, (canvas_size - ch) // 2), cut)
    return canvas


def render(master, size):
    """Downscale master square RGBA image cleanly to size x size."""
    if master.size == (size, size):
        return master.copy()
    return master.resize((size, size), Image.Resampling.LANCZOS)


def png_bytes(master, size):
    buf = io.BytesIO()
    render(master, size).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def ico(images):
    """ICO with PNG payloads - supported by Windows Vista and later at every size."""
    head = struct.pack("<HHH", 0, 1, len(images))
    entries, blobs = b"", b""
    offset = len(head) + 16 * len(images)
    for size, data in images:
        entries += struct.pack(
            "<BBBBHHII",
            size if size < 256 else 0,
            size if size < 256 else 0,
            0,
            0,
            1,
            32,
            len(data),
            offset,
        )
        blobs += data
        offset += len(data)
    return head + entries + blobs


def icns(images):
    """ICNS with PNG payloads. Only the sizes macOS actually reads are emitted."""
    types = {16: b"icp4", 32: b"icp5", 64: b"icp6", 128: b"ic07", 256: b"ic08", 512: b"ic09"}
    body = b""
    for size, data in images:
        if size in types:
            body += types[size] + struct.pack(">I", len(data) + 8) + data
    return b"icns" + struct.pack(">I", len(body) + 8) + body


def svg_wrapper(png_256_bytes):
    """Wrap the 256x256 icon PNG in an SVG so any SVG image slot displays the Citrus Squid avatar."""
    b64 = base64.b64encode(png_256_bytes).decode("ascii")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" role="img">
  <title>Citric Inference</title>
  <image href="data:image/png;base64,{b64}" x="0" y="0" width="256" height="256" preserveAspectRatio="xMidYMid meet"/>
</svg>
"""


def main():
    out = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "icons")
    source = os.path.join(out, "avatar-source.jpg")
    if not os.path.isfile(source):
        source = DEFAULT_SOURCE
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Avatar source image not found: {source}")

    os.makedirs(out, exist_ok=True)
    master = cutout_avatar(source, pad_ratio=0.04)

    cache = {}

    def get(size):
        if size not in cache:
            cache[size] = png_bytes(master, size)
        return cache[size]

    for size, name in list(NAMED.items()) + list(TILES.items()):
        with open(os.path.join(out, name), "wb") as f:
            f.write(get(size))
    with open(os.path.join(out, "citric-icon.png"), "wb") as f:
        f.write(get(256))
    with open(os.path.join(out, "rulith-icon.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(svg_wrapper(get(256)))
    with open(os.path.join(out, "icon.ico"), "wb") as f:
        f.write(ico([(s, get(s)) for s in ICO_SIZES]))
    with open(os.path.join(out, "icon.icns"), "wb") as f:
        f.write(icns([(s, get(s)) for s in ICNS_SIZES]))

    print("wrote %d icon files to %s" % (len(NAMED) + len(TILES) + 4, out))


if __name__ == "__main__":
    main()
