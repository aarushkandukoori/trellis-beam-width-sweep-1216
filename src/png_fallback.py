"""Pure standard library PNG line plot, used only if matplotlib is unavailable.

Helper for a toy illustration on synthetic data. It draws the same two panels
as the matplotlib path, in grayscale, with a tiny 3x5 bitmap font, so the demo
still writes results/figure.png on a machine without numpy or matplotlib.
"""

import math
import struct
import zlib

# 3x5 bitmap glyphs, rows top to bottom, "1" means an inked pixel.
_FONT = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111",
    "3": "111001111001111", "4": "101101111001001", "5": "111100111001111",
    "6": "111100111101111", "7": "111001001010010", "8": "111101111101111",
    "9": "111101111001111", "A": "010101111101101", "B": "110101110101110",
    "C": "011100100100011", "D": "110101101101110", "E": "111100110100111",
    "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "J": "001001001101010", "K": "101101110101101",
    "L": "100100100100111", "M": "101111111101101", "N": "110101101101101",
    "O": "010101101101010", "P": "110101110100100", "Q": "010101101110011",
    "R": "110101110101101", "S": "011100010001110", "T": "111010010010010",
    "U": "101101101101111", "V": "101101101101010", "W": "101101111111101",
    "X": "101101010101101", "Y": "101101010010010", "Z": "111001010100111",
    " ": "000000000000000", ".": "000000000000010", ",": "000000000010100",
    "-": "000000111000000", "(": "010100100100010", ")": "010001001001010",
    "/": "001001010100100", "%": "101001010100101", "=": "000111000111000",
    ":": "000010000010000", "^": "010101000000000", "+": "000010111010000",
    "?": "111001010000010",
}

SERIES_STYLE = [(0, 0), (90, 8), (150, 3)]   # (gray level, dash length)
HLINE_STYLE = [(60, 5), (120, 2), (60, 5)]


class Canvas:
    """8-bit grayscale pixel buffer with lines, dots, text and PNG output."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, g=0, r=0):
        cx, cy = int(round(x)), int(round(y))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                xx, yy = cx + dx, cy + dy
                if 0 <= xx < self.w and 0 <= yy < self.h:
                    self.px[yy * self.w + xx] = g

    def line(self, x0, y0, x1, y1, g=0, r=0, dash=0):
        """Sampled straight line. dash > 0 draws on and off runs of that length."""
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            if dash and (i // dash) % 2 == 1:
                continue
            t = i / n
            self.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, g, r)

    def text(self, x, y, s, scale=2, g=0, anchor="left"):
        s = s.upper()
        adv = 4 * scale
        width = len(s) * adv - scale
        x = int(round(x))
        y = int(round(y))
        if anchor == "center":
            x -= width // 2
        elif anchor == "right":
            x -= width
        for k, ch in enumerate(s):
            bits = _FONT.get(ch, _FONT["?"])
            for row in range(5):
                for col in range(3):
                    if bits[row * 3 + col] == "1":
                        for dy in range(scale):
                            for dx in range(scale):
                                xx = x + k * adv + col * scale + dx
                                yy = y + row * scale + dy
                                if 0 <= xx < self.w and 0 <= yy < self.h:
                                    self.px[yy * self.w + xx] = g

    def save(self, path):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # PNG filter type 0 for every row
            raw += self.px[y * self.w:(y + 1) * self.w]

        def chunk(tag, data):
            body = tag + data
            crc = zlib.crc32(body) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def nice_ticks(lo, hi, n=5, mults=(1, 2, 2.5, 5, 10)):
    """Round tick positions covering [lo, hi]."""
    span = (hi - lo) or 1.0
    mag = 10 ** math.floor(math.log10(span / n))
    step = mults[-1] * mag
    for m in mults:
        if span / (m * mag) <= n:
            step = m * mag
            break
    ticks = []
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-12:
        ticks.append(v)
        v += step
    return ticks


def _fmt(t):
    t = round(t, 6)
    if abs(t) < 1e-12:
        t = 0.0
    return "%g" % t


def _panel(cv, box, p):
    """Draw one panel: axes, ticks, labels, reference lines, series, legend."""
    x0, y0, x1, y1 = box
    xs_all = [a for s in p["series"] for a in s[1]]
    ys_all = [b for s in p["series"] for b in s[2]] + [h[1] for h in p.get("hlines", [])]
    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(ys_all), max(ys_all)
    xpad = 0.04 * ((xmax - xmin) or 1.0)
    ypad = 0.06 * ((ymax - ymin) or 1.0)
    xmin, xmax, ymin, ymax = xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad

    def X(a):
        return x0 + (a - xmin) / (xmax - xmin) * (x1 - x0)

    def Y(b):
        return y1 - (b - ymin) / (ymax - ymin) * (y1 - y0)

    for a, b, c, d in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x0, y1, x1, y1), (x0, y0, x0, y1)):
        cv.line(a, b, c, d)
    for t in nice_ticks(xmin, xmax, n=6, mults=(1, 2, 5, 10)):
        cv.line(X(t), y1, X(t), y1 + 5)
        cv.text(X(t), y1 + 9, _fmt(t), anchor="center")
    for t in nice_ticks(ymin, ymax):
        cv.line(x0 - 5, Y(t), x0, Y(t))
        cv.text(x0 - 8, Y(t) - 5, _fmt(t), anchor="right")
    cv.text((x0 + x1) / 2, y1 + 30, p["xlabel"], anchor="center")
    cv.text(x0, y0 - 14, p["ylabel"])
    cv.text((x0 + x1) / 2, y0 - 32, p["title"], anchor="center")

    legend = []
    for j, (label, yv) in enumerate(p.get("hlines", [])):
        g, dash = HLINE_STYLE[j % len(HLINE_STYLE)]
        cv.line(x0, Y(yv), x1, Y(yv), g=g, dash=dash)
        legend.append((label, g, dash, False))
    for label, xs, ys, k in p["series"]:
        g, dash = SERIES_STYLE[k % len(SERIES_STYLE)]
        pts = [(X(a), Y(b)) for a, b in zip(xs, ys)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            cv.line(ax, ay, bx, by, g=g, r=1, dash=dash)
        for ax, ay in pts:
            cv.dot(ax, ay, g=g, r=3)
        legend.append((label, g, dash, True))

    lx, ly = x1 - 150, y0 + 8
    for i, (label, g, dash, marker) in enumerate(legend):
        yy = ly + 16 * i + 5
        cv.line(lx, yy, lx + 24, yy, g=g, r=1 if marker else 0, dash=dash)
        if marker:
            cv.dot(lx + 12, yy, g=g, r=3)
        cv.text(lx + 30, yy - 5, label)


def draw_figure(path, title, panels, w=900, h=600):
    """Draw side by side panels and save a grayscale PNG of size w x h."""
    cv = Canvas(w, h)
    cv.text(w / 2, 10, title, anchor="center")
    pw = w // len(panels)
    for i, p in enumerate(panels):
        _panel(cv, (i * pw + 80, 75, (i + 1) * pw - 20, h - 80), p)
    cv.save(path)
