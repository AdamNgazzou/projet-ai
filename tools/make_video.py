"""Render the 1-minute project video (1920x1080, 30 fps) from real project data.

Usage:
  python tools/make_voice.py                         # narration clips (needs internet)
  python tools/make_video.py --preview 2.0,9.5,20   # save still frames (seconds) to build/video/preview_*.png
  python tools/make_video.py                         # render build/video/video.mp4 (no audio)
  python tools/make_audio.py                         # voice + music, then the final video with sound
"""
import argparse
import json
import pickle
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Circle, Wedge, Rectangle, Polygon
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from video_script import SCENES  # noqa: E402

OUT = ROOT / "build" / "video"
W, H, FPS = 1920, 1080, 30
LEAD, TAIL, END_HOLD = 0.30, 0.55, 1.4   # silence before/after each voice line, extra hold at the end

# ---------- design system ----------
BG_IN, BG_OUT = np.array([0x15, 0x1C, 0x36]) / 255, np.array([0x06, 0x09, 0x14]) / 255
TEXT, MUTED, FAINT = "#F4F6FB", "#8F9AC0", "#3A4468"
YELLOW, CYAN, PINK, GREEN, PURPLE = "#FFC94D", "#3DD6F5", "#FF5C8A", "#2EE6A8", "#A78BFA"
CARD, CARD_EDGE = "#121933", "#27315A"
LEVEL_COLORS = {"Low": GREEN, "Medium": CYAN, "High": YELLOW, "Peak": PINK}

FONT_DIR = Path("/mnt/c/Windows/Fonts")


def font(name):
    path = FONT_DIR / name
    return FontProperties(fname=str(path)) if path.exists() else FontProperties(family="DejaVu Sans")


F_BOLD, F_SEMI, F_REG, F_LIGHT = (font("segoeuib.ttf"), font("segoeuisl.ttf"), font("segoeui.ttf"),
                                  font("segoeuil.ttf"))

DATA = pickle.load(open(OUT / "data.pkl", "rb"))
DUR = json.load(open(OUT / "durations.json"))
CHAPTERS = {"title": "Intro", "data": "Data", "pipeline": "Pipeline", "split": "Validation",
            "clusters": "Day types", "models": "Models", "forecast": "Forecast", "extras": "More tasks",
            "conclusion": "Takeaways"}

# Scene timeline: each scene lasts its voice line plus a short lead and tail
TIMELINE, t0 = [], 0.0
for key, text in SCENES:
    d = LEAD + DUR[key] + TAIL + (END_HOLD if key == "conclusion" else 0)
    TIMELINE.append((key, text, t0, d))
    t0 += d
TOTAL = t0


# ---------- helpers ----------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3  # ease-out cubic


def ease_io(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def prog(t, start, dur):
    return ease((t - start) / dur)


def make_background():
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx - W * 0.35) / W) ** 2 + ((yy - H * 0.30) / H) ** 2)
    k = clamp_arr(r / 0.95)[..., None]
    img = BG_IN * (1 - k) + BG_OUT * k
    glow = np.exp(-(((xx - W * 0.88) / 420) ** 2 + ((yy - H * 0.12) / 300) ** 2))[..., None]  # yellow glow
    img = img + glow * (np.array([1.0, 0.79, 0.30]) * 0.06)
    # static dither (±1.5 levels of 255) so the dark gradient does not show banding rings after compression
    img = img + np.random.default_rng(0).uniform(-1.5, 1.5, img.shape) / 255
    return np.clip(img, 0, 1)


def clamp_arr(a):
    return np.clip(a, 0, 1)


BACKGROUND = make_background()


class Canvas:
    """One full-HD figure; coordinates in pixels, origin bottom-left."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)

    def start(self):
        self.fig.clf()
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.imshow(BACKGROUND, extent=[0, W, 0, H], origin="upper", zorder=0, aspect="auto")
        self.ax = ax
        return ax

    def text(self, x, y, s, size, color=TEXT, fp=F_REG, alpha=1.0, ha="left", va="baseline", z=5):
        if alpha <= 0.01:
            return None
        return self.ax.text(x, y, s, fontproperties=fp, fontsize=size * 0.72, color=color, alpha=clamp(alpha),
                            ha=ha, va=va, zorder=z)

    def card(self, x, y, w, h, alpha=1.0, face=CARD, edge=CARD_EDGE, r=22, lw=1.5, z=2):
        if alpha <= 0.01:
            return
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=face, ec=edge, lw=lw, alpha=clamp(alpha), zorder=z))

    def line(self, xs, ys, color, lw=3, alpha=1.0, z=4, glow=False):
        if alpha <= 0.01 or len(xs) < 2:
            return
        if glow:
            for k, a in [(5, 0.06), (3, 0.10), (1.8, 0.18)]:
                self.ax.plot(xs, ys, color=color, lw=lw * k, alpha=a * alpha, solid_capstyle="round", zorder=z - 1)
        self.ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, solid_capstyle="round", zorder=z)

    def render(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def bolt(c, x, y, size, color=YELLOW, a=1.0):
    pts = np.array([(0.58, 1.0), (0.08, 0.42), (0.44, 0.42), (0.32, 0.0), (0.92, 0.6), (0.54, 0.6)])
    c.ax.add_patch(Polygon(pts * size + [x, y], closed=True, fc=color, ec="none", alpha=a, zorder=6))


def check(c, x, y, r, color=GREEN, a=1.0):
    c.ax.add_patch(Circle((x, y), r, color=color, alpha=a, zorder=5))
    c.ax.plot([x - r * 0.5, x - r * 0.1, x + r * 0.55], [y, y - r * 0.4, y + r * 0.45], color="#0B1020",
              lw=r * 0.18, alpha=a, zorder=6, solid_capstyle="round")


def partial(xs, ys, p):
    """The first fraction p of a polyline, interpolating the last point."""
    n = len(xs)
    if p <= 0:
        return xs[:1], ys[:1]
    pos = p * (n - 1)
    i = int(pos)
    if i >= n - 1:
        return xs, ys
    f = pos - i
    return (np.append(xs[:i + 1], xs[i] + f * (xs[i + 1] - xs[i])),
            np.append(ys[:i + 1], ys[i] + f * (ys[i + 1] - ys[i])))


def headline(c, t, title, sub=None, a=1.0, y=930):
    p = prog(t, 0.0, 0.6)
    c.text(120, y - 18 * (1 - p), title, 58, TEXT, F_BOLD, alpha=a * p)
    if sub:
        p2 = prog(t, 0.15, 0.6)
        c.text(122, y - 62 - 14 * (1 - p2), sub, 27, MUTED, F_LIGHT, alpha=a * p2)


# ---------- scenes (t = local time in seconds, d = scene duration, a = scene opacity) ----------
def scene_title(c, t, d, a):
    prof = DATA["weekday_profile"]
    xs = np.linspace(120, 1800, 24 * 8)
    ys_raw = np.interp(np.linspace(0, 23, 24 * 8), np.arange(24), prof)
    ys = 215 + (ys_raw - ys_raw.min()) / (ys_raw.max() - ys_raw.min()) * 250
    p = ease_io(t / 2.6)
    px, py = partial(xs, ys, p)
    c.ax.fill_between(px, 195, py, color=YELLOW, alpha=0.045 * a, lw=0, zorder=2)
    c.line(px, py, YELLOW, lw=4, alpha=a, glow=True)
    if p > 0:
        c.ax.add_patch(Circle((px[-1], py[-1]), 9, color=YELLOW, alpha=a, zorder=6))
    for h in range(0, 24, 3):  # hour ticks under the curve
        x = 120 + h / 23 * 1680
        c.text(x, 160, f"{h:02d}h", 18, FAINT, F_REG, alpha=a * prog(t, 0.3 + h * 0.04, 0.4), ha="center")
    pt = prog(t, 0.2, 0.7)
    bolt(c, 118, 815, 28, a=a * pt)
    c.text(158, 820, "DAY-AHEAD FORECAST  ·  NEXT 24 HOURS", 22, YELLOW, F_SEMI, alpha=a * pt)
    c.text(116, 705 - 20 * (1 - pt), "Forecasting tomorrow's electricity,", 74, TEXT, F_BOLD, alpha=a * pt)
    p2 = prog(t, 0.45, 0.7)
    c.text(116, 615 - 20 * (1 - p2), "hour by hour.", 74, YELLOW, F_BOLD, alpha=a * p2)
    p3 = prog(t, 0.9, 0.7)
    c.text(120, 545, "Machine Learning  ·  Bachelor 3  ·  Project 2  ·  Horizon University", 26, MUTED, F_LIGHT,
           alpha=a * p3)


def scene_data(c, t, d, a):
    headline(c, t, "The data", "UCI Individual Household Electric Power Consumption  ·  CC BY 4.0", a)
    stats = [("2,075,259", "minute readings", 2075259), ("4 years", "Dec 2006 – Nov 2010", None),
             ("1 home", "Sceaux, near Paris", None)]
    for i, (big, small, count) in enumerate(stats):
        p = prog(t, 0.3 + i * 0.25, 0.6)
        y = 700 - i * 190
        c.card(120, y - 40, 470, 160, alpha=a * p)
        label = f"{int(count * ease_io((t - 0.3) / 1.6)):,}" if count else big
        c.text(160, y + 45, label, 54, YELLOW if i == 0 else TEXT, F_BOLD, alpha=a * p)
        c.text(162, y - 5, small, 25, MUTED, F_REG, alpha=a * p)
    # Daily consumption chart
    pc = prog(t, 0.5, 0.6)
    c.card(660, 180, 1140, 610, alpha=a * pc)
    s = DATA["daily_total"].dropna()
    roll = s.rolling(30, center=True).mean()
    x0, x1, y0, y1 = 720, 1760, 270, 700
    tx = (s.index - s.index[0]).days.to_numpy()
    X = x0 + tx / tx.max() * (x1 - x0)
    Y = y0 + (s.to_numpy() / 75) * (y1 - y0)
    pr = ease_io((t - 0.7) / 2.4)
    n = int(pr * len(X))
    if n > 1:
        c.ax.scatter(X[:n], Y[:n], s=5, color=CYAN, alpha=0.35 * a, lw=0, zorder=3)
        R = y0 + (roll.to_numpy() / 75) * (y1 - y0)
        ok = ~np.isnan(R[:n])
        c.line(X[:n][ok], R[:n][ok], YELLOW, lw=3.5, alpha=a, glow=True)
    for yr in [2007, 2008, 2009, 2010]:
        xx = x0 + (np.datetime64(f"{yr}-01-01") - s.index[0].to_datetime64()).astype("timedelta64[D]").astype(int) / tx.max() * (x1 - x0)
        c.ax.plot([xx, xx], [y0 - 10, y1], color=FAINT, lw=1, alpha=0.6 * a * pc, zorder=2)
        c.text(xx, y0 - 45, str(yr), 20, MUTED, F_REG, alpha=a * pc, ha="center")
    c.text(700, 740, "Daily energy (kWh)  ·  30-day average", 22, MUTED, F_SEMI, alpha=a * pc)
    # Callouts
    for k, (date, label, dx, dy) in enumerate([("2008-01-15", "Winter peaks", 0, 70),
                                               ("2008-08-12", "August dip", 70, 0)]):
        pa = prog(t, 2.7 + k * 0.6, 0.5)
        idx = s.index.get_indexer([np.datetime64(date)], method="nearest")[0]
        px_, py_ = X[idx], y0 + (roll.iloc[idx] / 75) * (y1 - y0)
        c.ax.plot([px_, px_ + dx * pa], [py_, py_ + dy * pa], color=TEXT, lw=1.5, alpha=a * pa, zorder=6)
        c.ax.add_patch(Circle((px_, py_), 7, color=TEXT, alpha=a * pa, zorder=6))
        if dy:
            c.text(px_, py_ + dy * pa + 12, label, 24, TEXT, F_SEMI, alpha=a * pa, ha="center")
        else:
            c.text(px_ + dx * pa + 10, py_ - 9, label, 24, TEXT, F_SEMI, alpha=a * pa)
    pe = prog(t, 3.9, 0.5)
    c.text(1760, 740, "Evening peak every day: 19h – 22h", 22, PINK, F_SEMI, alpha=a * pe, ha="right")


def node(c, x, y, w, h, title, lines, color, p, a):
    if p <= 0:
        return
    yy = y - 25 * (1 - p)
    c.card(x, yy, w, h, alpha=a * p, edge=color, lw=2.2)
    c.ax.add_patch(Rectangle((x + 24, yy + h - 30), 46, 6, color=color, alpha=a * p, zorder=4))
    c.text(x + 24, yy + h - 78, title, 30, TEXT, F_BOLD, alpha=a * p)
    for i, s in enumerate(lines):
        c.text(x + 24, yy + h - 125 - i * 38, s, 22, MUTED, F_REG, alpha=a * p)


def arrow(c, x0, x1, y, p, a, color=MUTED):
    if p <= 0:
        return
    xe = x0 + (x1 - x0) * p
    c.ax.plot([x0, xe], [y, y], color=color, lw=2.5, alpha=a, zorder=3, solid_capstyle="round")
    if p > 0.95:
        c.ax.plot([x1 - 14, x1, x1 - 14], [y + 10, y, y - 10], color=color, lw=2.5, alpha=a, zorder=3)


def scene_pipeline(c, t, d, a):
    headline(c, t, "One scikit-learn Pipeline", "Only what is known at midnight  ·  fitted on training folds only", a)
    nodes = [("Raw data", ["2.07 M minutes", "1.25% missing"], CYAN),
             ("Hourly kWh", ["mean power", "short gaps filled"], CYAN),
             ("Features", ["yesterday · last week", "7-day stats · calendar"], YELLOW),
             ("Transform", ["scale · one-hot", "K-means day type"], GREEN),
             ("Model", ["9 models compared", "TimeSeriesSplit"], GREEN),
             ("Outputs", ["24h + 90% band", "level · sub-meters"], PINK)]
    w, h, gap, x0, y = 248, 250, 42, 120, 420
    for i, (title, lines, col) in enumerate(nodes):
        x = x0 + i * (w + gap)
        node(c, x, y, w, h, title, lines, col, prog(t, 0.4 + i * 0.55, 0.5), a)
        if i < len(nodes) - 1:
            arrow(c, x + w + 6, x + w + gap - 6, y + h / 2, prog(t, 0.7 + i * 0.55, 0.35), a)
    # moving pulse once the flow is built
    if t > 3.8:
        u = ((t - 3.8) / 1.6) % 1
        px = x0 + u * (6 * w + 5 * gap)
        c.ax.add_patch(Circle((px, y - 30), 7, color=YELLOW, alpha=a * 0.9, zorder=6))
        c.ax.plot([x0, x0 + 6 * w + 5 * gap], [y - 30, y - 30], color=FAINT, lw=1.5, alpha=a, zorder=3)
    # leakage bracket under Features..Model
    pb = prog(t, 4.3, 0.6)
    bx0, bx1 = x0 + 2 * (w + gap), x0 + 4 * (w + gap) + w
    if pb > 0:
        yb = 330
        c.ax.plot([bx0, bx0, bx0 + (bx1 - bx0) * pb], [yb + 20, yb, yb], color=GREEN, lw=2.5, alpha=a, zorder=4)
        if pb > 0.98:
            c.ax.plot([bx1, bx1], [yb, yb + 20], color=GREEN, lw=2.5, alpha=a, zorder=4)
        check(c, (bx0 + bx1) / 2 - 262, yb - 50, 20, a=a * pb)
        c.text((bx0 + bx1) / 2 + 20, yb - 60, "Inside the Pipeline  →  no data leakage", 30, GREEN, F_SEMI,
               alpha=a * pb, ha="center")
        c.text((bx0 + bx1) / 2, yb - 105, "Unit tests prove that changing the future never changes the features",
               21, MUTED, F_LIGHT, alpha=a * pb, ha="center")


def scene_split(c, t, d, a):
    headline(c, t, "Validation that respects time", "A shuffled split would let the model see the future", a)
    x0, x1 = 300, 1800
    t_start, t_split, t_end = 2006.98, 2010.0, 2010.9
    X = lambda yr: x0 + (yr - t_start) / (t_end - t_start) * (x1 - x0)  # noqa: E731
    # 5 TimeSeriesSplit folds
    for i in range(5):
        p = prog(t, 0.4 + i * 0.28, 0.5)
        y = 680 - i * 62
        c.text(270, y - 9, f"Fold {i + 1}", 22, MUTED, F_REG, alpha=a * p, ha="right")
        n_tr = (i + 1) / 6
        tr_end = t_start + n_tr * (t_split - t_start)
        va_end = t_start + (i + 2) / 6 * (t_split - t_start)
        xe = X(t_start) + (X(tr_end) - X(t_start)) * p
        c.card(X(t_start), y - 20, max(xe - X(t_start), 1), 36, alpha=a * p, face=CYAN, edge=CYAN, r=10, z=3)
        if p > 0.6:
            pv = clamp((p - 0.6) / 0.4)
            c.card(X(tr_end) + 6, y - 20, (X(va_end) - X(tr_end) - 6) * pv, 36, alpha=a, face=YELLOW, edge=YELLOW,
                   r=10, z=3)
    # main timeline
    pm = prog(t, 2.0, 0.6)
    y = 300
    c.card(X(t_start), y - 30, (X(t_split) - X(t_start) - 8) * pm, 60, alpha=a, face="#1F6F8B", edge=CYAN, r=14)
    c.text(X(t_start) + 30, y - 10, "TRAIN  2007 – 2009  ·  1,076 days", 26, TEXT, F_BOLD, alpha=a * pm)
    pt = prog(t, 2.7, 0.6)
    c.card(X(t_split), y - 30, (X(t_end) - X(t_split)), 60, alpha=a * pt, face="#5A1F3A", edge=PINK, r=14)
    c.text((X(t_split) + X(t_end)) / 2, y - 10, "TEST 2010", 26, TEXT, F_BOLD, alpha=a * pt, ha="center")
    # padlock
    if pt > 0:
        lx, ly = (X(t_split) + X(t_end)) / 2, y + 70
        c.ax.add_patch(FancyBboxPatch((lx - 22, ly - 18), 44, 34, boxstyle="round,pad=0,rounding_size=6",
                                      fc=PINK, ec=PINK, alpha=a * pt, zorder=5))
        th = np.linspace(0, np.pi, 30)
        c.ax.plot(lx + 14 * np.cos(th), ly + 16 + 16 * np.sin(th), color=PINK, lw=4, alpha=a * pt, zorder=5)
        c.text(lx, ly + 52, "locked until the end", 21, PINK, F_SEMI, alpha=a * pt, ha="center")
    for yr in [2007, 2008, 2009, 2010]:
        c.text(X(yr), y - 75, str(yr), 21, MUTED, F_REG, alpha=a * pm, ha="center")
    pl = prog(t, 1.6, 0.5)
    c.ax.add_patch(Rectangle((300, 820), 30, 18, color=CYAN, alpha=a * pl, zorder=4))
    c.text(342, 822, "train", 21, MUTED, F_REG, alpha=a * pl)
    c.ax.add_patch(Rectangle((440, 820), 30, 18, color=YELLOW, alpha=a * pl, zorder=4))
    c.text(482, 822, "validate  (TimeSeriesSplit, 5 folds)", 21, MUTED, F_REG, alpha=a * pl)


def scene_clusters(c, t, d, a):
    headline(c, t, "Four kinds of days", "K-means on 1,076 daily load curves  ·  confirmed by Ward hierarchical clustering", a)
    cols = [CYAN, GREEN, YELLOW, PURPLE]
    types = DATA["day_types"]
    vmax = max(tp["curve"].max() for tp in types)
    w, h = 400, 470
    for i, tp in enumerate(types):
        p = prog(t, 0.35 + i * 0.3, 0.55)
        x, y = 120 + i * (w + 26), 250 - 25 * (1 - p)
        c.card(x, y, w, h, alpha=a * p, edge=cols[i] if p > 0.9 else CARD_EDGE)
        c.text(x + 28, y + h - 60, tp["name"], 30, TEXT, F_BOLD, alpha=a * p)
        c.text(x + 28, y + h - 100, f"{tp['share']:.0%} of days  ·  {tp['kwh']:.0f} kWh/day", 22, MUTED, F_REG,
               alpha=a * p)
        xs = np.linspace(x + 30, x + w - 30, 24)
        ys = y + 70 + tp["curve"] / vmax * 240
        pc = ease_io((t - 0.6 - i * 0.3) / 1.2)
        px, py = partial(xs, ys, pc)
        c.ax.fill_between(px, y + 70, py, color=cols[i], alpha=(0.08 if cols[i] == YELLOW else 0.16) * a, lw=0,
                          zorder=3)
        c.line(px, py, cols[i], lw=3.5, alpha=a, glow=True)
        for hh, lab in [(0, "0h"), (12, "12h"), (23, "23h")]:
            c.text(xs[hh], y + 32, lab, 18, FAINT, F_REG, alpha=a * p, ha="center")
    pn = prog(t, 2.6, 0.6)
    c.text(120, 192, "Abnormal days (Isolation Forest + DBSCAN): very high winter days, holidays at home, unusual nights",
           22, MUTED, F_LIGHT, alpha=a * pn)


def scene_models(c, t, d, a):
    headline(c, t, "Nine models, one race", "Test error on 2010  ·  MAE in kWh per hour, lower is better", a)
    models = [("SVR", 0.420), ("XGBoost", 0.432), ("LightGBM", 0.433), ("KNN", 0.437), ("Ridge", 0.437),
              ("Random forest", 0.437), ("Decision tree", 0.458), ("Baseline: mean profile", 0.518),
              ("Baseline: same as yesterday", 0.557)]
    x0, xmax, y0, bh, gap = 520, 1260, 760, 46, 18
    for i, (name, v) in enumerate(models):
        p = prog(t, 0.4 + i * 0.12, 0.8)
        y = y0 - i * (bh + gap)
        col = YELLOW if i == 0 else (PINK if name.startswith("Baseline") else CYAN)
        alpha_bar = 1.0 if i == 0 or name.startswith("Baseline") else 0.55
        c.text(x0 - 22, y + bh / 2 - 9, name, 23, TEXT if i == 0 else MUTED, F_SEMI if i == 0 else F_REG,
               alpha=a * prog(t, 0.3 + i * 0.12, 0.4), ha="right")
        wbar = (xmax - x0) * v / 0.6 * p
        if wbar > 2:
            c.card(x0, y, wbar, bh, alpha=a * alpha_bar, face=col, edge=col, r=10, z=3)
            c.text(x0 + wbar + 14, y + bh / 2 - 9, f"{v * p:.3f}", 23, TEXT if i == 0 else MUTED,
                   F_BOLD if i == 0 else F_REG, alpha=a * p)
    pc = prog(t, 2.2, 0.7)
    c.card(1420, 330, 380, 430, alpha=a * pc, edge=YELLOW)
    c.text(1610, 610, "−25%", 120, YELLOW, F_BOLD, alpha=a * pc, ha="center")
    c.text(1610, 540, "error vs. “same as yesterday”", 23, TEXT, F_SEMI, alpha=a * pc, ha="center")
    c.text(1610, 470, "Winner: SVR (RBF kernel)", 23, MUTED, F_REG, alpha=a * pc, ha="center")
    c.text(1610, 430, "tuned with RandomizedSearchCV", 21, MUTED, F_LIGHT, alpha=a * pc, ha="center")
    c.text(1610, 390, "+ TimeSeriesSplit", 21, MUTED, F_LIGHT, alpha=a * pc, ha="center")


def scene_forecast(c, t, d, a):
    f = DATA["forecast"]
    headline(c, t, "Forecast + 90% uncertainty band",
             "Wednesday 10 February 2010  ·  a day the model never saw", a)
    x0, x1, y0, y1 = 200, 1340, 300, 730
    pc = prog(t, 0.2, 0.5)
    c.card(140, 170, 1260, 640, alpha=a * pc)
    ymax = 5.0
    X = np.linspace(x0, x1, 24)
    Y = lambda v: y0 + np.asarray(v) / ymax * (y1 - y0)  # noqa: E731
    for v in [0, 1, 2, 3, 4, 5]:
        c.ax.plot([x0, x1], [Y(v), Y(v)], color=FAINT, lw=1, alpha=0.5 * a * pc, zorder=2)
        c.text(x0 - 20, Y(v) - 8, f"{v}", 19, MUTED, F_REG, alpha=a * pc, ha="right")
    c.text(x0 - 20, y1 + 30, "kWh", 19, MUTED, F_REG, alpha=a * pc, ha="right")
    for h in range(0, 24, 3):
        c.text(X[h], y0 - 36, f"{h:02d}h", 19, MUTED, F_REG, alpha=a * pc, ha="center")
    pb = ease_io((t - 0.6) / 1.6)
    n = max(2, int(pb * 24) + 1) if pb > 0 else 0
    if n:
        c.ax.fill_between(X[:n], Y(f["low"][:n]), Y(f["high"][:n]), color=CYAN, alpha=0.22 * a, lw=0, zorder=3)
    pf = ease_io((t - 0.9) / 1.8)
    px, py = partial(X, Y(f["point"]), pf)
    c.line(px, py, YELLOW, lw=4, alpha=a, glow=True)
    for h in range(24):
        pa = prog(t, 1.5 + h * 0.05, 0.3)
        if pa > 0:
            c.ax.add_patch(Circle((X[h], Y(f["actual"][h])), 8 * pa, color=PINK, alpha=a, zorder=6))
    # level strip
    for h in range(24):
        pl = prog(t, 2.6 + h * 0.03, 0.3)
        c.card(X[h] - 20, 228, 40, 14, alpha=a * pl, face=LEVEL_COLORS[f["levels"][h]],
               edge=LEVEL_COLORS[f["levels"][h]], r=5, z=4)
    pleg = prog(t, 1.2, 0.5)
    for k, (lab, col) in enumerate([("forecast (SVR)", YELLOW), ("90% band", CYAN), ("actual", PINK)]):
        c.ax.add_patch(Circle((700 + k * 230, 775), 9, color=col, alpha=a * pleg, zorder=5))
        c.text(720 + k * 230, 767, lab, 21, MUTED, F_REG, alpha=a * pleg)
    # stats panel
    inside = int(((f["actual"] >= f["low"]) & (f["actual"] <= f["high"])).sum())
    mae_day = float(np.abs(f["actual"] - f["point"]).mean())
    stats = [(f"{inside}/24", "hours inside the band", GREEN), ("86.7%", "band coverage on all of 2010", CYAN),
             (f"{mae_day:.2f}", "kWh/h mean error this day", YELLOW)]
    for i, (big, small, col) in enumerate(stats):
        ps = prog(t, 2.2 + i * 0.35, 0.5)
        y = 640 - i * 190
        c.card(1440, y - 30, 360, 160, alpha=a * ps, edge=col)
        c.text(1475, y + 50, big, 58, col, F_BOLD, alpha=a * ps)
        c.text(1477, y + 5, small, 21, MUTED, F_REG, alpha=a * ps)
    pl2 = prog(t, 3.0, 0.5)
    c.text(x0 - 20, 195, "predicted level per hour:", 18, MUTED, F_REG, alpha=a * pl2)
    for k, (lab, col) in enumerate(LEVEL_COLORS.items()):
        c.ax.add_patch(Rectangle((x0 + 230 + k * 140, 197), 22, 12, color=col, alpha=a * pl2, zorder=5))
        c.text(x0 + 260 + k * 140, 195, lab, 18, MUTED, F_REG, alpha=a * pl2)


def scene_extras(c, t, d, a):
    headline(c, t, "Two more tasks, and why it works", None, a)
    w, h, y = 520, 560, 220
    # 1) level classifier
    p1 = prog(t, 0.3, 0.6)
    x = 120
    c.card(x, y, w, h, alpha=a * p1)
    c.text(x + 34, y + h - 70, "Hourly level", 34, TEXT, F_BOLD, alpha=a * p1)
    c.text(x + 34, y + h - 112, "4 classes  ·  XGBoost classifier", 22, MUTED, F_REG, alpha=a * p1)
    for k, (lab, col) in enumerate(LEVEL_COLORS.items()):
        pk = prog(t, 0.6 + k * 0.12, 0.4)
        c.card(x + 34 + k * 115, y + h - 200, 100, 46, alpha=a * pk, face=col, edge=col, r=23, z=3)
        c.text(x + 84 + k * 115, y + h - 186, lab, 20, "#0B1020", F_BOLD, alpha=a * pk, ha="center")
    c.text(x + 34, y + 170, "0.52", 96, GREEN, F_BOLD, alpha=a * p1)
    c.text(x + 34, y + 120, "macro F1  (random guess: 0.24)", 23, MUTED, F_REG, alpha=a * p1)
    c.text(x + 34, y + 60, "Better than thresholding the forecast (0.47)", 20, MUTED, F_LIGHT, alpha=a * p1)
    # 2) sub-meter donut
    p2 = prog(t, 0.6, 0.6)
    x = 120 + w + 40
    c.card(x, y, w, h, alpha=a * p2)
    c.text(x + 34, y + h - 70, "Energy by appliance", 34, TEXT, F_BOLD, alpha=a * p2)
    c.text(x + 34, y + h - 112, "3 sub-meters at once  ·  KNN", 22, MUTED, F_REG, alpha=a * p2)
    shares = DATA["forecast"]["shares"]
    labels = ["Kitchen", "Laundry", "Heater + AC", "Other"]
    cols = [PINK, PURPLE, CYAN, FAINT]
    cx, cy, R = x + 150, y + 205, 115
    start = 90.0
    sweep = ease_io((t - 0.8) / 1.2) * 360
    acc = 0
    for s, col, lab in zip(shares, cols, labels):
        ang = s * 360
        vis = clamp((sweep - acc) / ang) * ang if ang > 0 else 0
        if vis > 0 and a * p2 > 0.01:
            c.ax.add_patch(Wedge((cx, cy), R, start - acc - vis, start - acc, width=42, fc=col, ec=CARD, lw=3,
                                 alpha=a * p2, zorder=4))
        acc += ang
    c.text(cx, cy - 10, "10 Feb", 22, MUTED, F_REG, alpha=a * p2, ha="center")
    for k, (s, col, lab) in enumerate(zip(shares, cols, labels)):
        pk = prog(t, 1.4 + k * 0.12, 0.4)
        yy = y + 300 - k * 58
        c.ax.add_patch(Circle((x + 305, yy + 8), 9, color=col, alpha=a * pk, zorder=5))
        c.text(x + 325, yy, f"{lab}  {s:.0%}", 22, TEXT, F_REG, alpha=a * pk)
    c.text(x + 34, y + 40, "MAE 0.158 kWh/h  (mean baseline 0.199)", 21, MUTED, F_LIGHT, alpha=a * p2)
    # 3) SHAP drivers
    p3 = prog(t, 0.9, 0.6)
    x = 120 + 2 * (w + 40)
    c.card(x, y, w, h, alpha=a * p3)
    c.text(x + 34, y + h - 70, "What drives it (SHAP)", 34, TEXT, F_BOLD, alpha=a * p3)
    c.text(x + 34, y + h - 112, "ranked from the SHAP beeswarm (19h model)", 22, MUTED, F_REG, alpha=a * p3)
    drivers = [("Season", 1.0), ("Last 7 days", 0.72), ("Weekend", 0.55), ("Yesterday evening", 0.38),
               ("Same day last week", 0.25)]
    for k, (lab, v) in enumerate(drivers):
        pk = prog(t, 1.2 + k * 0.15, 0.6)
        yy = y + h - 190 - k * 66
        c.text(x + 34, yy + 8, lab, 22, TEXT, F_REG, alpha=a * p3)
        c.card(x + 34, yy - 22, (w - 80) * v * pk, 14, alpha=a * p3, face=YELLOW, edge=YELLOW, r=7, z=3)


def scene_conclusion(c, t, d, a):
    headline(c, t, "Takeaways", None, a)
    items = [("Smooth model wins", "SVR beats boosting on noisy, small household data"),
             ("−25% error", "vs. “same as yesterday”, on a year never seen in training"),
             ("Honest uncertainty", "a 90% band (86.7% coverage): one hour can be 3× the forecast"),
             ("No leakage", "one Pipeline, time-based validation, unit-tested features")]
    for i, (big, small) in enumerate(items):
        p = prog(t, 0.35 + i * 0.35, 0.5)
        y = 760 - i * 118
        check(c, 150, y + 18, 22, a=a * p)
        c.text(195 + 20 * (1 - p), y + 6, big, 34, TEXT, F_BOLD, alpha=a * p)
        c.text(195 + 20 * (1 - p), y - 32, small, 23, MUTED, F_REG, alpha=a * p)
    pc = prog(t, 2.0, 0.7)
    c.card(1110, 300, 690, 470, alpha=a * pc, edge=YELLOW, lw=2.5)
    c.text(1455, 680, "Try it live", 46, YELLOW, F_BOLD, alpha=a * pc, ha="center")
    c.text(1455, 615, "huggingface.co/spaces/", 27, TEXT, F_SEMI, alpha=a * pc, ha="center")
    c.text(1455, 575, "AdamNgazzou/energy_forecasting", 27, TEXT, F_SEMI, alpha=a * pc, ha="center")
    c.ax.plot([1180, 1730], [530, 530], color=CARD_EDGE, lw=1.5, alpha=a * pc, zorder=3)
    c.text(1455, 475, "Code & notebook", 24, MUTED, F_REG, alpha=a * pc, ha="center")
    c.text(1455, 435, "github.com/AdamNgazzou/projet-ai", 24, TEXT, F_REG, alpha=a * pc, ha="center")
    c.text(1455, 360, "Adam Ngazzou  ·  Yassine Layouni", 24, MUTED, F_SEMI, alpha=a * pc, ha="center")


SCENE_FUNCS = {"title": scene_title, "data": scene_data, "pipeline": scene_pipeline, "split": scene_split,
               "clusters": scene_clusters, "models": scene_models, "forecast": scene_forecast,
               "extras": scene_extras, "conclusion": scene_conclusion}


def wrap(text, width=78):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 > width:
            lines.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    return lines + [cur]


def chrome(c, T, key, text, t, d, a):
    """Persistent elements: brand, names, chapter progress bar and captions."""
    if key != "title":
        bolt(c, 118, 1022, 22)
        c.text(150, 1025, "ENERGY DEMAND FORECASTING", 19, MUTED, F_SEMI)
        c.text(1800, 1025, "ADAM NGAZZOU  ·  YASSINE LAYOUNI", 19, MUTED, F_SEMI, ha="right")
    # progress bar with chapters
    y, x0, x1 = 38, 120, 1800
    for k2, _, s0, d0 in TIMELINE:
        xa = x0 + s0 / TOTAL * (x1 - x0) + 3
        xb = x0 + (s0 + d0) / TOTAL * (x1 - x0) - 3
        active = k2 == key
        c.ax.plot([xa, xb], [y, y], color=FAINT, lw=4, solid_capstyle="round", zorder=7)
        fill = clamp((T - s0) / d0)
        if fill > 0:
            c.ax.plot([xa, xa + (xb - xa) * fill], [y, y], color=YELLOW if active else MUTED, lw=4,
                      solid_capstyle="round", zorder=8)
        c.text((xa + xb) / 2, y + 16, CHAPTERS[k2], 15, TEXT if active else FAINT, F_SEMI if active else F_REG,
               ha="center")
    # captions (follow the voice)
    lines = wrap(text, 84)
    pa = clamp((t - LEAD + 0.15) / 0.25) * clamp((d - t) / 0.3)
    for i, ln in enumerate(lines):
        yy = 92 + (len(lines) - 1 - i) * 36
        c.text(W / 2, yy, ln, 24, TEXT, F_REG, alpha=0.85 * pa, ha="center", z=9)


def frame_at(c, T):
    c.start()
    for key, text, s0, d in TIMELINE:
        if s0 <= T < s0 + d or (key == "conclusion" and T >= s0):
            t = T - s0
            fade_in = ease(t / 0.35)
            fade_out = 1.0 if key == "conclusion" else ease((d - t) / 0.35)
            SCENE_FUNCS[key](c, t, d, fade_in * fade_out)
            chrome(c, T, key, text, t, d, 1.0)
            break
    img = c.render()
    if T > TOTAL - 0.8:  # final fade to black
        img = (img * clamp((TOTAL - T) / 0.8)).astype(np.uint8)
    if T < 0.4:  # fade in from black
        img = (img * clamp(T / 0.4)).astype(np.uint8)
    return img


def render_chunk(args):
    idx, f0, f1 = args
    c = Canvas()
    path = OUT / f"part_{idx:02d}.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), (W, H), fps=FPS, codec="libx264", quality=None,
                                         output_params=["-crf", "16", "-preset", "medium", "-tune", "animation"],
                                         macro_block_size=8)
    writer.send(None)
    for f in range(f0, f1):
        writer.send(np.ascontiguousarray(frame_at(c, f / FPS)))
    writer.close()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="comma-separated times in seconds")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    print(f"Total duration {TOTAL:.1f}s")
    if args.preview:
        c = Canvas()
        for s in args.preview.split(","):
            plt.imsave(OUT / f"preview_{float(s):05.1f}.png", frame_at(c, float(s)))
        print("previews saved")
        return
    n = int(round(TOTAL * FPS))
    bounds = np.linspace(0, n, args.workers + 1).astype(int)
    with Pool(args.workers) as pool:
        parts = pool.map(render_chunk, [(i, bounds[i], bounds[i + 1]) for i in range(args.workers)])
    listfile = OUT / "parts.txt"
    listfile.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(listfile), "-c", "copy", str(OUT / "video.mp4")], check=True)
    print("video ->", OUT / "video.mp4")


if __name__ == "__main__":
    main()
