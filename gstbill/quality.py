"""Cheap signs that a scan is too poor to trust values nothing else can confirm."""
import numpy as np

MIN_SIDE, MIN_SHARPNESS, MAX_SPECKLE = 560, 0.35, 0.0006


def measure(image):
    g = np.asarray(image.convert("L"), dtype=np.float32)
    dy, dx = np.gradient(g)
    span = np.percentile(g, 99) - np.percentile(g, 0.5) + 1
    dark = (g < 128).astype(np.int32)
    s = np.pad(dark, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    n = 5
    around = s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]
    lone = (dark[2:-2, 2:-2] == 1) & (around <= 2)
    return dict(min_side=min(image.size), sharpness=float(np.percentile(np.hypot(dx, dy), 99.5) / span), speckle=float(lone.mean()))


def scan_problems(image):
    m = measure(image)
    return ([f"low resolution ({m['min_side']} px)"] if m["min_side"] < MIN_SIDE else []) \
        + (["blurred"] if m["sharpness"] < MIN_SHARPNESS else []) \
        + (["speckled or photocopied"] if m["speckle"] > MAX_SPECKLE else [])
