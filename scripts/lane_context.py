import cv2
import numpy as np


unit = 192
inner = np.arange(-34, 35)
outer = np.arange(-58, 59) + unit
offsets = np.r_[inner, outer].astype(np.float32) / unit


def stripe_runs(mask):
    rows, edges = np.where(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    return rows[::2], edges[::2], edges[1::2]


def stripes(frame, mapping, x, y, span):
    u = x[:, None] + span[:, None] * offsets
    v = np.broadcast_to(y[:, None], u.shape)
    strip = cv2.remap(frame, (u * mapping[0, 0] + mapping[0, 2]).astype(np.float32),
                      (v * mapping[1, 1] + mapping[1, 2]).astype(np.float32), cv2.INTER_LINEAR)
    b, g, r = cv2.split(strip.astype(np.int16))
    yellow = (r > 145) & (g > 95) & (r - b > 55) & (g - b > 22)
    white = (np.minimum(r, g) > 150) & (b > 135) & (abs(r - b) < 60)
    light = (r + g) // 2
    contrast = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((1, 19), np.uint8))
    bright = (white | yellow) & (contrast > 18)
    bright[:, len(inner) - 1:len(inner) + 1] = False
    i, a, z = stripe_runs(bright)
    middle = (a + z - 1) // 2
    left = light[i, np.maximum(0, a - 4)]
    right = light[i, np.minimum(z + 3, light.shape[1] - 1)]
    good = ((z - a >= 2) & (z - a <= 16) & (np.minimum(left, right) > 35)
            & (light[i, middle] - np.maximum(left, right) > 20))
    return i[good], offsets[middle[good]], yellow[i[good], middle[good]]


def pattern(hits):
    rows = np.flatnonzero(hits)
    if len(rows) < 10:
        return None
    if hits.mean() >= 0.76 and np.diff(rows).max() < 10:
        return "solid"
    groups = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
    marks = [g for g in groups if len(g) >= 3]
    if len(marks) < 3 or hits.mean() >= 0.65:
        return None
    if any(b[0] - a[-1] >= 10 for a, b in zip(marks, marks[1:])):
        return "dashed"
    return None


def marking(rows, delta, yellow, size):
    near = abs(delta) <= 0.115
    count = np.bincount(rows[near], minlength=size)
    kind = pattern(count > 0)
    if not kind or np.median(abs(delta[near])) > 0.065:
        return None
    fraction = yellow[near].mean()
    if 0.2 < fraction < 0.8:
        return None
    color = "yellow" if fraction >= 0.8 else "white"
    if (count >= 2).mean() >= 0.65 and kind == "solid":
        return "double solid " + color
    if (count >= 2).sum() >= 4:
        return None
    return kind + " " + color


def outer_edge(rows, delta, y):
    valid = abs(delta - 1) <= 0.20
    if valid.sum() < 12:
        return None
    center = np.median(delta[valid])
    valid &= abs(delta - center) < 0.052
    idx, first = np.unique(rows[valid], return_index=True)
    if len(idx) < 12 or np.ptp(y[idx]) < 32:
        return None
    ratios = delta[valid][first]
    if abs(np.median(ratios[:5]) - np.median(ratios[-5:])) > 0.055:
        return None
    return np.median(ratios), idx[0], idx[-1]


class LaneSide:
    def __init__(self):
        self.reset()

    def reset(self):
        self.kind = "unknown"
        self.pending = None
        self.age = self.missing = 0.0
        self.clear_neighbor()

    def clear_neighbor(self):
        self.ratio = self.neighbor = None
        self.duration = 0.0

    @property
    def rule(self):
        if self.kind == "double solid white":
            return "prohibited"
        if self.neighbor is None:
            return "unknown"
        return {"dashed white": "conditional", "solid white": "discouraged"}.get(self.kind, "unknown")

    def update(self, frame, mapping, tracker, side):
        name = ("left", "right")[side]
        if (tracker.cross_age or tracker.bridge.active or tracker.is_prediction(side)
                or tracker.event.endswith(name) or tracker.tracks[side].divider_age):
            self.reset()
            return
        left, right = tracker.display
        width = right - left
        y = np.flatnonzero((width > 80) & (width < 520))
        if len(y) < 36 or np.diff(y).max() > 1:
            self.reset()
            return

        x = tracker.display[side, y]
        span = (2 * side - 1) * width[y]
        rows, delta, yellow = stripes(frame, mapping, x, y, span)
        kind = marking(rows, delta, yellow, len(y))
        dt = tracker.history.dt
        if kind != self.pending:
            self.pending, self.age = kind, 0.0
        else:
            self.age += dt
        self.missing = self.missing + dt if not kind else 0.0
        if self.missing > 0.15 or (kind and kind != self.kind):
            self.kind = "unknown"
        if kind and self.age >= 0.12:
            self.kind = kind

        self.neighbor = None
        edge = None
        if (kind == self.kind and self.kind.endswith("white") and not tracker.is_prediction(1 - side)
                and not tracker.event and not tracker.candidate):
            edge = outer_edge(rows, delta, y)
        if edge is None:
            self.clear_neighbor()
            return
        ratio, start, end = edge
        if self.ratio is None or abs(ratio - self.ratio) > 0.065:
            self.ratio, self.duration = ratio, 0.0
        else:
            self.ratio += min(1, dt * 8) * (ratio - self.ratio)
            self.duration += dt
        if self.duration >= 0.12:
            visible = slice(start, end + 1)
            self.neighbor = np.column_stack((x + span * self.ratio, y))[visible]
