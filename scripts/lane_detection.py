import cv2
import numpy as np

if __package__:
    from .lane_context import LaneSide, stripe_runs
    from .lane_history import LaneBridge, LaneHistory
else:
    from lane_context import LaneSide, stripe_runs
    from lane_history import LaneBridge, LaneHistory

ref_w, ref_h = 960, 544
roi_top = 0.68


def crossing_end(signal, white):
    row, start, end = stripe_runs((white & (signal >= 191))[::3])
    widths = end - start
    centers = (start + end) / 2
    keep = (widths >= 10) & (widths <= 98) & (row * 3 >= 30)
    row, centers, widths = row[keep], centers[keep], widths[keep]
    hits = []
    for k in np.flatnonzero(np.bincount(row) >= 4):
        cols = centers[row == k]
        sizes = widths[row == k]
        for j in range(len(cols) - 3):
            group = cols[j:j+4]
            if group[0] > ref_w / 2 or group[-1] < ref_w / 2:
                continue
            steps = np.diff(group)
            bars = sizes[j:j+4]
            if (steps.min() >= 22 and steps.max() < steps.min() * 1.6
                    and bars.max() < bars.min() * 2.1
                    and 0.26 < bars.mean() / steps.mean() < 0.76):
                hits.append(int(k))
                break
    nearby = np.flatnonzero(np.diff(hits) <= 2)
    if not len(nearby):
        return None
    return min(len(signal), 3 * hits[nearby[-1] + 1] + 10)


def paint_centers(gray, *, fine=False):
    top = int(roi_top * ref_h)
    mask = gray >= (183 if fine else 192)
    r, a, b = stripe_runs(mask)
    x = (a + b - 1) * 0.5
    y = r + top
    luma = gray[r, x.astype(int)].astype(np.int16)
    left = gray[r, np.maximum(0, a - 4)]
    right = gray[r, np.minimum(ref_w - 1, b + 3)]
    width = b - a
    limit = np.clip((y - 400) * 0.17, 7, 26)
    contrast = luma - np.maximum(left, right)
    keep = (
        ((width >= 2) | (fine & (y < 445))) & (width <= limit)
        & (contrast > (19 if fine else 28))
        & (np.minimum(left, right) > 48)
    )
    if fine:
        wide = np.flatnonzero(
            (width > limit) & (width <= np.clip((y - 385) * 0.37, 7, 50))
            & (contrast > 32) & (np.minimum(left, right) > 48)
        )
        if len(wide) >= 6:
            dy = np.diff(y[wide])
            dx = np.diff(x[wide])
            dw = np.diff(width[wide])
            split = ((dy < 1) | (dy > 4) | (abs(dx) > 3.5 * dy + 2)
                     | (abs(dw) > 5 + dy))
            for group in np.split(wide, np.flatnonzero(split) + 1):
                if len(group) >= 6:
                    slope = (x[group[-1]] - x[group[0]]) / (y[group[-1]] - y[group[0]])
                    if 0.45 < abs(slope) < 3.1:
                        keep[group] = True
    return x[keep], y[keep]


def align_paint(curve, paint, side):
    x, y = paint
    distance = abs(x - x_at(curve, y))
    near = (y >= curve[0, 1]) & (y <= curve[-1, 1]) & (distance <= 26)
    if near.sum() < 10:
        return curve
    order = np.lexsort((distance[near], y[near]))
    rows, first = np.unique(y[near][order], return_index=True)
    cols = x[near][order[first]]
    dy = np.diff(rows)
    breaks = (dy > 3) | (abs(np.diff(cols)) > 3 * dy + 1)
    runs = np.split(np.arange(len(rows)), np.flatnonzero(breaks) + 1)
    anchors = []
    sign = -1 if side == "left" else 1
    for run in runs:
        if len(run) < 4:
            continue
        a, b = run[0], run[-1]
        slope = (cols[b] - cols[a]) / (rows[b] - rows[a])
        if not 0.24 < sign * slope < 2.9:
            continue
        anchors.append(run)
    if not anchors:
        return curve
    points = np.concatenate(anchors)
    xs, ys = cols[points], rows[points]
    if len(ys) < 10 or np.ptp(ys) < 18:
        return curve

    model = np.polynomial.Polynomial.fit(ys, xs, 1)
    if not 0.24 < sign * model.deriv()(ys[-1]) < 2.9:
        return curve
    if np.max(abs(xs - model(ys))) > 4:
        return curve
    residual = xs - x_at(curve, ys)
    if np.median(abs(residual)) > 12:
        return curve
    result = curve.copy()
    y = result[:, 1]
    delta = model(y) - result[:, 0]
    inside = (y >= ys[0]) & (y <= ys[-1])
    if np.max(abs(delta[inside])) > 24:
        return curve
    margin = np.maximum(0, np.maximum(ys[0] - y, y - ys[-1]))
    correction = np.interp(y, y[inside], delta[inside])
    result[:, 0] += correction
    if (len(anchors) >= 2 and np.ptp(ys) >= 30) or len(curve) <= 55:
        error = model(y) - result[:, 0]
        result[:, 0] += np.clip(error, -6, 6)
        bad = (margin > 12) & (abs(error) > 14)
        if bad.any():
            left = np.flatnonzero(bad & (y < ys[0]))
            right = np.flatnonzero(bad & (y > ys[-1]))
            result = result[left[-1] + 1 if len(left) else 0:right[0] if len(right) else None]
    return result


def marking_points(frame, *, top=roi_top, step=3):
    h, w = ref_h, ref_w
    y0 = int(top * h)
    road = cv2.GaussianBlur(frame[y0:], (3, 3), 0)
    b, g, r = cv2.split(road)
    signal = cv2.addWeighted(r, 0.65, g, 0.35, 0)

    kernel = np.ones((1, int(w * 0.065) | 1), np.uint8)
    contrast = cv2.morphologyEx(signal, cv2.MORPH_TOPHAT, kernel)
    white = (b > 145) & (g > 155) & (r > 155)

    warm = (r > 160) & (g > 100) & (r.astype(np.int16) - b > 32)
    mask = (white | warm) & (contrast >= 24)
    rows, start, end = stripe_runs(mask[::step])
    x = (start + end - 1) / 2
    y = y0 + step * rows
    width = end - start

    center = white[:, w // 3:2 * w // 3]
    stripe = signal[:, w // 3:2 * w // 3].astype(np.int16)
    radius = max(4, round(h * 0.025))
    middle = stripe[radius:-radius]
    background = np.maximum(stripe[:-2 * radius], stripe[2 * radius:])
    bright = center[radius:-radius] & (middle - background >= 25)
    bars = np.flatnonzero(bright.mean(axis=1) > 0.50)
    limit = crossing_end(signal, white)
    if len(bars) >= max(2, step):
        limit = max(limit or 0, int(bars[-1]) + radius + 8)

    row = y - y0
    pad = max(2, round(w / 320))
    left = signal[row, np.maximum(0, start - pad)]
    right = signal[row, np.minimum(w - 1, end + pad - 1)]
    center = signal[row, x.astype(int)].astype(np.int16)
    ridge = center - np.maximum(left, right)

    keep = (
        (width >= 2)
        & (width <= w * 0.055)
        & ((ridge >= 12) | ((y > 435) & (width > 6)))
        & (x > 0.10 * w)
        & (x < 0.99 * w)
    )

    stop = y0 + limit if limit is not None else 0
    return x[keep], y[keep].astype(float), stop


def seed_lines(x, y, side, prev):
    if side == "left":
        near = (y >= 411) & (x > 130) & (x < 530)
    else:
        near = (y >= 411) & (x > 490) & (x < 956)

    x, y = x[near], y[near]
    if len(x) < 7:
        return []

    pool = np.linspace(0, len(x) - 1, min(180, len(x)), dtype=int)
    i, j = np.where(y[pool, None] - y[pool] >= 35)
    i, j = pool[i], pool[j]

    slope = (x[i] - x[j]) / (y[i] - y[j])
    bottom = x[i] + (ref_h - 1 - y[i]) * slope

    if side == "left":
        keep = (slope < -0.35) & (slope > -2.2) & (bottom > 160) & (bottom < 450)
    else:
        keep = (slope > 0.55) & (slope < 2.9) & (bottom > 610) & (bottom < 990)
    slope, bottom = slope[keep], bottom[keep]
    if not len(slope):
        return []

    pick = np.linspace(0, len(slope) - 1, min(200, len(slope)), dtype=int)
    slope, bottom = slope[pick], bottom[pick]
    predicted = bottom[:, None] + slope[:, None] * (y - (ref_h - 1))
    votes = np.maximum(0, 1 - ((predicted - x) / 13) ** 2)
    first = np.unique(y, return_index=True)[1]
    score = np.maximum.reduceat(votes, first, axis=1).sum(axis=1)

    rank = score.copy()
    if prev is not None:
        rows = np.array([450, 470, 500, 520])
        rows = rows[(rows >= prev[0, 1]) & (rows <= prev[-1, 1])]
        if len(rows) >= 2:
            old_x = np.interp(rows, prev[:, 1], prev[:, 0])
            new_x = bottom[:, None] + slope[:, None] * (rows - (ref_h - 1))
            distance = np.median(np.abs(new_x - old_x), axis=1)
            matches = (score >= 0.85 * score.max()) & (distance <= 20)
            rank[matches] += 0.2 * score.max()

    seeds = []
    for k in np.argsort(-rank):
        if score[k] < max(5, 0.5 * score.max()):
            continue
        if any(abs(bottom[k] - b) < 35 and abs(slope[k] - m) < 0.55
               for m, b in seeds):
            continue
        seeds.append((slope[k], bottom[k]))
        if len(seeds) == 3:
            break

    return seeds


def follow_marking(x, y, side, seed):
    slope, bottom = seed
    pts = []

    for row in np.unique(y)[::-1]:
        far = row < 429
        if far and len(pts) < 5:
            break
        if pts and pts[-1][0] - row > 86:
            if len(pts) >= 7:
                break
            pts.clear()

        target = bottom + slope * (row - (ref_h - 1))
        if far and len(pts) >= 7:
            y1, x1 = pts[max(0, len(pts) - 10)]
            y2, x2 = pts[-1]
            if y2 - row > (12 if row < 400 else 21):
                break
            target = x2 + (row - y2) * (x2 - x1) / (y2 - y1)

        candidates = x[y == row]
        closest = candidates[np.argmin(np.abs(candidates - target))]
        tolerance = max(4, 6 + (row - 420) * 0.2) if far else 18
        if abs(closest - target) < tolerance:
            pts.append((row, closest))

    if len(pts) < 8 or pts[0][0] - pts[-1][0] < 35 or pts[0][0] < 450:
        return None
    at_450 = bottom + slope * (450 - (ref_h - 1))
    if (side == "right" and at_450 > 780) or (side == "left" and at_450 < 240):
        return None
    return np.array(pts).T


def fit_lane(samples):
    if samples is None:
        return None
    ys, xs = samples
    fit = np.polynomial.Polynomial.fit
    degree = 1

    if len(ys) >= 12 and np.ptp(ys) >= 65:
        test = np.arange(len(ys)) % 3 == 1

        def error(d):
            model = fit(ys[~test], xs[~test], d)
            return np.mean(np.abs(model(ys[test]) - xs[test]))

        best = error(1)
        second = error(2)
        if second + 0.6 < best:
            degree, best = 2, second
        if len(ys) >= 24 and np.ptp(ys) >= 90 and error(3) + 0.8 < best:
            degree = 3

    model = fit(ys, xs, degree)
    residual = np.abs(model(ys) - xs)
    keep = residual <= max(5.0, 2.5 * np.median(residual))
    ys, xs = ys[keep], xs[keep]
    if len(ys) < 8 or np.ptp(ys) < 35:
        return None
    if not keep.all():
        if len(ys) < 12 or np.ptp(ys) < 65:
            degree = 1
        elif degree == 3 and (len(ys) < 24 or np.ptp(ys) < 90):
            degree = 2
        model = fit(ys, xs, degree)
    rows = np.arange(np.ceil(ys.min()), np.floor(ys.max()) + 1)
    curve = np.column_stack((model(rows), rows))
    confidence = min(1.0, len(ys) / 18) * np.exp(-np.median(residual[keep]) / 10)
    return curve, confidence


def shared_rows(a, b):
    top = max(a[0, 1], b[0, 1])
    bottom = min(a[-1, 1], b[-1, 1])
    return np.arange(top, bottom + 1)


def x_at(curve, rows):
    return np.interp(rows, curve[:, 1], curve[:, 0])


def lane_candidates(x, y, side, prev):
    candidates = []
    for seed in seed_lines(x, y, side, prev):
        result = fit_lane(follow_marking(x, y, side, seed))
        if result is None:
            continue

        curve, confidence = result
        if confidence < 0.22:
            continue

        duplicate = False
        for other, _ in candidates:
            rows = shared_rows(curve, other)
            if len(rows) >= 12:
                gap = abs(x_at(curve, rows) - x_at(other, rows))
                if np.percentile(gap, 80) < 18:
                    duplicate = True
                    break
        if not duplicate:
            candidates.append(result)

    return candidates


def branch_type(main, other):
    rows = shared_rows(main, other)
    if len(rows) < 60:
        return None

    gap = x_at(main, rows) - x_at(other, rows)
    far = np.median(gap[:10])
    near = np.median(gap[-10:])
    if far * near < 0 and min(abs(far), abs(near)) > 8:
        return None
    if abs(near) < 18 and abs(far) > 56:
        return "split"
    if abs(far) < 12 and abs(near) > 85:
        ratio = (rows[4] - 380) / max(1, rows[-5] - 380)
        if ratio > 0.25 and abs(far) < abs(near) * ratio * 0.45:
            return "merge"
    return None


def check_width(left, right):
    if left is None or right is None:
        return left, right

    rows = shared_rows(left, right)
    if not len(rows):
        return left, right

    gap = x_at(right, rows) - x_at(left, rows)
    slope = (gap[-1] - gap[0]) / max(1, len(rows) - 1)
    horizon = 385
    if slope > 0.5:
        horizon = np.clip(rows[-1] - gap[-1] / slope, 360, 430)

    if len(rows) >= 30 and slope > 0.5:
        top = min(rows[0], horizon + 4)
        left = left[left[:, 1] >= top]
        right = right[right[:, 1] >= top]

    minimum = np.clip(0.75 * (rows - horizon), 12, 100)
    invalid = rows[gap < minimum]
    if len(invalid):
        left = left[left[:, 1] > invalid[-1]]
        right = right[right[:, 1] > invalid[-1]]

    return tuple(c if len(c) >= 12 else None for c in (left, right))


def road_limit(gray):
    sample = gray[-102::2, 325:635:2]
    dark, bright = np.percentile(sample, [20, 80])
    low = max(25, dark - 45)
    high = min(223, bright + 38)
    texture = cv2.absdiff(gray, cv2.blur(gray, (7, 7)))
    asphalt = (gray >= low) & (gray <= high) & (texture < 10)
    return cv2.blur(asphalt.astype(np.float32), (11, 5))


def road_clip(curve, surface, side):
    if curve is None or len(curve) < 12:
        return None

    x, y = curve.T
    direction = 1 if side == "left" else -1
    offset = np.clip((y - 365) * 0.25, 10, 39)
    cols = x[:, None] + direction * offset[:, None] * [0.75, 1.3, 2.0]
    rows = y.astype(int) - int(ref_h * roi_top)
    score = surface[rows[:, None], np.clip(cols.astype(int), 0, ref_w - 1)]
    valid = (score >= 0.60).sum(axis=1) >= 2

    if np.mean(valid) < 0.38:
        return None
    near = y >= 450
    if near.sum() >= 12 and np.mean(valid[near]) < 0.38:
        return None
    far = (y < 450) & ~valid
    runs = np.flatnonzero(np.convolve(far.astype(int), np.ones(8), "valid") == 8)
    if runs.size:
        curve = curve[runs[-1] + 8:]
    return curve if len(curve) >= 12 else None


def distant_lines(x, y, side):
    direction = 1 if side == "right" else -1
    mask = (y < 482) & (direction * (x - ref_w / 2) > 6)
    mask &= abs(x - ref_w / 2) < 230
    xs, ys = x[mask], y[mask]
    chains = []
    for px, py in zip(xs, ys):
        best = None
        error = 6
        for chain in reversed(chains):
            last_y, last_x = chain[-1]
            dy = py - last_y
            if dy <= 0 or dy > 6:
                continue
            if len(chain) == 1:
                slope = direction * 0.75
            else:
                y0, x0 = chain[-4] if len(chain) >= 4 else chain[0]
                slope = (last_x - x0) / (last_y - y0)
            delta = abs(px - last_x - dy * slope)
            if delta < error:
                best, error = chain, delta
        if best is None:
            chains.append([(py, px)])
        else:
            best.append((py, px))

    results = []
    for chain in chains:
        if len(chain) < 8:
            continue
        rows, cols = np.array(chain).T
        span = rows[-1] - rows[0]
        slope = direction * (cols[-1] - cols[0]) / span
        if span < 21 or not 0.32 < slope < 2.45:
            continue
        if np.max(abs(np.diff(cols, 2))) > 8:
            continue
        model = np.polynomial.Polynomial.fit(rows, cols, 2)
        if np.mean(abs(model(rows) - cols)) > 1.6:
            continue
        grid = np.arange(rows[0], rows[-1] + 1)
        results.append((np.column_stack((model(grid), grid)), 0.55))
    return results


def overlap_error(a, b):
    if a is None or b is None:
        return None
    rows = shared_rows(a, b)
    if len(rows) < 10:
        return None
    diff = abs(x_at(a, rows) - x_at(b, rows))
    return float(np.percentile(diff, 75))


def choose_pair(groups, tracks, width):
    scores = []
    for group, track in zip(groups, tracks):
        costs = []
        for c, quality in group:
            delta = overlap_error(c, track.curve)
            history = (0.5 if track.curve is None else 1.5) if delta is None else min(delta / 12, 3.0)
            costs.append(history - quality - min(len(c), 125) / 180)
        scores.append(costs)

    left, right = groups
    if not left or not right:
        return [[g[k] for k in np.argsort(cost)] for g, cost in zip(groups, scores)]

    best = np.inf
    choice = None
    for i, (a, _) in enumerate(left):
        for j, (b, _) in enumerate(right):
            rows = shared_rows(a, b)[::4]
            if len(rows) < 4:
                continue
            ax, bx = x_at(a, rows), x_at(b, rows)
            gap = bx - ax
            if gap[-1] < 12:
                continue
            expected = np.maximum(32, width + 3.0 * (rows - 500))
            cost = scores[0][i] + scores[1][j]
            cost += np.median(abs(gap - expected)) / 44
            cost += max(0, gap[-1] - expected[-1] - 45) / 20
            if rows[-1] > 480:
                cost += max(0, gap[-1] - 335 - 3 * (rows[-1] - 500)) / 65
            cost += abs((ax[-1] + bx[-1]) / 2 - ref_w / 2) / 95

            if rows[-1] >= 475 and not ax[-1] < ref_w / 2 < bx[-1]:
                continue
            if cost < best:
                best, choice = cost, (i, j)

    if choice is None:
        weaker = int(min(scores[1]) > min(scores[0]))
        groups[weaker] = []
        scores[weaker] = []
        return [[g[k] for k in np.argsort(cost)] for g, cost in zip(groups, scores)]

    for g, k in zip(groups, choice):
        g.insert(0, g.pop(k))
    return groups


def inner_divider(group, opposite, short, side, width):
    if not group or not opposite:
        return None
    outer = group[0][0]
    other = opposite[0][0]
    direction = 1 if side == "right" else -1
    for c, quality in short:
        rows = shared_rows(c, other)
        if len(rows) < 6 or c[-1, 1] >= 480:
            continue
        gap = direction * (x_at(c, rows) - x_at(other, rows))
        expected = np.maximum(40, width + 3 * (rows - 500))
        low = np.maximum(36, 0.70 * width - 3.1 * (500 - rows))
        if np.min(gap) < 35 or np.median(gap - low) < 0:
            continue
        row = c[-1, 1]
        if outer[0, 1] > row + 30 or outer[-1, 1] < row:
            continue
        separation = direction * (x_at(outer, row) - c[-1, 0])
        if separation > 52 and np.median(gap - expected) < 30:
            return c, quality
    return None


class LaneTrack:
    def __init__(self):
        self.curve = None
        self.confidence = 0
        self.speed = 0
        self.pending = None
        self.pending_count = 0
        self.divider = None
        self.divider_count = 0
        self.divider_age = 0
        self.missed = 0
        self.branch = None
        self.count = 0
        self.alternate = None

    def set_fps(self, fps):
        self.fps = fps
        self.limit = max(1, round(fps * 0.10))
        self.confirm = max(3, round(fps * 0.20))

    def filter_curve(self, current):
        old = self.curve
        if old is None:
            self.speed = 0
            return current
        rows = shared_rows(current, old)
        if len(rows) < 10:
            self.speed = 0
            return current
        offset = x_at(current, rows) - x_at(old, rows)
        if np.median(abs(offset)) > 26:
            self.speed = 0
            return current
        velocity = np.median(offset) * self.fps
        self.speed += self.alpha(1.0) * (velocity - self.speed)
        weight = self.alpha(1.15 + 0.026 * abs(self.speed))
        shift = np.interp(current[:, 1], rows, offset)
        current = current.copy()
        beyond = np.maximum(0, np.maximum(rows[0] - current[:, 1], current[:, 1] - rows[-1]))
        current[:, 0] -= (1 - weight) * np.clip(shift, -12, 12) * np.exp(-beyond / 8)

        start = max(0, int(old[0, 1] - current[0, 1]))
        if start:
            current = current[min(int(start * 0.66), max(0, len(current) - 18)):]
        return current

    def alpha(self, cutoff):
        return 1 / (1 + self.fps / (2 * np.pi * cutoff))

    def select_divider(self, group, divider, short, side, surface):
        locked = self.divider_age > 0
        if locked:
            matches = []
            for c, quality in group + short:
                delta = overlap_error(self.divider, c)
                if delta is not None and delta < 20:
                    matches.append((delta - min(len(c), 80) * 0.12, c, quality))
            if matches:
                _, candidate, quality = min(matches, key=lambda x: x[0])
                divider = candidate, quality
            else:
                self.divider_age -= 1
                return []

        if divider is None:
            self.divider_count = 0
            self.divider = None
            return group

        c, quality = divider
        c = road_clip(c, surface, side)
        if c is None:
            self.divider_age = max(0, self.divider_age - 1)
            return [] if locked else group

        delta = overlap_error(self.divider, c)
        if locked or (delta is not None and delta < 16):
            self.divider_count += 1
        else:
            self.divider_count = 1
        self.divider = c
        if not locked and self.divider_count < max(2, round(0.08 * self.fps)):
            return group

        if len(c) > 62:
            self.divider_age = 0
            self.divider_count = 0
            self.divider = None
        else:
            self.divider_age = max(2, round(0.16 * self.fps))
        return [(c, quality)]

    def confirm_change(self, candidate):
        delta = overlap_error(self.curve, candidate)
        if delta is None and self.curve is not None:
            old = self.curve
            if candidate[0, 1] > old[-1, 1]:
                a, b = old[-1], candidate[0]
            else:
                a, b = candidate[-1], old[0]
            delta = abs(a[0] - b[0]) - 2.5 * abs(a[1] - b[1])
        if delta is None or delta <= 26:
            self.pending = None
            self.pending_count = 0
            return True
        change = overlap_error(self.pending, candidate)
        self.pending_count = self.pending_count + 1 if change is not None and change < 14 else 1
        self.pending = candidate
        if self.pending_count >= max(2, round(self.fps * 0.09)):
            self.pending = None
            self.pending_count = 0
            return True
        return False

    def update(self, candidates):
        self.alternate = None
        branch = None
        current = None
        if not candidates or self.divider_age:
            self.pending = None
            self.pending_count = 0
        if candidates and (self.divider_age or self.confirm_change(candidates[0][0])):
            current, confidence = candidates[0]
            for other, quality in candidates[1:]:
                if quality >= 0.55:
                    branch = branch_type(current, other)
                    if branch:
                        self.alternate = other
                        break

        self.count = self.count + 1 if branch and branch == self.branch else int(branch is not None)
        self.branch = branch
        if self.count < self.confirm:
            self.alternate = None

        if current is None:
            self.missed += 1
            if self.missed > self.limit or self.confidence < 0.35:
                self.curve = None
                self.confidence = 0
            return

        self.curve = self.filter_curve(current)
        self.confidence = confidence
        self.missed = 0


def abrupt_turn(curve):
    if len(curve) < 26:
        return False
    dx = curve[12:, 0] - curve[:-12, 0]
    angle = np.arctan2(dx, 12)
    span = min(42, len(angle) - 1)
    return np.any(abs(angle[span:] - angle[:-span]) > np.deg2rad(35))


def valid_extension(curve, other, side):
    if curve is None or abrupt_turn(curve):
        return False
    x = curve[:, 0]
    if x.min() < 0 or x.max() >= ref_w or np.any(abs(np.diff(x)) > 4):
        return False
    if other is None:
        return True
    rows = shared_rows(curve, other)
    return np.all((2 * side - 1) * (x_at(curve, rows) - x_at(other, rows)) >= 15)


def dash_gaps(curve, x, y):
    inside = (y >= curve[0, 1]) & (y <= curve[-1, 1])
    near = abs(x - x_at(curve, y)) <= 12
    rows = np.unique(y[inside & near])
    if len(rows) < 4:
        return []
    return [(a, b) for a, b in zip(rows[1:-2], rows[2:-1]) if b - a >= 18]


class LaneTracker:
    def __init__(self, fps):
        self.reset(fps)

    def reset(self, fps):
        self.tracks = [LaneTrack(), LaneTrack()]
        self.width = 333.0
        self.sides = [LaneSide(), LaneSide()]
        self.bridge = LaneBridge(fps, ref_w, ref_h)
        self.history = LaneHistory(fps, int(roi_top * ref_h), ref_h)
        self.predicted = [[], []]
        self.gaps = [[], []]
        self.cross_age = 0
        self.cross_end = 0
        self.set_fps(fps)
        self.state = "lost"
        self.previous_scene = None
        self.event = self.candidate = ""
        self.duration = self.remaining = 0.0
        self.estimated_side = None
        self.continued = [False, False]
        self.emerging = [None, None]
        self.velocity = np.zeros((2, ref_h))
        self.display = np.full((2, ref_h), np.nan)
        self.empty = [0, 0]
        self.merge_candidate = None
        self.merge_count = 0
        self.merge_from = None
        self.merging = [False, False]
        self.coasting = [False, False]

    def set_fps(self, fps):
        self.cross_hold = max(1, round(fps * 0.17))
        self.cross_limit = max(1, round(fps * 0.5))
        for track in self.tracks:
            track.set_fps(fps)

    def live_interval(self, seconds):
        self.history.dt = self.bridge.dt = seconds
        period = 0.85 / self.tracks[0].fps + 0.15 * seconds
        self.set_fps(1 / period)
        self.cross_age = min(self.cross_age, self.cross_limit)

    def reject_drift(self, values, scores):
        history = self.history
        shared = np.isfinite(values).all(axis=0) & history.reliable_width()
        shared &= (history.paint_age < history.single_limit).all(axis=0)
        if shared.sum() < 10:
            return None
        gap = values[1] - values[0]
        shifts = abs(values - history.x)
        error = abs(gap - history.width)
        for i in range(2):
            moving = (shifts[i] > 35) & (shifts[1-i] < 16)
            limit = np.maximum(34, history.width * 0.13)
            conflict = shared & moving & (error > limit)
            if conflict.sum() < 10:
                continue
            if scores[i] < 0.5 or np.median(error[conflict]) > 60:
                return i
        return None

    def confirm_merge(self, side, values, scores, paint):
        if side is None or min(scores) < 0.70:
            self.merge_candidate = None
            return False
        x, y = paint
        rows = self.history.rows
        old = self.history.x[side]
        new = values[side]
        outward = (2 * side - 1) * (new - old)
        near = (rows >= 450) & (outward > 28)
        indices = y - rows[0]
        valid = near[indices] & np.isfinite(values[1-side, indices])
        anchor = valid & (abs(new[indices] - x) < 6)
        former = valid & (abs(old[indices] - x) < 12)
        if (anchor.sum() < 35 or np.ptp(y[anchor]) < 50 or former.sum() >= 5):
            self.merge_candidate = None
            return False
        if self.merge_candidate is not None:
            last_side, prior = self.merge_candidate
            delta = abs(new - prior)
            matched = near & (delta < 10)
            if last_side != side or matched.sum() < 35:
                self.merge_candidate = None
        self.merge_count = self.merge_count + 1 if self.merge_candidate is not None else 1
        self.merge_candidate = side, new.copy()
        return self.merge_count >= max(3, round(self.tracks[side].fps * 0.24))

    def reconstruct(self, frame, surface, branches, points, paint):
        self.predicted = [[], []]
        self.gaps = [[], []]
        curves = [t.curve if not t.missed else None for t in self.tracks]
        scores = np.array([float(t.confidence) if c is not None else 0.0
                           for t, c in zip(self.tracks, curves)])
        if branches or self.cross_age:
            self.merge_candidate = None
            self.history.reset()
            return curves, scores

        history = self.history
        history.predict()
        values = history.sample(curves)
        reject = self.reject_drift(values, scores)
        if reject is None:
            reject = history.outlier(values)
        if self.confirm_merge(reject, values, scores, paint):
            self.merge_from = reject, self.display[reject].copy(), 0.0
            self.merge_candidate = None
            history.reset()
            reject = None
        if reject is not None:
            track = self.tracks[reject]
            track.curve = None
            track.confidence = 0
            track.missed += 1
            curves[reject] = None
            values[reject] = np.nan
            scores[reject] = 0

        guide = values.copy()

        for i, curve in enumerate(curves):
            if curve is None:
                continue
            self.gaps[i] = dash_gaps(curve, *points)
            for a, b in self.gaps[i]:
                gap = (history.rows > a) & (history.rows < b)
                values[i, gap] = np.nan
                if b - a > 45:
                    guide[i, gap] = np.nan

        history.learn_width(values, scores)
        observed = values.copy()
        quality = scores.copy()
        history.match_paint(frame, observed, quality)
        history.correct(observed, quality, np.isfinite(values))
        estimates, confidence = history.estimate(guide, scores)
        for i, side in enumerate(("left", "right")):
            measured = curves[i]
            valid = np.isfinite(estimates[i])
            if measured is not None:
                rows = history.rows
                top, bottom = measured[[0, -1], 1]
                valid &= (rows >= top - 38) & (rows <= bottom + 38)
                valid &= (rows < top) | (rows > bottom)
            indices = np.flatnonzero(valid)
            for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                if len(part) < 12:
                    continue
                y = history.rows[part]
                x = estimates[i, part]
                if measured is not None:
                    at_top = y[-1] < top
                    end = -1 if at_top else 0
                    anchor = measured[0 if at_top else -1]
                    if abs(y[end] - anchor[1]) > 4 or abs(x[end] - anchor[0]) > 16:
                        continue
                    x = x + (anchor[0] - x[end]) * np.exp(-abs(y - y[end]) / 14)
                    edge = measured[:12] if at_top else measured[-12:]
                    slope = (edge[-1, 0] - edge[0, 0]) / (edge[-1, 1] - edge[0, 1])
                    tangent = anchor[0] + slope * (y - anchor[1])
                    bad = np.flatnonzero(abs(x - tangent) > 15)
                    if len(bad):
                        keep = slice(bad[-1] + 1, None) if at_top else slice(None, bad[0])
                        x, y, tangent = x[keep], y[keep], tangent[keep]
                        if len(y) < 12:
                            continue
                    x = tangent + (x - tangent) * (1 - np.exp(-abs(y - anchor[1]) / 14))
                if np.ptp(y) >= 90:
                    fitted = fit_lane((y, x))
                    if fitted is None:
                        continue
                    segment, _ = fitted
                else:
                    model = np.polynomial.Polynomial.fit(y, x, 2)
                    segment = np.column_stack((model(y), y))
                curve = road_clip(segment, surface, side)
                if not valid_extension(curve, curves[1 - i], i):
                    continue
                if measured is None:
                    previous = self.tracks[i].curve
                    if previous is not None and self.tracks[i].missed:
                        overlap = shared_rows(previous, curve)
                        deviation = x_at(curve, overlap) - x_at(previous, overlap)
                        if len(overlap) >= 12 and np.percentile(abs(deviation), 80) > 22:
                            continue
                if measured is None and self.predicted[i]:
                    prior = self.predicted[i][-1]
                    dy = curve[0, 1] - prior[-1, 1]
                    slope = (prior[-1, 0] - prior[-12, 0]) / 11
                    offset = curve[0, 0] - prior[-1, 0] - slope * dy
                    if abs(offset) > 10 + 0.5 * dy:
                        if len(prior) >= len(curve):
                            continue
                        self.predicted[i].pop()
                self.predicted[i].append(curve)
                if measured is None:
                    scores[i] = max(scores[i], np.median(confidence[i, part]))
        return curves, scores

    def update(self, frame, camera, mapping):
        scene = cv2.resize(frame[:360], (32, 18), interpolation=cv2.INTER_AREA).astype(float)
        if self.previous_scene is not None and np.mean(abs(scene - self.previous_scene)) > 36:
            self.reset(self.tracks[0].fps)
        self.previous_scene = scene
        top = int(roi_top * ref_h)
        gray = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2GRAY)
        surface = road_limit(gray)
        x, y, stop = marking_points(frame)
        cross = stop > 0
        if cross:
            self.cross_end = max(self.cross_end, stop)
        elif self.cross_age <= self.cross_limit - self.cross_hold:
            self.cross_end = 0
        if self.cross_end:
            keep = y >= self.cross_end
            x, y = x[keep], y[keep]
        self.cross_age = self.cross_limit if cross else max(0, self.cross_age - 1)
        centers = paint_centers(gray)
        paint = None if self.cross_age else centers
        sides = ("left", "right")
        groups = []
        for track, side in zip(self.tracks, sides):
            group = []
            for curve, conf in lane_candidates(x, y, side, track.curve):
                clipped = road_clip(curve, surface, side)
                if clipped is None or abrupt_turn(clipped):
                    continue
                rows = clipped[:, 1]
                sign = 1 if side == "right" else -1
                offset = sign * (clipped[:, 0] - ref_w / 2)
                near = rows >= 465
                minimum = 0.60 * (rows - 420)
                if conf < 0.65 and np.any(near) and np.median((offset - minimum)[near]) < 0:
                    continue
                group.append((clipped, conf))
            groups.append(group)

        groups = choose_pair(groups, self.tracks, self.width)
        for i, (track, side) in enumerate(zip(self.tracks, sides)):
            if self.cross_age:
                track.divider = None
                track.divider_count = track.divider_age = 0
                candidates = groups[i][:1]
                if candidates and track.curve is None and not self.cross_end:
                    c, confidence = candidates[0]
                    delta = overlap_error(track.pending, c)
                    if confidence < 0.5 or delta is None or delta > 12:
                        track.update([])
                        track.pending = c if confidence >= 0.5 else None
                        continue
                track.update(candidates)
                if track.missed:
                    track.curve = None
                    track.confidence = 0
                continue
            short = distant_lines(x, y, side)
            divider = inner_divider(groups[i], groups[1-i], short, side, self.width)
            selected = track.select_divider(groups[i], divider, short, side, surface)
            track.update(selected)
            if not track.missed and track.curve is not None and not track.divider_age:
                refined = align_paint(track.curve, paint, side)
                if refined is not track.curve and not abrupt_turn(refined):
                    track.curve = road_clip(refined, surface, side)
                if track.curve is not None and abrupt_turn(track.curve):
                    track.curve = None
                    track.confidence = 0
            if track.divider_age and track.curve is not None:
                track.branch = "split"
            if track.missed:
                track.curve = road_clip(track.curve, surface, side)
            track.alternate = road_clip(track.alternate, surface, side)

        left, right = self.tracks
        left.curve, right.curve = check_width(left.curve, right.curve)
        branches = any(t.alternate is not None or t.divider_age for t in self.tracks)

        if all(t.curve is not None and not t.missed for t in self.tracks):
            rows = shared_rows(left.curve, right.curve)
            near = rows[rows >= 475]
            if len(near) >= 12:
                gap = x_at(right.curve, near) - x_at(left.curve, near)
                if np.median(gap - 3 * (near - 500)) < 0.62 * self.width:
                    center = ref_w / 2
                    weaker = min(self.tracks, key=lambda t: abs(x_at(t.curve, near[-1]) - center))
                    if weaker.confidence < 0.68:
                        weaker.curve = None

        curves, scores = self.reconstruct(frame, surface, branches, (x, y), paint)

        if (not branches and not self.cross_age and min(scores) >= 0.5
                and all(c is not None for c in curves)):
            rows = shared_rows(left.curve, right.curve)
            if len(rows) >= 50:
                gap = x_at(right.curve, rows) - x_at(left.curve, rows)
                valid = np.ones(len(rows), dtype=bool)
                for gaps in self.gaps:
                    for a, b in gaps:
                        valid &= (rows <= a) | (rows >= b)
                width = np.median((gap - 3 * (rows - 500))[valid]) if valid.sum() >= 20 else 0
                if 265 < width < 395:
                    self.width += 0.04 * (width - self.width) + 0.012 * (333 - self.width)

        hints = None
        if self.cross_age:
            px, py = centers
            clear = (gray[:, 170:790] > 190).mean(axis=1)[py - top] < 0.28
            hints = px[clear], py[clear]
        uncertain = branches or (self.estimated_side is not None and not self.cross_age)
        virtual = self.bridge.update(curves, scores, bool(self.cross_age), uncertain, hints)
        if not self.bridge.active and not self.cross_age and not branches:
            for i, curve in enumerate(curves):
                if curve is None or scores[i] < 0.65:
                    continue
                part = self.bridge.partial_near(curve, i)
                if part is None:
                    continue
                clipped = road_clip(part, surface, sides[i])
                if clipped is None or abs(clipped[0, 1] - curve[-1, 1]) > 4:
                    continue
                if not valid_extension(clipped, curves[1 - i], i):
                    continue
                self.predicted[i] = [p for p in self.predicted[i] if p[-1, 1] <= curve[-1, 1]]
                self.predicted[i].append(clipped)
        for i, parts in enumerate(virtual):
            if not parts:
                continue
            if not self.bridge.active:
                if self.predicted[i] or self.tracks[i].curve is not None:
                    continue
                clipped = road_clip(parts[0], surface, sides[i])
                if clipped is None:
                    continue
                prior = self.display[i, clipped[:, 1].astype(int)]
                error = abs(clipped[:, 0] - prior)
                shared = np.isfinite(error)
                if shared.sum() >= 12 and np.median(error[shared]) > 16:
                    self.bridge.reset()
                    break
                parts = [clipped]
            self.predicted[i] = parts
            if curves[i] is None:
                scores[i] = self.bridge.strength

        if branches or self.cross_age:
            self.merge_from = None
        fine = paint_centers(gray, fine=True) if paint is not None else None
        if fine is not None:
            far = y < 446
            fine = np.r_[fine[0], x[far]], np.r_[fine[1], y[far].astype(int)]
        self.update_display(surface, paint, fine, gray, scores)
        self.update_event()
        if self.cross_age:
            self.state = "crossing"
        elif self.event:
            self.state = self.event
        elif self.bridge.active:
            self.state = "exit"
        elif any(self.is_prediction(i) and np.isfinite(self.display[i]).any() for i in range(2)):
            self.state = "predicted"
        else:
            count = np.isfinite(self.display).any(axis=1).sum()
            self.state = ("lost", "partial", "tracking")[count]

        for i, boundary in enumerate(self.sides):
            boundary.update(camera, mapping, self, i)

    def is_prediction(self, i):
        t = self.tracks[i]
        return bool(t.missed or t.curve is None or self.coasting[i]
                    or self.merging[i] or self.estimated_side == i)

    def update_event(self):
        dt = self.history.dt
        if self.cross_age or not np.isfinite(self.display).any():
            self.event = self.candidate = ""
            self.duration = self.remaining = 0
            return
        signal = ""
        for i, t in enumerate(self.tracks):
            side = ("left", "right")[i]
            if self.merging[i]:
                signal = f"merge {side}"
                break
            if t.alternate is not None:
                signal = f"{'fork' if t.branch == 'split' else 'merge'} {side}"
            if t.divider_age or self.estimated_side == i:
                signal = f"fork {side}"
        self.duration = self.duration + dt if signal and signal == self.candidate else dt
        self.candidate = signal
        if signal and (any(self.merging) or self.duration >= 0.14):
            self.event = "possible " + signal
            self.remaining = 0.32
        else:
            self.remaining -= dt
            if self.remaining <= 0:
                self.event = ""

    def update_display(self, surface, paint, fine, gray, scores):
        pending = self.emerging
        self.emerging = [None, None]
        previous, self.display = self.display, np.full_like(self.display, np.nan)
        velocity, self.velocity = self.velocity, np.zeros_like(self.velocity)
        previous_side, self.estimated_side = self.estimated_side, None
        self.continued = [False, False]
        self.merging = [False, False]
        self.coasting = [False, False]
        joined = [join_boundary(t, p) for t, p in zip(self.tracks, self.predicted)]
        wide = None
        if not (self.cross_age or self.bridge.active or self.merge_from):
            wide = check_corridor(joined, previous, self.width)
            if wide is not None and wide != previous_side and any(t.missed or t.curve is None for t in self.tracks):
                wide = None
        for i, track in enumerate(self.tracks):
            curve = joined[i]
            carry = curve is None
            if carry:
                self.empty[i] += 1
                if (self.cross_age or self.bridge.active or track.divider_age
                        or self.empty[i] > round(track.fps * 0.12)):
                    continue
                rows = np.flatnonzero(np.isfinite(previous[i]))
                if len(rows) < 25:
                    continue
                held = np.column_stack((previous[i, rows], rows))
                curve = road_clip(held, surface, ("left", "right")[i])
                if paint is not None:
                    px, py = paint
                    delta = px - previous[i, py]
                    support = abs(delta) < 22
                    if support.sum() >= 5 and np.ptp(py[support]) >= 12:
                        shift = np.clip(np.median(delta[support]), -9, 9)
                        if curve is None:
                            curve = held[held[:, 1] >= max(450, py[support].min() - 12)]
                        if len(curve) >= 12:
                            curve[:, 0] += shift
                if curve is None or len(curve) < 12:
                    continue
            else:
                self.empty[i] = 0
            inferred = carry or track.curve is None or track.missed > 0
            if self.merge_from is not None and self.merge_from[0] == i:
                _, origin, elapsed = self.merge_from
                elapsed += self.history.dt
                self.merge_from = None
                valid = np.flatnonzero(np.isfinite(origin))
                if not carry and elapsed < 0.28 and len(valid) >= 20:
                    take = (curve[:, 1] >= valid[0]) & (curve[:, 1] <= valid[-1])
                    if take.sum() >= 20:
                        curve = curve[take]
                        start = origin[curve[:, 1].astype(int)]
                        curve[:, 0] = start + (curve[:, 0] - start) * elapsed / 0.28
                        self.merge_from = i, origin, elapsed
                        self.merging[i] = True
            elif not carry:
                refine = fine is not None and not track.divider_age and not self.bridge.active
                if refine and len(curve) < 105:
                    longer = recover_dashes(curve, previous[i], fine, surface, ("left", "right")[i])
                    self.continued[i] = longer is not curve
                    curve = longer
                if refine and not inferred:
                    before = curve
                    curve = refine_boundary(
                        curve, fine, previous[i], surface, ("left", "right")[i],
                        self.tracks[1 - i].curve, previous[1 - i]
                    )
                    self.continued[i] |= bool(curve[0, 1] < before[0, 1])
                other = self.tracks[1 - i]
                matched = False
                if refine and not other.missed and (not inferred or wide == i):
                    stripe = emerging_divider(gray, curve, other.curve, i, self.width, wide == i)
                    self.emerging[i] = stripe
                    match = overlap_error(pending[i], stripe)
                    if match is not None and match < 8:
                        candidate = continue_divider(stripe, other.curve, i, self.width, wide == i)
                        if candidate is not stripe and len(candidate) >= 65:
                            matched = self.continued[i] = True
                            curve = candidate
                if track.divider_age and not self.cross_age:
                    reference = joined[1 - i]
                    if reference is None:
                        prior = previous[1 - i]
                        rows = np.flatnonzero(np.isfinite(prior))
                        if len(rows) >= 25 and self.empty[1 - i] <= 2:
                            reference = np.column_stack((prior[rows], rows))
                    extended = continue_divider(curve, reference, i, self.width)
                    self.continued[i] = extended is not curve
                    curve = extended
                if wide == i and not track.divider_age:
                    inferred = True
                    self.estimated_side = i
                if self.estimated_side == i and not matched:
                    reference = joined[1 - i]
                    rows = reference[:, 1]
                    gap = min(self.width, 350) + 3 * (rows - 500)
                    old = previous[:, rows.astype(int)]
                    span = old[1] - old[0]
                    use = (span > 0.60 * gap) & (span < gap)
                    gap[use] = 0.9 * span[use] + 0.1 * gap[use]
                    cols = reference[:, 0] + (2 * i - 1) * gap
                    valid = (gap > 55) & (cols > 0) & (cols < ref_w)
                    if valid.sum() >= 40:
                        curve = np.column_stack((cols[valid], rows[valid]))
                        self.continued[i] = True
                steady = not (self.cross_age or self.bridge.active)
                evidence = fine if steady and not (inferred or track.divider_age) else None
                curve = smooth_boundary(curve, previous[i], track.fps, inferred,
                                        steady, velocity[i], evidence)
            rows = curve[:, 1].astype(int)
            self.display[i, rows] = curve[:, 0]
            self.coasting[i] = carry
            if not (carry or self.merging[i] or track.divider_age):
                delta = self.display[i] - previous[i]
                shared = np.isfinite(delta)
                self.velocity[i, shared] = np.clip(delta[shared], -3, 3)

        gap = self.display[1] - self.display[0]
        conflict = np.flatnonzero(gap < 12)
        if len(conflict) and conflict[-1] < 450:
            end = conflict[-1] + 1
            if np.all(np.isfinite(self.display[:, end:]).sum(axis=1) >= 14):
                self.display[:, :end] = np.nan
                return
        if len(conflict):
            weaker = min(range(2), key=lambda k: (not self.coasting[k], scores[k]))
            self.display[weaker].fill(np.nan)
            self.coasting[weaker] = False


def join_boundary(track, predicted):
    values = np.full(ref_h, np.nan)
    for curve in predicted:
        values[curve[:, 1].astype(int)] = curve[:, 0]
    if track.curve is not None and (not track.missed or not predicted):
        values[track.curve[:, 1].astype(int)] = track.curve[:, 0]
    rows = np.flatnonzero(np.isfinite(values))
    if len(rows) < 2:
        return None
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    for a, b in zip(runs, runs[1:]):
        gap = b[0] - a[-1]
        left = a[max(0, len(a) - 12)]
        right = b[min(11, len(b) - 1)]
        start = (values[a[-1]] - values[left]) / max(1, a[-1] - left)
        end = (values[right] - values[b[0]]) / max(1, right - b[0])
        dx = values[b[0]] - values[a[-1]]
        error = abs(dx - gap * (start + end) / 2)
        if gap > 80 or abs(dx) > 4 * gap or error > 8 + 0.75 * gap:
            continue

        t = np.arange(1, gap) / gap
        secant = dx / gap
        s0, s1 = np.clip([start, end], secant - 0.8, secant + 0.8)
        bend = (s0 - secant) * (1 - t) - (s1 - secant) * t
        values[a[-1]+1:b[0]] = values[a[-1]] + t * dx + gap * t * (1 - t) * bend

    rows = np.flatnonzero(np.isfinite(values))
    broken = (np.diff(rows) > 1) | (abs(np.diff(values[rows])) > 4.5)
    if broken.any():
        groups = np.split(rows, np.flatnonzero(broken) + 1)
        if track.curve is not None and not track.missed:
            anchor = track.curve[len(track.curve) // 2, 1]
            rows = next(g for g in groups if anchor in g)
        else:
            rows = max(groups, key=len)
    if len(rows) < 2:
        return None
    return np.column_stack((values[rows], rows))


def check_corridor(curves, previous, width):
    left, right = curves
    if left is None or right is None:
        return None
    rows = shared_rows(left, right)
    rows = rows[rows >= 455]
    if len(rows) < 9:
        return None
    a, b = x_at(left, rows), x_at(right, rows)
    span = np.median(b - a - 3 * (rows - 500))
    if span <= max(395, width + 48):
        return None

    old = previous[:, rows.astype(int)]
    common = np.isfinite(old).all(axis=0)
    if common.sum() < 8:
        return None
    shift = np.median((np.array([a, b]) - old)[:, common], axis=1)
    side = int(shift[1] > -shift[0])
    if (2 * side - 1) * shift[side] < 15 and span < max(430, width + 92):
        return None
    return side


def recover_dashes(curve, previous, paint, surface, side):
    x, y = curve.T
    old = previous[y.astype(int)]
    shared = np.isfinite(old)
    if shared.sum() < 10:
        return curve
    shift = np.median((x - old)[shared])
    if abs(shift) > 12:
        return curve
    px, py = paint
    outside = (py < y[0]) | (py > y[-1])
    hits = py[outside & (abs(px - previous[py] - shift) < 10)]
    if len(hits) < 4 or np.ptp(hits) < 8:
        return curve
    first = int(min(y[0], hits.min()))
    last = int(max(y[-1], hits.max()))
    if last - first < len(y) + 12:
        return curve
    rows = np.arange(first, last + 1)
    cols = previous[rows] + shift
    cols[y.astype(int) - first] = x
    if not np.isfinite(cols).all() or np.max(abs(np.diff(cols))) > 4:
        return curve
    extended = road_clip(np.column_stack((cols, rows)), surface, side)
    if extended is None or extended[0, 1] > y[0]:
        return curve
    return extended


def emerging_divider(gray, outer, other, side, width, wide):
    if other is None or len(other) < 25:
        return None
    sign = 2 * side - 1
    if not wide:
        rows = shared_rows(outer, other)
        span = sign * (x_at(outer, rows) - x_at(other, rows))
        if np.count_nonzero((rows < 470) & (span > width + 3 * (rows - 500) + 48)) < 10:
            return None

    rows = np.arange(max(390, int(other[0, 1]) - 60), min(int(other[-1, 1]), 474))
    if len(rows) < 12:
        return None
    slope = (other[20, 0] - other[0, 0]) / 20
    reference = x_at(other, rows) + slope * np.minimum(0, rows - other[0, 1])
    target = reference + sign * (width + 3 * (rows - 500))
    cols = np.rint(target[:, None]).astype(int) + np.arange(-68, 26) * sign
    y = (rows - int(roi_top * ref_h))[:, None]
    x = cols.clip(5, ref_w - 6)
    contrast = gray[y, x].astype(float) - np.maximum(gray[y, x - 5], gray[y, x + 5])
    inside = sign * (x_at(outer, rows)[:, None] - x) > 40
    valid = inside & (sign * (x - ref_w / 2) > 20) & (gray[y, x] > (120 if wide else 185))
    peaks = np.where(valid, contrast, 0)
    hits = np.flatnonzero(peaks.max(axis=1) >= (8 if wide else 16))
    xs, ys = x[hits, peaks[hits].argmax(axis=1)], rows[hits]
    breaks = (np.diff(ys) > 3) | (abs(np.diff(xs)) > 4)
    for run in np.split(np.arange(len(ys)), np.flatnonzero(breaks) + 1):
        if len(run) < 12:
            continue
        m, b = np.polyfit(ys[run], xs[run], 1)
        min_slope = 0.38 if wide else -0.2
        if min_slope < sign * m < 1.8 and np.std(xs[run] - m * ys[run]) < 1.5:
            grid = np.arange(ys[run[0]], ys[run[-1]] + 1)
            return np.column_stack((m * grid + b, grid))
    return None


def continue_divider(curve, opposite, side, width, split=False):
    if opposite is None or len(opposite) < 10 or len(curve) < 10:
        return curve
    sign = 2 * side - 1
    start = int(curve[-1, 1])
    end = min(ref_h - 1, int(opposite[-1, 1]) + 45, start + 130)
    if end - start < 15:
        return curve
    if split:
        slope = (curve[-1, 0] - curve[0, 0]) / (len(curve) - 1)
        rows = np.arange(start + 1, end + 1)
        x = curve[-1, 0] + sign * max(sign * slope, 0.98) * (rows - start)
        span = sign * (x[-1] - x_at(opposite, end)) - 3 * (end - 500)
        if 0.65 * width < span < 1.12 * width and 0 <= x[-1] < ref_w:
            return np.vstack((curve, np.column_stack((x, rows))))
        return curve
    if opposite[0, 1] > start + 20:
        return curve
    gap = sign * (curve[-1, 0] - x_at(opposite, start))
    observed = gap - 3 * (start - 500)
    if gap < 36 or not 0.62 * width < observed < 1.24 * width:
        return curve
    width = 0.85 * observed + 0.15 * width

    x0 = curve[-1, 0]
    slope = (x0 - curve[-10, 0]) / 9
    near, last = opposite[-min(23, len(opposite))], opposite[-1]
    heading = (last[0] - near[0]) / max(1, last[1] - near[1])
    outer = last[0] + heading * (end - last[1])
    x1 = outer + sign * (width + 3 * (end - 500))
    secant = (x1 - x0) / (end - start)
    if not 0.45 < sign * secant < 2.9 or not 0 <= x1 < ref_w:
        return curve
    rows = np.arange(start + 1, end + 1)
    t = (rows - start) / (end - start)
    bend = np.clip(slope - secant, -1.2, 1.2)
    x = x0 + (rows - start) * (secant + bend * (1 - t))
    return np.vstack((curve, np.column_stack((x, rows))))


def spline_basis():
    t = np.arange(ref_h) / 15
    knots = np.arange(-1, int(t[-1]) + 3)
    distance = abs(t[:, None] - knots)
    basis = (np.maximum(2 - distance, 0) ** 3
             - 4 * np.maximum(1 - distance, 0) ** 3) / 6
    return basis


basis = spline_basis()


def refine_boundary(curve, paint, previous, surface, side, opposite, previous_other):
    x, y = curve.T
    start, end = int(y[0]), int(y[-1])
    if end - start < 40:
        return curve
    px, py = paint
    top = max(start - 30, int(roi_top * ref_h))
    rows = np.arange(top, end + 1)
    use = (py >= top) & (py <= end)
    if opposite is not None and len(opposite) >= 15:
        ox, oy = opposite.T
        slope = (ox[14] - ox[0]) / 14
        other = np.interp(py, oy, ox) + slope * np.minimum(py - oy[0], 0)
        supported = (py < oy[0]) & np.isfinite(previous_other[py])
        other[supported] = previous_other[py[supported]]
        apart = other - px if side == "left" else px - other
        use &= (apart >= 22) | (py > oy[-1])
    if use.sum() < 8:
        return curve
    px, py = px[use], py[use]
    r = py - top
    original = np.interp(rows, y, x)
    original += np.minimum(rows - start, 0) * (x[14] - x[0]) / 14
    model = original.copy()
    prior = previous[rows]
    shared = np.isfinite(prior) & (rows >= start)
    if shared.sum() >= 15:
        motion = np.median((original - prior)[shared])
        if abs(motion) < 16:
            near = np.isfinite(prior) & (abs(prior + motion - model) < 34)
            model[near] += (prior[near] + motion - model[near]) * 0.65

    b = basis[rows, top // 15:end // 15 + 4]
    second = np.diff(np.eye(b.shape[1]), n=2, axis=0)
    centers = (top // 15 + np.arange(len(second))) * 15
    strength = np.interp(centers, [420, 465, 520], [0.055, 1.8, 4.0])
    penalty = second.T @ (strength[:, None] * second)
    base = np.where(rows < start, 0., np.where(rows < 450, 0.009, 0.055))
    for step in range(3):
        error = abs(px - model[r])
        radius = (18 if step == 0 else 10) + 0.09 * np.maximum(450 - py, 0)
        valid = np.flatnonzero(error < radius)
        if len(valid) < 8:
            return curve
        order = valid[np.lexsort((error[valid], r[valid]))]
        idx = order[np.r_[True, np.diff(r[order]) > 0]]
        dr = np.diff(r[idx])
        link = (dr <= 4) & (abs(np.diff(px[idx])) <= 3.3 * dr + 2)
        idx = idx[np.r_[link, False] | np.r_[False, link]]
        far = py[idx][py[idx] < start]
        gaps = np.flatnonzero(np.diff(np.r_[far, start]) > 9)
        if gaps.size:
            idx = idx[gaps[-1] + 1:]
        if len(idx) < 8 or np.ptp(py[idx]) < 21:
            return curve
        hits = r[idx]
        weights = np.minimum(1., (8 if step == 0 else 4) / np.maximum(1, error[idx]))
        weight = base.copy()
        weight[hits] += weights
        target = base * original
        target[hits] += weights * px[idx]
        if py[idx][-1] < end - 10 and py[idx][-1] > 450:
            tail = py[idx][-1] - top
            weight[tail+1:] *= 0.12
            target[tail+1:] *= 0.12
        controls = np.linalg.solve(b.T @ (weight[:, None] * b) + penalty, b.T @ target)
        model = b @ controls

    good = py[idx][abs(model[hits] - px[idx]) < 4]
    if len(good) < 7:
        return curve
    first = start
    for row in good[good < start][::-1]:
        if first - row > 9:
            break
        first = row
    if first < start and (good < start).sum() < 3:
        first = start
    curvature = abs(np.diff(model, n=2))
    limit = np.interp(rows[1:-1], [420, 460, 540], [0.16, 0.042, 0.032])
    if np.any(curvature > limit):
        return curve
    sign = 1 if side == "right" else -1
    if np.any((np.diff(model) * sign < -0.12) & (rows[1:] > 460)):
        return curve
    new = np.column_stack((model, rows))[first-top:]
    if (np.any(abs(model[start-top:] - x) > np.interp(y, [420, 470], [45, 25]))
            or np.max(abs(np.diff(new[:, 0]))) > 4.3
            or np.any((new[:, 0] < 0) | (new[:, 0] >= ref_w))):
        return curve
    if first < start:
        clipped = road_clip(new, surface, side)
        if clipped is None or clipped[0, 1] > start:
            return new[start-first:]
        return clipped
    return new


def smooth_boundary(curve, previous, fps, inferred, allow_hold, velocity, paint):
    x, y = curve.T
    prior = previous[y.astype(int)]
    common = np.flatnonzero(np.isfinite(prior))
    if len(common) >= 10:
        delta = x[common] - prior[common]
        distance = np.median(abs(delta))
        if distance < 95:
            motion = np.median(delta)
            rate = 5.0 if inferred else 6.1
            rate += min(7, abs(motion) * 0.42)
            alpha = 1 - np.exp(-rate / fps)
            change = alpha * np.clip(delta, motion - 18, motion + 18)
            if allow_hold and not inferred:
                change += 0.38 * velocity[y[common].astype(int)]
            if paint is not None and distance < 9:
                px, py = paint
                rows = y[common]
                near = (py >= rows[0]) & (py <= rows[-1])
                matched = near & (abs(px - np.interp(py, y, x)) <= 2.5)
                hits = np.unique(py[matched])
                if len(hits) >= 16 and np.ptp(hits) >= 30:
                    support = np.searchsorted(hits, rows + 18) - np.searchsorted(hits, rows - 18)
                    strength = np.minimum(support / 24, 1.0)
                    step = 1 - np.exp(-10 / fps)
                    change += strength * step * np.clip(delta - change, -5, 5)
            change = np.clip(change, -14, 14)
            correction = np.interp(y, y[common], change - delta)
            margin = np.maximum(0, np.maximum(y[common[0]] - y, y - y[common[-1]]))
            x = x + correction * np.exp(-margin / 36)

            if allow_hold and distance < 16 and len(common) >= 25:
                valid = np.flatnonzero(np.isfinite(previous))
                top, bottom = int(y[0]), int(y[-1])
                first = round(0.68 * valid[0] + 0.32 * top)
                last = round(0.72 * valid[-1] + 0.28 * bottom)
                first = max(top - 5, first) if abs(top - valid[0]) > 1 else top
                last = min(bottom + 42, last) if abs(bottom - valid[-1]) > 1 else bottom
                if last - first >= 24:
                    rows = np.arange(first, last + 1)
                    cols = np.interp(rows, y, x)
                    missing = (rows < top) | (rows > bottom)
                    cols[missing] = previous[rows[missing]] + np.interp(
                        rows[missing], y[common], change)
                    if np.max(abs(np.diff(cols))) < 4.5:
                        x, y = cols, rows

    radius = min(10, len(x) - 1)
    padded = np.pad(x, radius, mode="reflect", reflect_type="odd")
    filtered = cv2.GaussianBlur(padded[:, None], (1, 2 * radius + 1), 4.1)
    return np.column_stack((np.clip(filtered[radius:-radius, 0], 0, ref_w - 1), y))


def message(text, image):
    font = cv2.FONT_HERSHEY_SIMPLEX
    w = image.shape[1]
    lines = text.splitlines() or [""]
    scale = max(0.6, w / 1750)
    while True:
        width = max(cv2.getTextSize(line, font, scale, 1)[0][0] for line in lines)
        if width <= w - 24 or scale <= 0.15:
            break
        scale *= 0.92
    (_, height), base = cv2.getTextSize("Ag", font, scale, 1)
    step = height + base + 6
    cv2.rectangle(image, (0, 0), (width + 24, len(lines) * step + 10), (20, 20, 20), -1)
    for i, line in enumerate(lines):
        cv2.putText(image, line, (12, height + 8 + i * step), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return image


def render_lanes(frame, tracker, projection):
    preview = frame.copy()
    h, w = frame.shape[:2]

    def draw(curve, color, thickness):
        curve = cv2.transform(curve[:, None, :], projection)[:, 0]
        points = np.rint(curve * [16 * w / ref_w, 16 * h / ref_h]).astype(np.int32)
        cv2.polylines(preview, [points], False, color, thickness, cv2.LINE_AA, 4)

    adjacent = []
    markings = []
    labels = [] if tracker.state in ("predicted", "partial", "lost") else [tracker.state]
    for i, color in enumerate(((255, 0, 0), (0, 0, 255))):
        x = tracker.display[i]
        rows = np.flatnonzero(np.isfinite(x))
        name = ("left", "right")[i]
        boundary = tracker.sides[i]
        note = boundary.kind
        if boundary.rule != "unknown":
            note += f" ({boundary.rule})"
        elif boundary.kind == "solid white":
            note += " (possible edge)"
        markings.append(f"{name} {note}")
        if boundary.neighbor is not None:
            draw(boundary.neighbor, (0, 195, 255), 3)
            adjacent.append(name)
        if not len(rows):
            labels.append(f"{name} lost")
            continue
        inferred = tracker.is_prediction(i)
        draw(np.column_stack((x[rows], rows)), color, 2 if inferred else 4)
        if inferred:
            labels.append(f"{name} predicted")
        elif tracker.predicted[i] or tracker.continued[i] or tracker.gaps[i]:
            labels.append(f"{name} extended")
    if adjacent:
        labels.append("adjacent? " + " + ".join(adjacent))
    return message("   |   ".join(labels) + "\n" + "   |   ".join(markings), preview)
