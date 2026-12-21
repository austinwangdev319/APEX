import numpy as np


class LaneHistory:
    def __init__(self, fps, top, height):
        self.dt = 1.0 / fps
        self.width_memory = 3.0
        self.single_limit = 1.1
        self.motion_limit = 0.17
        self.rows = np.arange(top, height)
        shape = (2, len(self.rows))

        self.x = np.zeros(shape)
        self.v = np.zeros(shape)
        self.pxx = np.zeros(shape)
        self.pxv = np.zeros(shape)
        self.pvv = np.zeros(shape)
        self.age = np.full(shape, np.inf)
        self.paint_age = np.full(shape, np.inf)
        self.last = np.full(shape, np.nan)
        self.hits = np.zeros(shape, dtype=int)
        self.quality = np.zeros(shape)

        self.width = np.zeros(len(self.rows))
        self.width_age = np.full(len(self.rows), np.inf)
        self.samples = np.zeros(len(self.rows), dtype=int)
        self.deviation = np.zeros(len(self.rows))

    def reset(self):
        self.age.fill(np.inf)
        self.paint_age.fill(np.inf)
        self.quality.fill(0)
        self.v.fill(0)
        self.last.fill(np.nan)
        self.width_age.fill(np.inf)
        self.hits.fill(0)
        self.samples.fill(0)

    def sample(self, curves):
        values = np.full_like(self.x, np.nan)
        for i, curve in enumerate(curves):
            if curve is not None:
                values[i] = np.interp(self.rows, curve[:, 1], curve[:, 0],
                                      left=np.nan, right=np.nan)
        return values

    def predict(self):
        dt = self.dt
        decay = np.exp(-dt / 0.22)
        self.age += dt
        self.paint_age += dt
        self.width_age += dt
        self.x += self.v * dt
        self.v *= decay
        self.pxx += 2 * dt * self.pxv + dt ** 2 * self.pvv + 28 * dt
        self.pxv = decay * (self.pxv + dt * self.pvv)
        self.pvv = decay ** 2 * self.pvv + 8000 * dt

    def correct(self, values, scores, direct):
        valid = np.isfinite(values)
        residual = values - self.x
        new = valid & ((self.age > 1.2) | (np.abs(residual) > 45))
        self.x[new] = values[new]
        self.v[new] = 0
        self.pxx[new], self.pxv[new], self.pvv[new] = 16, 0, 900
        self.hits[new] = 0

        use = valid & ~new
        noise = (3 + 8 * (1 - scores[:, None])) ** 2
        variance = (self.pxx + noise)[use]
        kx = self.pxx[use] / variance
        kv = self.pxv[use] / variance
        self.x[use] += kx * residual[use]
        self.v[use] = np.clip(self.v[use] + kv * residual[use], -150, 150)
        self.pvv[use] -= kv * self.pxv[use]
        self.pxv[use] *= 1 - kx
        self.pxx[use] *= 1 - kx
        self.age[valid] = 0
        self.paint_age[direct] = 0
        self.last[direct] = values[direct]
        self.hits[valid] += 1
        self.quality[new] = 0
        measured = np.broadcast_to(scores[:, None], self.x.shape)
        self.quality[valid] = np.maximum(measured[valid], 0.85 * self.quality[valid])

    def learn_width(self, values, scores):
        if min(scores) < 0.50:
            return
        gap = values[1] - values[0]
        error = gap - self.width
        nominal = 333 + 3 * (self.rows - 500)
        valid = np.isfinite(gap) & (gap > np.maximum(30, nominal * 0.62))
        valid &= gap < nominal * 1.42 + 45
        fresh = self.width_age > self.width_memory
        valid &= fresh | (np.abs(error) < np.maximum(42, self.width * 0.22))
        if valid.sum() < 20:
            return
        start = valid & fresh
        self.samples[start] = 0
        self.width[start] = gap[start]
        self.deviation[start] = 0
        update = valid & ~fresh
        weight = 1 - np.exp(-self.dt / 0.38)
        self.width[update] += weight * error[update]
        self.deviation[update] += weight * (abs(error[update]) - self.deviation[update])
        self.samples[valid] += 1
        self.width_age[valid] = 0

    def reliable_width(self):
        return ((self.samples >= 5) & (self.width_age <= self.width_memory)
                & (self.deviation < 30) & (self.width > 45))

    def outlier(self, values):
        gap = values[1] - values[0]
        valid = self.reliable_width() & np.isfinite(gap) & (self.rows >= 455)
        valid &= (self.paint_age <= self.width_memory).all(axis=0)
        if valid.sum() < 14:
            return None
        shrink = self.width[valid] - gap[valid]
        change = np.median(shrink)
        if -95 < change < max(60, 0.24 * np.median(self.width[valid])):
            return None
        shifts = np.abs(values[:, valid] - self.x[:, valid])
        errors = np.median(shifts, axis=1)
        side = int(np.argmax(errors))
        if errors[side] > 55 and errors[1 - side] < 28:
            return side
        return None

    def match_paint(self, frame, values, scores):
        for i, sign in enumerate((-1, 1)):
            if scores[1 - i] < 0.55 or np.any(np.isfinite(values[i])):
                continue
            target = values[1 - i] + sign * self.width
            valid = self.reliable_width() & (self.rows >= 445)
            valid &= (target > 70) & (target < frame.shape[1] - 70)
            valid &= (self.age[i] <= self.single_limit) & (self.hits[i] >= 3)
            valid &= self.paint_age[i] <= self.width_memory
            valid &= abs(target - self.x[i]) < 85
            if valid.sum() < 28:
                continue

            rows = self.rows[valid]
            offsets = np.arange(-36, 37, 2)
            cols = np.rint(target[valid, None] + offsets).astype(int)
            radius = np.clip((rows - 405) // 5, 10, 24)[:, None]
            center = frame[rows[:, None], cols].astype(float)
            left = frame[rows[:, None], cols - radius].astype(float)
            right = frame[rows[:, None], cols + radius].astype(float)
            red = center[:, :, 2]
            warmth = red - center[:, :, 0]
            background = (left + right) / 2
            contrast = warmth - (background[:, :, 2] - background[:, :, 0])
            paint = (warmth >= 16) & (contrast >= 9) & (red > background[:, :, 2] + 6)
            counts = paint.sum(axis=0)
            best = np.argmax(counts - 0.08 * np.abs(offsets))
            support = rows[paint[:, best]]
            if len(support) < max(12, 0.24 * len(rows)) or np.ptp(support) < 24:
                continue

            seen = paint[:, best]
            values[i, valid.nonzero()[0][seen]] = cols[seen, best]
            scores[i] = 0.46

    def estimate(self, values, scores):
        missing = ~np.isfinite(values)
        age = self.age
        reliable = (self.hits >= 3) & (self.quality >= 0.36)
        reliable &= self.paint_age <= self.width_memory
        motion = missing & reliable & (age <= self.motion_limit) & (self.pxx < 130)
        result = np.where(motion, self.x, np.nan)
        confidence = np.where(motion, self.quality * np.exp(-age / 0.16), 0.0)
        extra = missing & reliable & (age > self.motion_limit) & (age <= 0.25)
        extra &= (self.pxx < 130) & (self.paint_age <= 0.25) & np.isfinite(self.last)
        for i in range(2):
            if not extra[i].any():
                continue
            seen = self.rows[np.isfinite(values[i])]
            if len(seen) >= 12 and scores[i] >= 0.50:
                extra[i] &= np.min(np.abs(self.rows[:, None] - seen), axis=1) <= 38
            else:
                extra[i] = False
        result[extra] = self.last[extra] + np.clip(self.x[extra] - self.last[extra], -18, 18)
        confidence[extra] = self.quality[extra] * np.exp(-age[extra] / 0.22)

        for i, sign in enumerate((-1, 1)):
            other = values[1 - i]
            conflict = np.isfinite(other) & (sign * (self.x[i] - other) < 15)
            confidence[i, conflict] = 0
            if scores[1 - i] < 0.50:
                continue
            use = missing[i] & np.isfinite(other) & self.reliable_width()
            if not use.any():
                continue
            expected = other + sign * self.width
            local_age = age[i]
            recent = np.flatnonzero((age[i] <= self.single_limit) & reliable[i])
            if recent.size >= 12:
                distance = abs(self.rows[:, None] - self.rows[recent])
                nearby = np.where(distance <= 54, age[i, recent], np.inf)
                support_age = np.partition(nearby, 11, axis=1)[:, 11]
                local_age = np.minimum(local_age, support_age + 0.12)
            use &= (local_age <= self.single_limit) & reliable[i]
            use &= np.abs(self.x[i] - expected) < 85
            blend = 0.5 * np.exp(-age[i, use] / 0.18)
            difference = abs(self.x[i, use] - expected[use])
            blend *= 1 + 0.9 * np.clip((difference - 14) / 24, 0, 1)
            result[i, use] = expected[use] + blend * (self.x[i, use] - expected[use])
            confidence[i, use] = (
                scores[1 - i] * np.exp(-local_age[use])
                * np.exp(-self.deviation[use] / 50)
                * np.exp(-self.width_age[use] / 8)
                * np.where(self.paint_age[i, use] > age[i, use], 0.85, 1.0)
            )

        recent = missing & np.isfinite(self.last) & (self.paint_age <= self.motion_limit)
        limit = 3.0 + 115 * self.paint_age[recent]
        delta = result[recent] - self.last[recent]
        result[recent] = self.last[recent] + np.clip(delta, -limit, limit)

        pair = np.where(missing, result, values)
        crossed = (pair[1] - pair[0]) < 15
        confidence[:, crossed] = 0
        result[confidence < 0.18] = np.nan
        return result, confidence


class LaneBridge:
    gap_limit = 0.85

    def __init__(self, fps, width, height):
        self.dt = 1 / fps
        self.center = width / 2
        self.rows = np.arange(round(height * 0.80), height)
        self.reset()

    def reset(self):
        self.samples = []
        self.clock = 0.0
        self.entry = None
        self.elapsed = 0
        self.unseen = 0
        self.offset = 0
        self.active = False
        self.strength = 0

    def profile(self, curve):
        rows = self.rows
        x, y = curve.T
        if len(y) < 42 or y[-1] < rows[-1] - 32 or y[0] > rows[0] + 32:
            return None
        span = 28
        start = (x[span] - x[0]) / (y[span] - y[0])
        end = (x[-1] - x[-span-1]) / (y[-1] - y[-span-1])
        values = np.interp(rows, y, x)
        values += start * np.minimum(0, rows - y[0])
        values += end * np.maximum(0, rows - y[-1])
        return values

    def remember(self, curves, scores):
        if min(scores) < 0.52 or any(c is None for c in curves):
            return
        profiles = [self.profile(c) for c in curves]
        if any(p is None for p in profiles):
            return
        left, right = profiles
        width = right - left
        if not (left[-1] < self.center < right[-1] and width.min() > 28
                and 275 < width[-1] < 610 and width[-1] > width[0] + 95):
            return
        pair = np.array(profiles)
        if self.samples and np.max(abs(pair - self.samples[-1][1])) > 58:
            self.samples.clear()
            self.entry = None
        self.samples.append((self.clock, pair))
        while len(self.samples) > 3 and self.clock - self.samples[0][0] >= 0.30 - 1e-6:
            self.samples.pop(0)
        self.elapsed = 0
        if len(self.samples) >= 3:
            self.entry = np.median([p for _, p in self.samples], axis=0)

    def paint_shift(self, paint):
        x, y = paint
        offsets = []
        for edge in self.entry:
            error = x - np.interp(y, self.rows, edge)
            use = (y >= self.rows[0]) & (abs(error - self.offset) < 38)
            rows, delta = y[use], error[use]
            if len(rows) < 12:
                continue
            breaks = (np.diff(rows) > 2) | (abs(np.diff(delta)) > 3)
            runs = np.split(np.arange(len(rows)), np.flatnonzero(breaks) + 1)
            good = []
            for run in runs:
                if len(run) < 7:
                    continue
                a, b = run[0], run[-1]
                if rows[b] - rows[a] >= 6 and np.ptp(delta[run]) < 7:
                    good.extend(delta[run])
            if len(good) >= 12 and np.std(good) < 5:
                offsets.append(np.median(good))
        if not offsets or np.ptp(offsets) > 15:
            return None
        return np.mean(offsets)

    def partial_near(self, curve, side):
        if self.entry is None or self.elapsed > 0.20 or curve is None or len(curve) < 12:
            return None
        rows = self.rows
        if curve[-1, 1] >= rows[-1] - 32:
            return None
        overlap = rows[(rows >= curve[0, 1]) & (rows <= curve[-1, 1])]
        if len(overlap) < 20:
            return None
        delta = np.interp(overlap, curve[:, 1], curve[:, 0]) - np.interp(overlap, rows, self.entry[side])
        shift = np.median(delta)
        if abs(shift) > 8 or np.percentile(abs(delta - shift), 75) > 3:
            return None
        y = rows[rows >= curve[-1, 1]]
        if len(y) < 12:
            return None
        x = np.interp(y, rows, self.entry[side]) + shift
        dy = curve[-1, 1] - curve[-12, 1]
        if dy <= 0:
            return None
        slope = (curve[-1, 0] - curve[-12, 0]) / dy
        tangent = curve[-1, 0] + slope * (y - curve[-1, 1])
        if abs(x[0] - tangent[0]) > 4 or np.max(abs(x - tangent)) > 8:
            return None
        x += (tangent[0] - x[0]) * np.exp(-(y - y[0]) / 14)
        return np.column_stack((x, y))

    def short_gap(self, curves):
        result = [[], []]
        if self.entry is None:
            return result
        first, start = self.samples[0]
        last, end = self.samples[-1]
        span = last - first
        velocity = np.clip(np.median(end - start) / span, -40, 40)
        shift = np.clip(velocity * (span / 2 + 0.22 * (1 - np.exp(-self.elapsed / 0.22))), -12, 12)
        for i, curve in enumerate(curves):
            if curve is None:
                continue
            x, y = curve[curve[:, 1] >= self.rows[0]].T
            if len(y) < 20:
                return result
            delta = x - np.interp(y, self.rows, self.entry[i])
            if np.max(abs(delta)) > 24:
                return result
            shift = np.interp(self.rows, y, delta)
        for i, curve in enumerate(curves):
            if curve is None:
                result[i].append(np.column_stack((self.entry[i] + shift, self.rows)))
        self.strength = 0.55 * np.exp(-self.elapsed / 0.40)
        return result

    def update(self, curves, scores, crossing, branch, paint):
        self.clock += self.dt
        self.elapsed += self.dt
        complete = all(c is not None for c in curves)
        if branch:
            if self.active or self.elapsed > 0.4:
                self.reset()
            return [[], []] if complete else self.short_gap(curves)
        if not self.active and self.elapsed > self.gap_limit:
            self.reset()
        if not crossing:
            if complete:
                if self.active:
                    self.reset()
                self.remember(curves, scores)
                return [[], []]
            if not self.active:
                return self.short_gap(curves)
        if self.entry is None:
            return [[], []]
        self.active = True

        shifts = []
        for i, c in enumerate(curves):
            if c is None or scores[i] < 0.48:
                continue
            x, y = c.T
            use = (y >= self.rows[0]) & (y <= self.rows[-1])
            if use.sum() < 18:
                continue
            error = x[use] - np.interp(y[use], self.rows, self.entry[i])
            shift = np.median(error)
            if abs(shift - self.offset) > 58 or np.std(error) > 16:
                self.reset()
                return [[], []]
            shifts.append(shift)
        if not shifts and paint is not None:
            hint = self.paint_shift(paint)
            if hint is not None:
                self.offset += (1 - np.exp(-self.dt / 0.24)) * np.clip(hint - self.offset, -20, 20)
        self.unseen = 0 if shifts else self.unseen + self.dt
        if self.unseen > 3.0 or self.elapsed > 6.5:
            self.reset()
            return [[], []]
        if shifts:
            gain = 1 - np.exp(-self.dt / 0.18)
            self.offset += gain * np.clip(np.median(shifts) - self.offset, -25, 25)

        self.strength = 0.65 * np.exp(-self.unseen / 2.4 - self.elapsed / 9)
        result = [[], []]
        for i, c in enumerate(curves):
            rows = self.rows
            x = self.entry[i] + self.offset
            if c is None:
                result[i].append(np.column_stack((x, rows)))
                continue

            for at_top in (True, False):
                anchor, y = c[0 if at_top else -1]
                if not rows[0] <= y <= rows[-1]:
                    continue
                part = rows <= y if at_top else rows >= y
                if part.sum() < 4:
                    continue
                delta = anchor - np.interp(y, rows, x)
                if abs(delta) > 32:
                    continue
                extension = x[part] + delta * np.exp(-abs(rows[part] - y) / 30)
                result[i].append(np.column_stack((extension, rows[part])))
        return result
