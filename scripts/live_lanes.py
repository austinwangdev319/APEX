import argparse
from collections import deque
import sys
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np

if __package__:
    from .lane_detection import LaneTracker, marking_points, message, ref_h, ref_w, render_lanes
else:
    from lane_detection import LaneTracker, marking_points, message, ref_h, ref_w, render_lanes


window = "APEX - live preview"
max_age = 0.25


def road_bottom(frame):
    start = ref_h // 2
    h, w = frame.shape[:2]
    strip = frame[h // 2:, w // 3:2 * w // 3]
    strip = cv2.resize(strip, (ref_w // 3, start), interpolation=cv2.INTER_AREA)[:, ::3]
    edges = cv2.absdiff(strip[4:], strip[:-4]).max(axis=2) > 20
    support = cv2.blur(edges.mean(axis=1)[:, None], (1, 7))[:, 0]
    broad = cv2.morphologyEx((support > 0.32).astype(np.uint8)[:, None],
                             cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))[:, 0]
    rows = np.flatnonzero(np.convolve(broad, np.ones(10), "valid") == 10)
    bottom, best = ref_h - 1, 23
    for row in rows:
        if row < 22 or broad[row - 22:row].sum() > 2:
            continue
        score = broad[row:row + 76].sum()
        if score > best:
            bottom, best = start + int(row) - 2, score
    return bottom


def road_points(frame, bottom):
    x, y, stop = marking_points(frame, top=0.34, step=1)
    if 0 < stop <= bottom:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    u, v = x.astype(int), y.astype(int)
    pad = 11
    left = gray[v, u - pad]
    right = gray[v, (u + pad).clip(max=ref_w - 1)]
    keep = ((v <= bottom) & (np.minimum(left, right) > 40)
            & (gray[v, u].astype(int) - np.maximum(left, right) > 18))
    return v[keep], u[keep]


def estimate_view(recent, bottom):
    mask = np.zeros((ref_h, ref_w), np.uint8)
    for _, points in recent:
        mask[points] = 255
    mask[bottom + 1:] = 0
    y, x = np.where(mask)
    if len(x) < 16:
        return None
    lines = cv2.HoughLinesP(mask, 2, np.pi / 180, 10, minLineLength=27, maxLineGap=65)
    if lines is None:
        return None
    sides = [[], []]
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:48]:
        if abs(y2 - y1) < 16:
            continue
        slope = (x2 - x1) / (y2 - y1)
        if not 0.35 < abs(slope) < 3.2:
            continue
        hits = (abs(x - x1 - slope * (y - y1)) <= 4) & (slope * (x - ref_w / 2) > 0)
        yy, idx = np.unique(y[hits], return_index=True)
        xx = x[hits][idx]
        linked = np.diff(yy) <= 4
        good = np.r_[linked, False] | np.r_[False, linked]
        if good.sum() < 10 or np.ptp(yy[good]) < 19:
            continue
        m, b = np.polyfit(yy[good], xx[good], 1)
        if not 0.35 < abs(m) < 3.2:
            continue
        sides[int(m > 0)].append((good.sum(), m, b, yy[good].max()))

    best, view = -np.inf, None
    for nl, ml, bl, yl in sides[0]:
        for nr, mr, br, yr in sides[1]:
            if not 0.6 < -ml / mr < 1.67:
                continue
            horizon = (bl - br) / (mr - ml)
            center = ml * horizon + bl
            near = min(bottom, horizon + ref_w * 0.84 / (mr - ml))
            width = (mr - ml) * (near - horizon)
            mid = center + (mr + ml) * (near - horizon) / 2
            if (max(yl, yr) < near - 48 or not 0.26 < horizon / ref_h < 0.78
                    or abs(center - ref_w / 2) > 125
                    or abs(mid - ref_w / 2) > min(115, width * 0.30)
                    or min(yl, yr) - horizon < 40 or near - horizon < 70 or width < 170):
                continue
            support = min(nl, 18) + min(nr, 18)
            score = support - width / 7 - abs(mid - ref_w / 2) / 10
            if score > best:
                best = score
                view = horizon, center, near, width
    return view


def projection(horizon, center, bottom, width):
    depth = ref_h - 1 - (500 - 333 / 3)
    sx = width / (3 * depth)
    sy = (bottom - horizon) / depth
    return np.array([[sx, 0, center - sx * ref_w / 2],
                     [0, sy, bottom - sy * (ref_h - 1)]])


def expose_road(image, bottom=ref_h - 1):
    level = np.median(image[bottom - 100:bottom - 12:4, 360:600:4, 1])
    if 25 <= level < 80:
        return cv2.convertScaleAbs(image, alpha=min(1.8, 80 / level))
    return image


class LiveTracker:
    def __init__(self, fps, view=None):
        self.fps = fps
        self.view = view
        self.shape = None
        self.reset()

    @property
    def ready(self):
        return self.transform is not None

    def reset(self):
        self.mapping = None
        self.samples = deque(maxlen=20)
        self.recent = deque(maxlen=8)
        self.hood = None
        self.shifts = deque(maxlen=4)
        self.transform = None
        if self.view is not None:
            horizon, width = self.view
            self.transform = projection(horizon * (ref_h - 1), ref_w / 2, ref_h - 1, width * ref_w)
        self.previous = None
        self.tracker = LaneTracker(self.fps)

    def align(self, frame, stamp):
        bottom = road_bottom(frame)
        if self.ready:
            if bottom == ref_h - 1 or abs(bottom - self.hood) < 14:
                self.shifts.clear()
                return
            self.shifts.append(bottom)
            if len(self.shifts) < 4 or np.ptp(self.shifts) > 6:
                return
            self.reset()

        if self.recent and not 0 < stamp - self.recent[-1][0] <= max_age:
            self.recent.clear()
            self.samples.clear()
        image = cv2.resize(frame, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        points = road_points(expose_road(image, bottom), bottom)
        if points is None or len(points[0]) < 8:
            return
        self.recent.append((stamp, points))
        while stamp - self.recent[0][0] > 0.32:
            self.recent.popleft()
        sample = estimate_view(self.recent, bottom)
        if sample is None:
            return
        self.samples.append((stamp, sample))
        while stamp - self.samples[0][0] > 1.5:
            self.samples.popleft()
        if len(self.samples) < 3:
            return
        pairs = np.array([p for _, p in self.samples])
        matching = (abs(pairs - sample) < [10, 18, 12, 45]).all(axis=1)
        if matching.sum() < 3 or stamp - self.samples[matching.argmax()][0] < 0.10:
            return
        horizon, center, near, width = np.median(pairs[matching], axis=0)
        self.transform = projection(horizon, center, near, width)
        self.hood = bottom if bottom < ref_h - 1 else None
        self.recent.clear()
        self.samples.clear()
        print(f"road rows {horizon:.0f}-{near:.0f}   width {width:.0f}", flush=True)

    def drop_motion(self):
        self.tracker.reset(self.fps)
        self.previous = None

    def update(self, frame, stamp):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
            raise RuntimeError("expected 8-bit bgr frames")
        if self.shape != frame.shape:
            if self.shape is not None:
                self.reset()
            self.shape = frame.shape
            print(f"input {frame.shape[1]}x{frame.shape[0]}", flush=True)

        blank = np.ptp(frame[::16, ::16, 1]) < 6
        if self.previous is not None:
            dt = stamp - self.previous
            if blank or not 0 < dt <= max_age:
                self.drop_motion()
            else:
                self.tracker.live_interval(max(1 / 120, dt))
        if blank:
            self.recent.clear()
            self.shifts.clear()
            self.samples.clear()
            return False

        if not self.ready or self.hood is not None:
            self.align(frame, stamp)
            if not self.ready or (self.shifts and self.shifts[-1] < self.hood):
                if self.previous is not None:
                    self.drop_motion()
                return False

        if self.mapping is None:
            h, w = frame.shape[:2]
            scale = np.array([[w / ref_w], [h / ref_h]])
            self.mapping = self.transform * scale
            self.mapping[:, 2:] += (scale - 1) / 2
        image = cv2.warpAffine(frame, self.mapping, (ref_w, ref_h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        self.previous = stamp
        self.tracker.update(expose_road(image), frame, self.mapping)
        return True

    def draw(self, frame):
        if self.previous is None:
            return message("aligning road   f rotate   r reset", frame.copy())
        return render_lanes(frame, self.tracker, self.transform)


class Camera:
    def __init__(self, capture):
        self.capture = capture
        self.ready = Condition()
        self.latest = None
        self.stopped = Event()
        self.error = None
        self.skipped = 0
        self.worker = Thread(target=self.read, daemon=True)

    def read(self):
        try:
            while not self.stopped.is_set():
                ok, frame = self.capture.read()
                stamp = monotonic()
                if not ok or frame is None or not frame.size:
                    self.stopped.wait(0.01)
                    continue
                with self.ready:
                    if self.latest is not None:
                        self.skipped += 1
                    self.latest = (stamp, frame)
                    self.ready.notify()
        except (RuntimeError, cv2.error) as exc:
            with self.ready:
                self.error = exc
                self.ready.notify()
        finally:
            self.capture.release()

    def take(self):
        with self.ready:
            self.ready.wait_for(lambda: self.error or self.latest is not None, 0.02)
            if self.error:
                raise RuntimeError(str(self.error))
            item, self.latest = self.latest, None
            return item

    def close(self):
        self.stopped.set()
        self.worker.join(timeout=1)


def preview(camera, fps, args):
    live = LiveTracker(fps, args.view)
    rotate = args.rotation == 180
    count = ready = both = stale = 0
    limit = args.frames or (120 if args.check else None)
    costs = deque(maxlen=300)
    last_good = monotonic()
    waiting = True
    if not args.check:
        print("f rotate   r reset   q quit")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1152, 648)
        blank = np.zeros((360, 640, 3), np.uint8)
        cv2.imshow(window, message("waiting for input", blank))

    while not limit or count < limit:
        if not args.check:
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("f"), ord("F")):
                rotate = not rotate
                live.reset()
            if key in (ord("r"), ord("R")):
                live.reset()
        item = camera.take()
        now = monotonic()
        if now - last_good > (3 if count else 8):
            raise RuntimeError("camera timed out")
        if not waiting and now - last_good > max_age:
            waiting = True
            if not args.check:
                cv2.imshow(window, message("waiting for camera", np.zeros_like(blank)))
        if item is None:
            continue
        stamp, frame = item
        if now - stamp > max_age:
            stale += 1
            continue
        begin = monotonic()
        if rotate:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        aligned = live.update(frame, stamp)
        if not args.check:
            result = live.draw(frame)
        end = monotonic()
        if end - stamp > max_age:
            live.drop_motion()
            stale += 1
            continue
        waiting = False
        last_good = stamp
        count += 1
        ready += int(aligned)
        if aligned:
            both += int(np.isfinite(live.tracker.display).any(axis=1).all())
        costs.append(1000 * (end - begin))
        if not args.check:
            cv2.imshow(window, result)

    print(f"processed {count}, view ready {ready}, both displayed {both} including estimates")
    print(f"skipped {camera.skipped}, stale {stale}")
    if costs:
        print(f"last {len(costs)} frames, median processing {np.median(costs):.1f} ms, "
              f"p95 {np.percentile(costs, 95):.1f} ms")
    if count and not ready:
        print("check orientation and make sure both lane boundaries are visible")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="local camera index (default 0)")
    parser.add_argument("--rotation", type=int, choices=(0, 180), default=180,
                        help="180 for overhead mounts (default), 0 for upright cameras")
    parser.add_argument("--fps", type=int, default=30, help="requested camera rate")
    parser.add_argument("--frames", type=int, help="stop after this many frames")
    parser.add_argument("--view", nargs=2, type=float, metavar=("HORIZON", "WIDTH"),
                        help="vanishing row and bottom lane width as fractions of image height and width")
    parser.add_argument("--check", action="store_true", help="no window, defaults to 120 camera frames")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("camera index must be nonnegative")
    if not 5 <= args.fps <= 120 or (args.frames is not None and args.frames <= 0):
        parser.error("use 5-120 fps and a positive frame count")
    if args.view and not (0.25 <= args.view[0] <= 0.8 and 0.25 <= args.view[1] <= 0.9):
        parser.error("use a horizon of 0.25-0.80 and a lane width of 0.25-0.90")

    capture = cv2.VideoCapture(args.camera)
    camera = Camera(capture)
    try:
        if not capture.isOpened():
            raise RuntimeError("cannot open camera, check its index and permission")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        capture.set(cv2.CAP_PROP_FPS, args.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        camera.worker.start()
        preview(camera, fps if 5 <= fps <= 120 else args.fps, args)
    finally:
        if camera.worker.ident is not None:
            camera.close()
        else:
            capture.release()
        if not args.check:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error) as exc:
        sys.exit(f"live preview error: {exc}")
