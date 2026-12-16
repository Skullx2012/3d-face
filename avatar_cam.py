#!/usr/bin/env python3
"""
Avatar Cam - turn on your webcam and get a live 3D cartoon version of you.

It tracks your body, hands (every finger) and face (468 points), builds a 3D
cartoon model from them every frame, and lets you spin around it with the
mouse. Parts that are closer to the camera are drawn in front, so a hand in
front of your face, or crossed arms, come out right.

It also spots everyday things around you (phones, cups, bottles, laptops,
books and about 75 more, with the YOLOX detector) and puts them in the 3D
scene as cartoon props. A thing you hold moves with your hand. And it measures
your real hair outline (length, volume, locks) and shapes the 3D hair to it.

Quick start:   python avatar_cam.py      (or double-click run.bat on Windows)

Controls (click the window first):
    mouse drag   rotate the 3D view         double-click  reset view
    A / D        turn left / right          W / S         tilt
    R            reset view                 Space         auto-spin
    C            change color theme         V             side-by-side / avatar only
    L            tracking dots on/off       P             save a picture
    O            object detection on/off
    + / -        quality up / down          H             help
    Q / Esc      quit

Options:
    --camera 1             use another webcam
    --quality auto|high|medium|low|potato     (default auto: lowers itself if slow)
    --image photo.jpg      make a 3D cartoon from a photo instead (--yaw 30 to turn it)
"""
import argparse
import base64
import math
import os
import sys
import threading
import time
import types
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

# Makes the Windows camera open much faster if the Media Foundation driver is used.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("Missing packages. Run:  python -m pip install -r requirements.txt\n"
             "(or on Windows just double-click run.bat)")

mp = mp_tasks = vision = None  # MediaPipe is imported lazily: it is slow to import


def load_mediapipe():
    global mp, mp_tasks, vision
    if mp is None:
        try:
            import mediapipe as _mp
            from mediapipe.tasks import python as _tasks
            from mediapipe.tasks.python import vision as _vision
        except ImportError:
            sys.exit("MediaPipe is missing. Run:  python -m pip install -r requirements.txt")
        mp, mp_tasks, vision = _mp, _tasks, _vision


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
_BASE = "https://storage.googleapis.com/mediapipe-models/"
_YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
MODELS = {
    "pose_full": ("pose_landmarker_full.task",
                  _BASE + "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
    "pose_lite": ("pose_landmarker_lite.task",
                  _BASE + "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
    "face": ("face_landmarker.task",
             _BASE + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"),
    "hand": ("hand_landmarker.task",
             _BASE + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "segment": ("selfie_multiclass_256x256.tflite",
                _BASE + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"),
    # YOLOX object detectors (Megvii, Apache-2.0): big = most accurate, nano = fastest.
    "yolox_s": ("yolox_s.onnx", _YOLOX + "yolox_s.onnx"),
    "yolox_tiny": ("yolox_tiny.onnx", _YOLOX + "yolox_tiny.onnx"),
    "yolox_nano": ("yolox_nano.onnx", _YOLOX + "yolox_nano.onnx"),
}

# Quality levels. "auto" starts at High and steps down while the frame rate is too low.
LEVELS = [
    dict(name="High", size=480, ss=2, pose="pose_full", hand_every=1, obj="yolox_s", obj_every=3, seg_every=3),
    dict(name="Medium", size=480, ss=1, pose="pose_full", hand_every=1, obj="yolox_tiny", obj_every=4, seg_every=4),
    dict(name="Low", size=360, ss=1, pose="pose_lite", hand_every=1, obj="yolox_nano", obj_every=5, seg_every=6),
    dict(name="Potato", size=270, ss=1, pose="pose_lite", hand_every=2, obj="yolox_nano", obj_every=8, seg_every=8),
]
TARGET_FPS = 18

# Colors are BGR (OpenCV order).
THEMES = [
    dict(name="You (real colors)", auto=True, bg1=(70, 45, 35), bg2=(150, 115, 75),
         skin=(150, 180, 225), hair=(40, 45, 60), shirt=(160, 110, 60), pants=(90, 60, 40),
         shoes=(45, 45, 50), lips=(110, 110, 200), eye=(40, 80, 120), line=(28, 22, 22)),
    dict(name="Classic", bg1=(70, 45, 35), bg2=(150, 115, 75), skin=(165, 195, 240),
         hair=(40, 50, 80), shirt=(60, 120, 230), pants=(110, 70, 40), shoes=(40, 40, 40),
         lips=(100, 100, 210), eye=(140, 90, 40), line=(28, 22, 22)),
    dict(name="Alien", bg1=(30, 10, 30), bg2=(100, 40, 90), skin=(120, 215, 120),
         hair=(60, 140, 40), shirt=(200, 80, 160), pants=(80, 40, 90), shoes=(30, 30, 30),
         lips=(60, 120, 60), eye=(30, 200, 240), line=(20, 30, 20)),
    dict(name="Robot", bg1=(40, 40, 40), bg2=(100, 100, 100), skin=(200, 200, 210),
         hair=(120, 120, 130), shirt=(60, 160, 220), pants=(90, 90, 100), shoes=(50, 50, 60),
         lips=(80, 80, 90), eye=(255, 200, 0), line=(20, 20, 20)),
    dict(name="Sunset", bg1=(80, 60, 150), bg2=(120, 170, 255), skin=(150, 180, 230),
         hair=(30, 30, 30), shirt=(90, 60, 200), pants=(70, 50, 50), shoes=(30, 30, 30),
         lips=(80, 70, 200), eye=(60, 120, 60), line=(40, 20, 30)),
]

# Pose landmark indices.
NOSE, L_EYE, R_EYE = 0, 2, 5
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN, L_FT, R_FT = 23, 24, 25, 26, 27, 28, 31, 32

# Face mesh landmark indices.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
EYES = [  # contour starts at the outer corner; the first 9 points are the upper lid
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
]
IRISES = (468, 473)  # centers; +1 is a point on the iris edge
LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95]
CHEEKS = (50, 280)
SKIN_SPOTS = [205, 425, 36, 266, 199, 117, 346]
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]

# MediaPipe's canonical face mesh triangles, plus a region label per triangle:
# 0 skin, 1 upper lip, 2 lower lip, 3 eyebrow, 4 hole (eye/mouth opening), 5 hair fringe.
_TRIS = (
    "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"
    "M9tugyJ8EWqv/wN+Jt5R"
)
_LABELS = (
    "eNrNktsOgDAIQzfE//9lIVljrXjLXjwvBAJrx+aetKAHHJM1yKg9oA+aYEF7QHtscDcDP1/RuSVgXc5ngP9qT+f67gkeMA+/"
    "yKtdVfUrXb0za3AP3vkt2q95np21GQ0jjmebVX/v77iwAdWJAg0="
)
FACE_TRIS_ALL = np.frombuffer(zlib.decompress(base64.b64decode(_TRIS)), "<u2").reshape(-1, 3).astype(np.int32)
FACE_LABELS_ALL = np.frombuffer(zlib.decompress(base64.b64decode(_LABELS)), np.uint8)
FACE_TRIS = FACE_TRIS_ALL[FACE_LABELS_ALL != 4]
FACE_LABELS = FACE_LABELS_ALL[FACE_LABELS_ALL != 4]

AA = cv2.LINE_AA
LIGHT2 = np.array([-0.55, -0.85]) / np.linalg.norm([-0.55, -0.85])  # 2D light: from upper-left
LIGHT3 = np.array([-0.45, -0.6, -0.66]) / np.linalg.norm([-0.45, -0.6, -0.66])  # toward the light


# ====================================================================== setup

def ensure_model(key):
    name, url = MODELS[key]
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"Downloading {name} (first run only)...")
        try:
            urllib.request.urlretrieve(url, path + ".part")
        except Exception as e:
            sys.exit(f"Could not download {name}: {e}\nCheck your internet connection and try again.")
        os.replace(path + ".part", path)
    return path


class Trackers:
    """The MediaPipe models. Pose models are created on first use (full / lite)."""

    def __init__(self, video=True):
        load_mediapipe()
        self.mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self.poses = {}
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=self._base("face"), running_mode=self.mode, num_faces=1))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=self._base("hand"), running_mode=self.mode, num_hands=2))
        # Which pixels are hair, skin and clothes (for your real hair shape and colors).
        self.segment = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=self._base("segment"), running_mode=self.mode,
            output_category_mask=True, output_confidence_masks=False))
        # Everyday things around you (YOLOX, loaded per quality level).
        self.detectors = {}
        self._loading = set()

    @staticmethod
    def _base(key):
        return mp_tasks.BaseOptions(model_asset_path=ensure_model(key))

    def pose(self, name):
        if name not in self.poses:
            self.poses[name] = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=self._base(name), running_mode=self.mode, num_poses=1))
        return self.poses[name]

    def detector(self, name, wait=False):
        """The object detector for a quality level. A new one is downloaded and
        loaded in the background; meanwhile the one already loaded is used."""
        if name in self.detectors:
            return self.detectors[name]
        if wait:
            self.detectors[name] = YoloX(ensure_model(name))
            return self.detectors[name]
        if name not in self._loading:
            self._loading.add(name)

            def load():
                try:
                    self.detectors[name] = YoloX(ensure_model(name))
                except BaseException as e:  # keep running with the old detector
                    print("Could not load", name, e)
            threading.Thread(target=load, daemon=True).start()
        return next(iter(self.detectors.values()), None)

    def close(self):
        for t in [self.face, self.hand, self.segment, *self.poses.values()]:
            t.close()


# ====================================================================== small helpers

def i32(p):
    return np.round(np.asarray(p)).astype(np.int32)


def ip(p):
    return int(round(p[0])), int(round(p[1]))


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def lerp(a, b, t):
    return a + (b - a) * t


def shade(c, f=0.72):
    return tuple(int(v * f) for v in c)


def tint(c, f=0.35):
    return tuple(int(v + (255 - v) * f) for v in c)


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def capsule(a, b, r1, r2, n=10):
    """2D tapered limb with round ends, as a polygon."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    th = math.atan2(d[1], d[0])
    t1 = np.linspace(th - math.pi / 2, th + math.pi / 2, n)
    t2 = np.linspace(th + math.pi / 2, th + 3 * math.pi / 2, n)
    return np.vstack([b + r2 * np.stack([np.cos(t1), np.sin(t1)], 1),
                      a + r1 * np.stack([np.cos(t2), np.sin(t2)], 1)])


def clipped(img, poly, fn, pad=2):
    """Run fn(roi, offset) and keep only what it paints inside poly."""
    p = i32(poly)
    x, y, w, h = cv2.boundingRect(p)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [p - [x0, y0]], 255)
    tmp = roi.copy()
    fn(tmp, np.array([x0, y0], float))
    cv2.copyTo(tmp, mask, roi)


def soft_dot(img, c, r, color, alpha):
    """Soft translucent spot (blush, shine). Only paints on already drawn pixels."""
    r = max(1, int(r))
    x, y = ip(c)
    pad = r * 2
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + pad, W), min(y + pad, H)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    m = np.zeros(roi.shape[:2], np.float32)
    cv2.circle(m, (x - x0, y - y0), r, 1.0, -1, AA)
    m = cv2.GaussianBlur(m, (0, 0), r * 0.45 + 0.5) * alpha * (cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) > 0)
    m = m[..., None]
    roi[:] = (roi * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)


def render_parts(img, parts, line, bw, shift):
    """Cel-shaded 2D shapes: list of (poly, color, highlight) where highlight is
    (a, b, r1, r2) for a capsule highlight stroke, or None. Outlines go first so
    joined parts look like one piece."""
    bw = max(1, int(round(bw)))
    for poly, _, _ in parts:
        cv2.polylines(img, [i32(poly)], True, line, bw * 2, AA)
    for poly, color, hl in parts:
        cv2.fillPoly(img, [i32(poly)], shade(color), AA)
        clipped(img, poly, lambda t, o, poly=poly, color=color:
                cv2.fillPoly(t, [i32(poly + shift - o)], color, AA))
        if hl is not None:
            a, b, r1, r2 = hl
            d = unit(b - a)
            n = np.array([-d[1], d[0]])
            if n @ LIGHT2 < 0:
                n = -n
            if np.linalg.norm(b - a) > (r1 + r2):
                p0, p1 = lerp(a, b, 0.15) + n * r1 * 0.45, lerp(a, b, 0.85) + n * r2 * 0.45
                hl_col = mix(color, (255, 255, 255), 0.3 if sum(color) > 240 else 0.12)
                cv2.line(img, ip(p0), ip(p1), hl_col, max(1, int((r1 + r2) * 0.09)), AA)


def limb_part(a, b, r1, r2, color):
    return (capsule(a, b, r1, r2), color, (np.asarray(a, float), np.asarray(b, float), r1, r2))


# ====================================================================== tracking quality

class OneEuro:
    """One Euro filter: smooths jitter when you hold still, but follows quickly
    when you move (much less lag than plain smoothing)."""

    def __init__(self, min_cutoff=1.3, beta=0.05, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None or self.x.shape != x.shape:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x
        dt = t - self.t
        if dt <= 0:
            return self.x
        dx = (x - self.x) / dt
        ad = self._alpha(dt, self.dc)
        self.dx = ad * dx + (1 - ad) * self.dx
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True)
        a = self._alpha(dt, self.mc + self.beta * speed)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


# ====================================================================== 3D view

class View:
    def __init__(self):
        self.yaw = self.pitch = 0.0
        self.spin = False

    def reset(self):
        self.yaw = self.pitch = 0.0
        self.spin = False

    def matrix(self):
        cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return rx @ ry


class Projector:
    """World (image-aligned pixels, z = depth away from the camera) -> rotated
    view space -> screen pixels (with mild perspective)."""

    def __init__(self, R, pivot, width, ss):
        self.R, self.pivot, self.ss = R, pivot, ss
        self.f = width * 3.0

    def view(self, P):
        return (np.asarray(P, float) - self.pivot) @ self.R.T

    def screen(self, V):
        z = np.maximum(self.f + V[..., 2], self.f * 0.2)
        s = self.f / z
        xy = (self.pivot[:2] + V[..., :2] * s[..., None]) * self.ss
        return xy, s * self.ss

    def __call__(self, P):
        V = self.view(P)
        xy, s = self.screen(V)
        return V, xy, s


def draw_mesh(img, V, XY, tris, cols, ref, cull=True, outline=None):
    """Toon-shaded triangle mesh, painter-sorted. V: view-space verts, XY: screen
    verts, cols: (N,3) base color per triangle, ref: a point inside the shape."""
    A, B, C = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    n = np.cross(B - A, C - A)
    cen = (A + B + C) / 3
    flip = np.einsum("ij,ij->i", n, cen - ref) < 0
    n[flip] *= -1
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    order = np.argsort(-cen[:, 2])
    if cull:
        order = order[n[order, 2] < 0.12]
    # Smooth shading: average the normals at each corner, so the surface looks
    # soft instead of faceted.
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, tris[:, k], n)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    lam = (vn @ LIGHT3)[tris].mean(1)
    cols = np.asarray(cols, np.float32)
    # 14 soft shading steps (smooth, but still a cartoon).
    band = np.round((1 - np.clip((lam + 0.25) / 1.15, 0, 1)) * 13)
    g = (1.12 - 0.44 * band / 13)[:, None]
    lit = np.where(g > 1, cols + (255 - cols) * (g - 1), cols * g)
    lit = lit.astype(np.int32).tolist()
    pts = np.round(XY[tris] * 4).astype(np.int32)  # 2 bits of sub-pixel precision
    if outline is not None:  # a line around exactly the triangles we can see
        line, bw = outline
        vis = [pts[i] for i in order]
        cv2.polylines(img, vis, True, line, max(2, int(round(bw * 2))), AA, 2)
        cv2.fillPoly(img, vis, line, cv2.LINE_8, 2)
    for i in order:
        cv2.fillConvexPoly(img, pts[i], lit[i], cv2.LINE_8, 2)
    return order


def outline_hull(img, XY, line, bw):
    if len(XY) >= 3:
        hull = cv2.convexHull(i32(XY).reshape(-1, 1, 2))
        cv2.polylines(img, [hull], True, line, max(2, int(round(bw * 2))), AA)


def _sphere(nlat=10, nlon=18):
    verts = [(0, 1, 0)]
    for i in range(1, nlat):
        th = math.pi * i / nlat
        for j in range(nlon):
            ph = 2 * math.pi * j / nlon
            verts.append((math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)))
    verts.append((0, -1, 0))
    tris = []
    for j in range(nlon):
        tris.append((0, 1 + j, 1 + (j + 1) % nlon))
    for i in range(nlat - 2):
        for j in range(nlon):
            a, b = 1 + i * nlon + j, 1 + i * nlon + (j + 1) % nlon
            c, d = a + nlon, b + nlon
            tris += [(a, c, b), (b, c, d)]
    last = len(verts) - 1
    base = 1 + (nlat - 2) * nlon
    for j in range(nlon):
        tris.append((last, base + (j + 1) % nlon, base + j))
    return np.array(verts, float), np.array(tris, np.int32)


SPHERE_V, SPHERE_T = _sphere()
_rng = np.random.default_rng(3)
_sc = SPHERE_V[SPHERE_T].mean(1)
SKULL_HAIR = (_sc[:, 1] > -0.05) | ((_sc[:, 2] < -0.1) & (_sc[:, 1] > -0.6))
SKULL_HAIR_LONG = (_sc[:, 1] > -0.05) | ((_sc[:, 2] < 0.2) & (_sc[:, 1] > -0.85))  # hair covers the back
_vh = (SPHERE_V[:, 1] > -0.05) | ((SPHERE_V[:, 2] < -0.1) & (SPHERE_V[:, 1] > -0.6))
SKULL_BUMPS = 1 + _vh * _rng.uniform(0.0, 0.08, len(SPHERE_V))  # lumpy hair


# ====================================================================== background

_BG_CACHE = {}


def background(h, w, th):
    key = (h, w, th["bg1"], th["bg2"])
    if key in _BG_CACHE:
        return _BG_CACHE[key]
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    bg = np.array(th["bg1"], np.float32) * (1 - t) + np.array(th["bg2"], np.float32) * t
    bg = np.repeat(bg, w, axis=1)
    rng = np.random.default_rng(7)
    glow = np.zeros((h, w), np.float32)
    for _ in range(22):
        cv2.circle(glow, (int(rng.uniform(0, w)), int(rng.uniform(0, h * 0.8))),
                   int(rng.uniform(0.02, 0.07) * w), float(rng.uniform(0.15, 0.4)), -1, AA)
    glow = cv2.GaussianBlur(glow, (0, 0), w * 0.01)[..., None]
    bg = bg + (255 - bg) * glow * 0.3
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 1 - 0.55 * (((xx / w - 0.5) ** 2) + ((yy / h - 0.5) ** 2))
    bg = (bg * v[..., None]).clip(0, 255)
    _BG_CACHE[key] = bg
    return bg


# ====================================================================== the 3D avatar

# ====================================================================== objects around you

# Shorter names for the label tags.
NICE_NAMES = {"cell phone": "phone", "tv": "TV", "dining table": "table", "potted plant": "plant",
              "sports ball": "ball", "wine glass": "glass", "hair drier": "hair dryer", "couch": "sofa"}
# How each kind of thing is drawn in 3D: a thin slab, a can shape, a ball, or a box.
SLABS = {"cell phone", "remote", "book", "laptop", "keyboard", "tv", "scissors", "frisbee", "skateboard",
         "surfboard", "snowboard", "pizza", "sandwich", "suitcase", "microwave", "refrigerator"}
# Long thin things lie along one diagonal of their box: drawn as a tapered stick.
STICKS = {"baseball bat", "knife", "fork", "spoon", "toothbrush", "skis", "tennis racket", "hair drier"}
CANS = {"cup", "bottle", "wine glass", "vase", "bowl", "cake", "hot dog", "banana", "carrot"}
BALLS = {"sports ball", "apple", "orange", "donut", "mouse", "clock", "teddy bear", "baseball glove"}
SCREENS = {"cell phone", "laptop", "tv"}  # these get a glowing screen on the front
# Big furniture is easy to imagine in shadows: only show it when the detector is sure.
SURE_ONLY = {"dining table", "bed", "couch", "chair", "bench", "toilet", "refrigerator", "oven", "sink",
             "car", "truck", "bus", "train", "airplane", "boat", "horse", "cow", "elephant", "bear", "zebra",
             "giraffe", "sheep"}


COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]
IGNORE = {"person", "tie"}  # you, and what you wear


class YoloX:
    """YOLOX object detector (github.com/Megvii-BaseDetection/YOLOX, Apache-2.0)
    run with OpenCV's built-in neural network module: no extra installs."""

    def __init__(self, path, size=416):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.size = size
        g, st = [], []
        for stride in (8, 16, 32):
            n = size // stride
            yv, xv = np.mgrid[:n, :n]
            g.append(np.stack([xv, yv], 2).reshape(-1, 2))
            st.append(np.full((n * n, 1), stride))
        self.grid, self.stride = np.concatenate(g).astype(np.float32), np.concatenate(st).astype(np.float32)

    def detect(self, bgr, conf=0.35, nms=0.45):
        h, w = bgr.shape[:2]
        S = self.size
        r = min(S / h, S / w)
        img = np.full((S, S, 3), 114, np.uint8)  # letterbox, as YOLOX was trained
        img[:int(h * r), :int(w * r)] = cv2.resize(bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(cv2.dnn.blobFromImage(img, 1.0, (S, S), swapRB=False))
        out = self.net.forward()[0]
        xy = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(np.clip(out[:, 2:4], -10, 10)) * self.stride
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        m = best > conf * 0.8
        if not m.any():
            return []
        boxes = (np.c_[xy[m] - wh[m] / 2, wh[m]] / r).astype(np.float64)
        keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best[m].astype(float).tolist(), cls[m].tolist(), conf, nms)
        res = []
        for i in np.array(keep, int).flatten():
            name = COCO[int(cls[m][i])]
            if name not in IGNORE:
                res.append((name, float(best[m][i]), boxes[i]))
        return res


class ObjectTracker:
    """Keeps each detected thing steady between detections (the detector runs
    every few frames) and hides one-frame false alarms."""

    def __init__(self):
        self.tracks = []

    def reset(self):
        self.tracks = []

    def update(self, dets, frame, t):
        """dets: [(name, score, [x, y, w, h]), ...] from YoloX.detect."""
        for tr in self.tracks:
            tr["matched"] = False
        for name, score, box in sorted(dets, key=lambda d: -d[1]):
            if name in SURE_ONLY and score < 0.55:
                continue
            best = None
            for tr in self.tracks:
                if tr["name"] == name and not tr["matched"]:
                    iou = box_iou(tr["box"], box)
                    if iou > 0.1 and (best is None or iou > best[0]):
                        best = (iou, tr)
            if best:
                tr = best[1]
                tr["box"] = tr["box"] * 0.35 + box * 0.65
                tr["score"] = tr["score"] * 0.5 + score * 0.5
                tr["hits"] += 1
            else:
                tr = dict(name=name, score=score, box=box, hits=1, color=None, off=None, hand=None)
                self.tracks.append(tr)
            tr.update(matched=True, seen=t, fresh=True)
            x, y, w, h = tr["box"]
            if name in STICKS:
                tr["diag"] = stick_direction(frame, tr["box"])
                d = tr["diag"]
                tt = np.linspace(0.2, 0.8, 25)  # color from along the stick, not the grass behind it
                xs = np.clip((x + w * (tt if d >= 0 else 1 - tt)).astype(int), 0, frame.shape[1] - 1)
                ys = np.clip((y + h * tt).astype(int), 0, frame.shape[0] - 1)
                patch = frame[ys, xs]
            else:
                # The thing's real color, from the middle of its box.
                patch = frame[int(y + h * 0.3):int(y + h * 0.7), int(x + w * 0.3):int(x + w * 0.7)]
            if patch.size:
                c = Avatar._cartoonize(np.median(patch.reshape(-1, 3), axis=0), 1.2, 45, 235)
                tr["color"] = c if tr["color"] is None else tr["color"] + 0.3 * (c - tr["color"])
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] < 0.8]

    def visible(self):
        return [tr for tr in self.tracks if tr["hits"] >= 2 or tr["score"] > 0.6]


def stick_direction(frame, box):
    """Which way a stick lies in its box: +1 = top-left to bottom-right,
    -1 = bottom-left to top-right, 0 = flat/upright. Uses the image edges."""
    x, y, w, h = [int(round(v)) for v in box]
    if w > h * 3.5 or h > w * 3.5:
        return 0
    crop = frame[max(y, 0):y + h, max(x, 0):x + w]
    if crop.size < 30:
        return 1
    e = cv2.Canny(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 60, 160)
    ys, xs = np.nonzero(e)
    if len(xs) < 10:
        return 1
    cov = np.mean((xs - xs.mean()) * (ys - ys.mean()))
    return 1 if cov >= 0 else -1


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def _box_mesh(c, w, h, d):
    o = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * [w / 2, h / 2, d / 2]
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return c + o, np.array([t for a, b, cc, dd in q for t in ((a, b, cc), (a, cc, dd))], np.int32)


def _can_mesh(c, w, h, d, n=18):
    tt = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(tt) * w / 2, np.zeros(n), np.sin(tt) * d / 2], 1)
    V = np.vstack([ring + [0, -h / 2, 0], ring + [0, h / 2, 0], [[0, -h / 2, 0], [0, h / 2, 0]]]) + c
    T = []
    for j in range(n):
        k = (j + 1) % n
        T += [(j, k, n + k), (j, n + k, n + j), (2 * n, k, j), (2 * n + 1, n + j, n + k)]
    return V, np.array(T, np.int32)


# ====================================================================== your real hair

HAIR, FACE_SKIN, BODY_SKIN, CLOTHES = 1, 3, 2, 4  # classes of the selfie segmentation model


class HairShape:
    """Your real hair outline, measured from the hair mask every few frames.
    It is kept in "face units" (0 = middle of the face, 1 = one face width,
    v grows downward), so the hair moves with your head between measurements.
    For every row it stores the left lock [L, a] and the right lock [b, R]."""

    V0, V1, NB = -1.4, 6.0, 74

    def __init__(self):
        self.rows = np.linspace(self.V0, self.V1, self.NB)
        self.reset()

    def reset(self):
        self.ext = np.full((self.NB, 4), np.nan)
        self.pres = np.zeros((self.NB, 2))
        self.top = self.bottom = None
        self.area = 0.0
        self.length = ""
        self.seen = False

    @staticmethod
    def frame2d(F2):
        o = F2[FACE_OVAL].mean(0)
        xh = unit(F2[263] - F2[33])
        yh = np.array([-xh[1], xh[0]])
        if yh @ (F2[152] - F2[10]) < 0:
            yh = -yh
        return o, xh, yh, max(np.linalg.norm(F2[454] - F2[234]), 1.0)

    def update(self, mask, F2, shoulders2):
        """mask: category per pixel (frame size). F2: face landmarks in pixels."""
        h, w = mask.shape
        k = min(1.0, 200.0 / w)  # measure on a small copy: plenty, and fast
        small = cv2.resize((mask == HAIR).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        o, xh, yh, fw = self.frame2d(F2 * k)
        # Keep only hair connected to your head (not a brown sofa behind you).
        n, lab, st, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
        x0, y0 = (F2[:, :2].min(0) * k) - fw * 0.9
        x1, y1 = (F2[:, :2].max(0) * k) + fw * 0.9
        keep = np.zeros(n, bool)
        for i in range(1, n):
            bx, by, bw_, bh, area = st[i]
            if area > fw * fw * 0.01 and bx < x1 and bx + bw_ > x0 and by < y1 and by + bh > y0:
                keep[i] = True
        ys, xs = np.nonzero(keep[lab])
        self.area = 0.9 * self.area + 0.1 * (len(xs) / (fw * fw))
        sh_v = None
        if shoulders2 is not None:
            sh_v = (shoulders2.mean(0) * k - o) @ yh / fw
        chin_v = (F2[152] * k - o) @ yh / fw
        if len(xs) < 4:
            self.pres *= 0.6
            self._describe(chin_v, sh_v, False)
            return
        pts = np.stack([xs, ys], 1) - o
        u, v = pts @ xh / fw, pts @ yh / fw
        idx = np.clip(((v - self.V0) / (self.V1 - self.V0) * (self.NB - 1)).round().astype(int), 0, self.NB - 1)
        new = np.full((self.NB, 4), np.nan)
        got = np.zeros((self.NB, 2))
        for side, m in ((0, u < 0), (1, u >= 0)):
            if not m.any():
                continue
            cnt = np.bincount(idx[m], minlength=self.NB)
            lo = np.full(self.NB, np.inf)
            hi = np.full(self.NB, -np.inf)
            np.minimum.at(lo, idx[m], u[m])
            np.maximum.at(hi, idx[m], u[m])
            ok = cnt >= 2
            got[ok, side] = 1
            new[ok, side * 2] = lo[ok]
            new[ok, side * 2 + 1] = hi[ok]
        old = self.ext
        both = ~np.isnan(old) & ~np.isnan(new)
        self.ext = np.where(both, old * 0.45 + new * 0.55, np.where(np.isnan(new), old, new))
        self.pres = self.pres * 0.5 + got * 0.5
        top = v.min()
        self.top = top if self.top is None else self.top * 0.6 + top * 0.4
        bottom_px = ys.max() >= small.shape[0] - 2  # hair runs out of the picture
        self._describe(chin_v, sh_v, bottom_px)
        self.seen = True

    def _describe(self, chin_v, sh_v, cut_off):
        rows = self.rows[(self.pres > 0.5).any(1)]
        if self.area < 0.12 or not len(rows):
            self.length, self.bottom = "very short / bald", None
            return
        b = rows.max()
        self.bottom = b if self.bottom is None else self.bottom * 0.6 + b * 0.4
        b = self.bottom
        sh = sh_v if sh_v is not None else chin_v + 0.9
        if b < chin_v - 0.45:
            self.length = "short"
        elif b < chin_v + 0.15:
            self.length = "ear to chin length"
        elif b < sh + 0.15:
            self.length = "neck to shoulder length"
        elif b < sh + 1.4:
            self.length = "long (past the shoulders)"
        else:
            self.length = "very long"
        if cut_off and b > sh:
            self.length += ", goes out of view"

    def side(self, i, row_ok):
        """Rows (indices) of one side's lock: a single run going down from the eyes."""
        run = []
        for r in row_ok:
            if self.pres[r, i] > 0.5 and not np.isnan(self.ext[r, i * 2]):
                if run and r - run[-1] > 2:
                    break
                run.append(r)
            elif run and r - run[-1] > 2:
                break
        return run


class Avatar:
    def __init__(self, ss=2):
        self.ss = ss
        self.filters = {}
        self.shown = None  # pose landmark visibility with hysteresis
        self.auto = {}
        self.seg_has = set()
        self.hair = HairShape()

    def reset(self, ss=None):
        self.filters.clear()
        self.shown = None
        if ss is not None:
            self.ss = ss

    def smooth(self, key, pts, t, **kw):
        f = self.filters.get(key)
        if f is None:
            f = self.filters[key] = OneEuro(**kw)
        return f(pts, t)

    # ---------------------------------------------------------- real colors
    @staticmethod
    def _sample(frame, pt, r):
        h, w = frame.shape[:2]
        x, y, r = int(pt[0]), int(pt[1]), max(2, int(r))
        patch = frame[max(y - r, 0):min(y + r, h), max(x - r, 0):min(x + r, w)]
        if patch.size == 0:
            return None
        return np.median(patch.reshape(-1, 3), axis=0)

    @staticmethod
    def _cartoonize(bgr, sat=1.25, vmin=35, vmax=245):
        hsv = cv2.cvtColor(np.uint8([[np.clip(bgr, 0, 255)]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
        hsv[1] = min(255, hsv[1] * sat)
        hsv[2] = min(vmax, max(vmin, hsv[2]))
        return np.array(cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0], float)

    def _update_color(self, key, bgr, **kw):
        if bgr is None:
            return
        c = self._cartoonize(bgr, **kw)
        prev = self.auto.get(key)
        self.auto[key] = c if prev is None else prev + 0.15 * (c - prev)

    def update_colors(self, frame, F2, P2, shown):
        if F2 is not None and not {"skin", "hair"} <= self.seg_has:
            c = F2[FACE_OVAL].mean(0)
            fw = np.linalg.norm(F2[454] - F2[234])
            skins = [s for s in (self._sample(frame, F2[i], fw * 0.03) for i in SKIN_SPOTS) if s is not None]
            if skins:  # skip the brightest spots (lighting highlights)
                skins = np.array(sorted(skins, key=lambda v: v.sum())[:max(1, len(skins) * 2 // 3)])
                self._update_color("skin", skins.mean(0) * 0.92, sat=1.1, vmin=50)
            self._update_color("hair", self._sample(frame, F2[10] + (F2[10] - c) * 0.32, fw * 0.05), vmin=30)
        if P2 is not None and shown[L_SH] and shown[R_SH]:
            sw = np.linalg.norm(P2[L_SH] - P2[R_SH])
            mid = (P2[L_SH] + P2[R_SH]) / 2
            down = np.array([0, 1.0])
            if shown[L_HIP] and shown[R_HIP]:
                hip = (P2[L_HIP] + P2[R_HIP]) / 2
                down = unit(hip - mid)
                self._update_color("pants", self._sample(frame, hip + down * sw * 0.25, sw * 0.08))
            if "shirt" not in self.seg_has:
                self._update_color("shirt", self._sample(frame, mid + down * sw * 0.4 + (P2[L_SH] - mid) * 0.4,
                                                         sw * 0.08))

    def seg_colors(self, frame, mask):
        """Exact colors: the median of every pixel the model marked as hair, face
        skin or clothes (the edges are skipped)."""
        for key, cls, kw in (("hair", HAIR, dict(vmin=30)), ("skin", FACE_SKIN, dict(sat=1.1, vmin=50)),
                             ("shirt", CLOTHES, {})):
            m = cv2.erode((mask == cls).astype(np.uint8), np.ones((5, 5), np.uint8))
            px = frame[m > 0]
            if len(px) > 60:
                if key == "skin":  # skip shiny spots
                    lum = px.sum(1)
                    px = px[lum <= np.percentile(lum, 70)]
                self._update_color(key, np.median(px, axis=0), **kw)
                self.seg_has.add(key)

    def colors(self, th):
        col = dict(th)
        if th.get("auto"):
            for k, v in self.auto.items():
                col[k] = tuple(int(x) for x in v)
            col["lips"] = shade(mix(col["skin"], (90, 80, 200), 0.45), 0.88)
        return col

    # ---------------------------------------------------------- tracking -> 3D points
    def build(self, frame, pr, fr, hr, t):
        """Turns MediaPipe results into smoothed 3D points (image-aligned pixels;
        z = depth, bigger = farther from the camera)."""
        h, w = frame.shape[:2]
        out = types.SimpleNamespace(P=None, F=None, hands={}, shown=None, F2=None, P2=None)

        if pr.pose_landmarks:
            lms = pr.pose_landmarks[0]
            P = np.array([[l.x * w, l.y * h, l.z * w] for l in lms])
            vis = np.array([l.visibility if l.visibility is not None else 1.0 for l in lms])
            if getattr(pr, "pose_world_landmarks", None):
                # Metric depth from the world landmarks, scaled to pixels.
                Wl = np.array([[l.x, l.y, l.z] for l in pr.pose_world_landmarks[0]])
                m = np.linalg.norm(Wl[L_SH, :2] - Wl[R_SH, :2])
                px = np.linalg.norm(P[L_SH, :2] - P[R_SH, :2])
                k = px / m if m > 0.05 else w
                P[:, 2] = Wl[:, 2] * k
            # Visibility with hysteresis: no flicker for half-hidden parts.
            if self.shown is None:
                self.shown = vis > 0.5
            else:
                self.shown = np.where(self.shown, vis > 0.3, vis > 0.6)
            out.P = self.smooth("pose", P, t)
            out.shown = self.shown.copy()
            # Keep depth sane relative to the shoulders.
            sw = np.linalg.norm(out.P[L_SH, :2] - out.P[R_SH, :2]) + 1
            zc = (out.P[L_SH, 2] + out.P[R_SH, 2]) / 2
            out.P[:, 2] = zc + np.clip(out.P[:, 2] - zc, -1.6 * sw, 1.6 * sw)
            out.P2 = out.P[:, :2]
        else:
            self.filters.pop("pose", None)
            self.shown = None

        if fr.face_landmarks:
            F = np.array([[l.x * w, l.y * h, l.z * w] for l in fr.face_landmarks[0]])
            if out.P is not None and out.shown[NOSE]:
                F[:, 2] += out.P[NOSE, 2] - F[4, 2]
            out.F = self.smooth("face", F, t, min_cutoff=1.6, beta=0.08)
            out.F2 = out.F[:, :2]
        else:
            self.filters.pop("face", None)

        seen = set()
        for i, lms in enumerate(hr.hand_landmarks):
            k = hr.handedness[i][0].category_name if hr.handedness else str(i)
            if k in seen:
                k += str(i)
            seen.add(k)
            H = np.array([[l.x * w, l.y * h, l.z * w] for l in lms])
            # Attach the hand's depth to the matching pose wrist.
            zoff = None
            if out.P is not None:
                best = None
                for wr in (L_WR, R_WR):
                    d = np.linalg.norm(out.P[wr, :2] - H[0, :2])
                    if best is None or d < best[0]:
                        best = (d, wr)
                sw = np.linalg.norm(out.P[L_SH, :2] - out.P[R_SH, :2])
                if best[0] < max(sw, 40) * 0.8:
                    zoff = out.P[best[1], 2]
            if zoff is None and out.F is not None:
                # A hand overlapping the face in a close-up is in front of it.
                fx0, fy0 = out.F[:, :2].min(0)
                fx1, fy1 = out.F[:, :2].max(0)
                over = (fx0 < H[:, 0].mean() < fx1) and (fy0 < H[:, 1].mean() < fy1)
                fwid = fx1 - fx0
                zoff = out.F[4, 2] - (fwid * 0.4 if over else -fwid * 0.2)
            H[:, 2] += zoff if zoff is not None else 0.0
            out.hands[k] = self.smooth("hand" + k, H, t, min_cutoff=1.6, beta=0.1)
        for k in [k for k in self.filters if k.startswith("hand") and k[4:] not in seen]:
            self.filters.pop(k)
        return out

    # ---------------------------------------------------------- one frame
    def render(self, frame, pr, fr, hr, th, view, t=0.0, objs=()):
        h, w = frame.shape[:2]
        S = self.ss
        B = self.build(frame, pr, fr, hr, t)
        if th.get("auto"):
            self.update_colors(frame, B.F2, B.P2, B.shown if B.shown is not None else np.zeros(33, bool))
        col = self.colors(th)
        bw = 1.8 * S

        # Body frame (real, or invented under the face for close-ups).
        P, shown = B.P, B.shown
        body = None
        if P is not None and shown[L_SH] and shown[R_SH]:
            body = (P[L_SH], P[R_SH], P, shown)
        elif B.F is not None:
            F = B.F
            fw = np.linalg.norm(F[454] - F[234])
            xh = unit(F[263] - F[33])
            dn = unit(F[152] - F[10])
            base = F[152] + dn * fw * 0.55 + np.array([0, 0, fw * 0.5])
            P = np.zeros((33, 3))
            shown = np.zeros(33, bool)
            P[L_SH], P[R_SH] = base + xh * fw * 1.1, base - xh * fw * 1.1
            shown[[L_SH, R_SH]] = True
            body = (P[L_SH], P[R_SH], P, shown)

        # Pivot for rotating: chest, or the face.
        if body is not None:
            pivot = (body[0] + body[1]) / 2
        elif B.F is not None:
            pivot = B.F[FACE_OVAL].mean(0)
        elif B.hands:
            pivot = next(iter(B.hands.values()))[0]
        else:
            pivot = np.array([w / 2, h / 2, 0.0])
        proj = Projector(view.matrix(), pivot.copy(), w, S)

        items = []  # (depth, draw function) - drawn far to near
        ground = None
        if body is not None:
            ground = self.body_items(items, proj, body, col, bw, B.F is not None or shown[NOSE])
        if B.F is not None:
            self.head_items(items, proj, B.F, body, col, bw)
        elif body is not None and shown[NOSE]:
            self.simple_head_items(items, proj, P, col, bw)
        for k, H in B.hands.items():
            self.hand_items(items, proj, H, col, bw)
        for tr in objs:
            self.object_items(items, proj, tr, B, body, col, bw)

        layer = np.zeros((h * S, w * S, 3), np.uint8)
        self._labels = []
        for _, fn in sorted(items, key=lambda it: -it[0]):
            fn(layer)
        for XY, label in self._labels:
            self.draw_label(layer, XY, label)

        bg = draw_floor(background(h, w, th), proj, B, body, w, h)
        out = composite(bg, layer, ground, proj, S)
        if not items:
            msg = "Step into view!"
            size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            cv2.putText(out, msg, ((w - size[0]) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (255, 255, 255), 3, AA)
        return out

    # ---------------------------------------------------------- things around you
    def object_items(self, items, proj, tr, B, body, col, bw):
        x, y, w, h = tr["box"]
        c = np.array([x + w / 2, y + h / 2, 0.0])
        # Size of you, and how far away you are, to place the thing in 3D.
        if body is not None:
            sw = np.linalg.norm(body[0][:2] - body[1][:2])
            zc = (body[0][2] + body[1][2]) / 2
        elif B.F is not None:
            sw = np.linalg.norm(B.F[454] - B.F[234]) * 2.2
            zc = B.F[4, 2] + sw * 0.25
        else:
            sw, zc = max(w, h) * 2, 0.0
        # Held in a hand? Then it moves with that hand, even between detections.
        held = None
        for k, H in B.hands.items():
            palm = H[[0, 5, 9, 13, 17]].mean(0)
            mx, my = w * 0.25 + 10, h * 0.25 + 10
            if x - mx < palm[0] < x + w + mx and y - my < palm[1] < y + h + my:
                d = np.linalg.norm(palm[:2] - c[:2])
                if held is None or d < held[0]:
                    held = (d, k, palm)
        if held:
            _, k, palm = held
            if tr["fresh"] or tr["hand"] != k or tr["off"] is None:
                tr["off"], tr["hand"] = c[:2] - palm[:2], k
            c[:2] = palm[:2] + tr["off"]
            c[2] = palm[2] - min(w, h) * 0.1
        else:
            tr["hand"] = None
            # It can only be seen over you if it is in front of you.
            over = False
            if B.F is not None:
                (fx0, fy0), (fx1, fy1) = B.F[:, :2].min(0), B.F[:, :2].max(0)
                over = fx0 < c[0] < fx1 and fy0 < c[1] < fy1
            if body is not None and not over:
                P, shown = body[2], body[3]
                ids = [i for i in (L_SH, R_SH, L_HIP, R_HIP, L_EL, R_EL) if shown[i]]
                pts = P[ids, :2]
                over = (pts[:, 0].min() < c[0] < pts[:, 0].max()) and c[1] > pts[:, 1].min()
            c[2] = zc - sw * 0.55 if over else zc + sw * 0.05
        tr["fresh"] = False

        name = tr["name"]
        if name in STICKS:
            self.stick_items(items, proj, tr, c, w, h, held, col, bw)
            return
        color = tr["color"] if tr["color"] is not None else np.array([150, 150, 160], float)
        if name in SLABS:
            V, T = _box_mesh(c, w, h, max(3.0, min(w, h) * 0.12))
        elif name in CANS:
            V, T = _can_mesh(c, w, h, w * 0.9)
        elif name in BALLS:
            r = (w + h) / 4
            V, T = SPHERE_V * [w / 2, h / 2, r] + c, SPHERE_T
        else:
            V, T = _box_mesh(c, w, h, min(w, h) * 0.6)
        line = col["line"]
        label = f"{NICE_NAMES.get(name, name)} {int(round(tr['score'] * 100))}%"

        def draw(img):
            Vv, XY, s = proj(V)
            outline_hull(img, XY, line, bw)
            draw_mesh(img, Vv, XY, T, np.repeat([color], len(T), 0), proj.view(c))
            if name in SCREENS:  # a glowing screen on the side facing the camera
                f = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * [w * 0.42, h * 0.42]
                d = max(3.0, min(w, h) * 0.12) / 2 + 0.5
                quad = np.c_[f + c[:2], np.full(4, c[2] - d)]
                Vq, XYq, _ = proj(quad)
                n = np.cross(Vq[1] - Vq[0], Vq[3] - Vq[0])
                if n[2] > 0:  # facing us
                    cv2.fillConvexPoly(img, i32(XYq), (150, 80, 30), AA)
                    glare = XYq[[0, 1, 3]].copy()
                    glare[1] = XYq[0] + (XYq[1] - XYq[0]) * 0.6
                    glare[2] = XYq[0] + (XYq[3] - XYq[0]) * 0.6
                    cv2.fillConvexPoly(img, i32(glare), (210, 150, 90), AA)
            self._labels.append((XY, label))
        items.append((proj.view(c)[2], draw))

    def stick_items(self, items, proj, tr, c, w, h, held, col, bw):
        d = tr.get("diag", 1)
        if d == 0:
            half = np.array([w / 2, 0, 0]) if w > h else np.array([0, h / 2, 0])
        else:
            half = np.array([w / 2 * d, h / 2, 0])
        a, b = c - half, c + half
        if held is not None and np.linalg.norm(held[2][:2] - b[:2]) < np.linalg.norm(held[2][:2] - a[:2]):
            a, b = b, a  # the handle is the end in your hand
        L = np.linalg.norm(b[:2] - a[:2])
        thick = tr["name"] == "baseball bat"
        r1, r2 = L * (0.025 if thick else 0.03), L * (0.06 if thick else 0.03)
        color = tuple(int(v) for v in (tr["color"] if tr["color"] is not None else (150, 150, 160)))
        label = f"{NICE_NAMES.get(tr['name'], tr['name'])} {int(round(tr['score'] * 100))}%"

        def draw(img):
            _, XY, s = proj(np.array([a, b]))
            render_parts(img, [limb_part(XY[0], XY[1], max(2, r1 * s[0]), max(2, r2 * s[1]), color)],
                         col["line"], bw, LIGHT2 * r2 * 0.3 * s[1])
            pad = np.array([[0, -r2 * s[1] * 1.2]])
            self._labels.append((np.vstack([XY, XY + pad]), label))
        items.append((proj.view(c)[2], draw))

    def draw_label(self, img, XY, label):
        """Name tag above a thing; drawn last so arms never cover it."""
        top = XY[:, 1].min()
        S = self.ss
        fs = 0.42 * S
        (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(S)))
        cx = XY[:, 0].mean()
        p0 = (int(cx - tw / 2 - 5 * S), int(top - th_ - 12 * S))
        p1 = (int(cx + tw / 2 + 5 * S), int(top - 4 * S))
        cv2.rectangle(img, p0, p1, (45, 40, 40), -1, AA)
        cv2.putText(img, label, (p0[0] + int(5 * S), p1[1] - int(4 * S)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (255, 255, 255), max(1, int(S)), AA)

    # ---------------------------------------------------------- body
    def body_items(self, items, proj, body, col, bw, has_head):
        ls, rs, P, shown = body
        line, skin, shirt, pants = col["line"], col["skin"], col["shirt"], col["pants"]
        sw = max(20.0, float(np.linalg.norm(ls[:2] - rs[:2])), float(np.linalg.norm(ls - rs)) * 0.8)
        xb = unit(ls - rs)
        hips_real = bool(shown[L_HIP] and shown[R_HIP])
        if hips_real:
            lh, rh = P[L_HIP], P[R_HIP]
        else:  # e.g. sitting at a desk: guess where the hips are
            dn = np.array([-xb[1], xb[0], 0.0])
            if dn[1] < 0:
                dn = -dn
            lh = ls + dn * sw * 1.5 - xb * sw * 0.12
            rh = rs + dn * sw * 1.5 + xb * sw * 0.12
        mid_sh, mid_hip = (ls + rs) / 2, (lh + rh) / 2
        ub = unit(mid_hip - mid_sh)
        zb = unit(np.cross(xb, ub))
        if zb[2] > 0:
            zb = -zb  # facing the camera
        L = np.linalg.norm(mid_hip - mid_sh)
        ar = sw * 0.11

        # --- torso: a 3D shirt/pants shape lofted through rings
        rings = [(-0.13, 0.2, 0.13, shirt), (-0.07, 0.4, 0.19, shirt), (0.02, 0.53, 0.23, shirt),
                 (0.12, 0.56, 0.25, shirt), (0.42, 0.50, 0.27, shirt),
                 (0.72, 0.43, 0.25, shirt), (0.79, 0.44, 0.25, shade(pants, 0.6)), (1.0, 0.47, 0.26, pants)]
        N = 14
        ang = np.linspace(0, 2 * np.pi, N, endpoint=False)
        verts, cols, tris = [], [], []
        for t, wd, dp, _ in rings:
            c = mid_sh + ub * L * t
            verts += list(c + np.outer(np.cos(ang), xb) * wd * sw + np.outer(np.sin(ang), zb) * dp * sw)
        top = len(verts)
        verts.append(mid_sh + ub * L * rings[0][0])
        bot = len(verts)
        verts.append(mid_sh + ub * L * rings[-1][0])
        for r in range(len(rings) - 1):
            for j in range(N):
                a, b = r * N + j, r * N + (j + 1) % N
                tris += [(a, a + N, b), (b, a + N, b + N)]
                cols += [rings[r + 1][3]] * 2
        for j in range(N):
            tris.append((top, j, (j + 1) % N))
            cols.append(shirt)
            base = (len(rings) - 1) * N
            tris.append((bot, base + (j + 1) % N, base + j))
            cols.append(pants)
        Vw = np.array(verts)
        tris = np.array(tris, np.int32)
        cols = np.array(cols, np.float32)
        center = (mid_sh + mid_hip) / 2

        def torso(img):
            V, XY, _ = proj(Vw)
            ref = proj.view(center)
            draw_mesh(img, V, XY, tris, cols, ref, outline=(line, bw))
        items.append((proj.view(center)[2], torso))

        # --- legs
        feet = []
        for hip, kn, an, ft in ((lh, L_KN, L_AN, L_FT), (rh, R_KN, R_AN, R_FT)):
            if not (hips_real and shown[kn]):
                continue
            pts = [hip, P[kn]] + ([P[an]] if shown[an] else [])
            toe = None
            if shown[an]:
                toe = P[ft] if shown[ft] else P[an] + np.array([0, sw * 0.2, -sw * 0.1])
                toe = toe + (toe - P[an]) * 0.25
                feet += [P[an], toe]

            def leg(img, pts=pts, toe=toe):
                V, XY, s = proj(np.array(pts))
                parts = [limb_part(XY[0], XY[1], sw * 0.17 * s[0], sw * 0.14 * s[1], pants)]
                if len(pts) > 2:
                    parts.append(limb_part(XY[1], XY[2], sw * 0.14 * s[1], sw * 0.105 * s[2], pants))
                render_parts(img, parts, line, bw, LIGHT2 * sw * 0.05 * s[0])
                if toe is not None:
                    Vt, XYt, st = proj(np.array([pts[2], toe]))
                    shoe = capsule(XYt[0], XYt[1], sw * 0.11 * st[0], sw * 0.085 * st[1])
                    render_parts(img, [(shoe, col["shoes"], None)], line, bw, LIGHT2 * sw * 0.03 * st[0])
            items.append((proj.view(np.mean(pts, 0))[2], leg))

        # --- arms (upper arm + forearm + sleeve, with a simple mitten if no hand is tracked)
        for sh, el, wr in ((ls, L_EL, L_WR), (rs, R_EL, R_WR)):
            if not shown[el]:
                continue
            sh2 = sh + ub * ar * 0.55  # the arm hangs from just under the top of the shoulder
            pts = [sh2, P[el]] + ([P[wr]] if shown[wr] else [])

            def arm(img, pts=pts):
                V, XY, s = proj(np.array(pts))
                parts = [limb_part(XY[0], XY[1], ar * s[0], ar * 0.85 * s[1], skin)]
                if len(pts) > 2:
                    parts.append(limb_part(XY[1], XY[2], ar * 0.85 * s[1], ar * 0.68 * s[2], skin))
                render_parts(img, parts, line, bw, LIGHT2 * ar * 0.35 * s[0])
                sl = lerp(XY[0], XY[1], 0.55)
                render_parts(img, [limb_part(XY[0], sl, ar * 1.08 * s[0], ar * 1.0 * s[1], shirt)],
                             line, bw, LIGHT2 * ar * 0.35 * s[0])
            # Arms get a small nudge forward so they sit on top of the torso at the shoulder.
            items.append((proj.view(np.mean(pts, 0))[2] - sw * 0.15, arm))

        if len(feet) >= 4:
            f = np.array(feet)
            return (f.mean(0), np.ptp(f[:, 0]) / 2 + sw * 0.45, sw * 0.35)
        return None

    # ---------------------------------------------------------- head
    def head_items(self, items, proj, F, body, col, bw):
        line, skin, hair = col["line"], col["skin"], col["hair"]
        c = F[FACE_OVAL].mean(0)
        fw = np.linalg.norm(F[454] - F[234])
        fh = np.linalg.norm(F[152] - F[10])
        xh = unit(F[263] - F[33])
        yh = F[10] - F[152]
        yh = unit(yh - xh * (yh @ xh))
        zh = unit(np.cross(xh, yh))
        if zh[2] > 0:
            zh = -zh
        skull_c = c - zh * fw * 0.40 + yh * fh * 0.18
        Rh = np.stack([xh, yh, zh], 1)  # local -> world
        radii = np.array([fw * 0.57, fh * 0.64, fw * 0.66])
        hs = self.hair
        bald = hs.length.startswith("very short")
        o2, xh2, yh2, fw2 = HairShape.frame2d(F[:, :2])
        if hs.seen and not bald:  # your real hair shape
            skull_V = self.shape_cap(skull_c, radii, Rh, yh, o2, xh2, yh2, fw2)
            self.hair_items(items, proj, F, body, col, bw, c, fw, o2, xh2, yh2, fw2)
        else:
            skull_V = skull_c + (SPHERE_V * SKULL_BUMPS[:, None] * radii) @ Rh.T
        long_hair = hs.seen and hs.bottom is not None and \
            hs.bottom > (F[152, :2] - o2) @ yh2 / fw2 - 0.1
        hair_tri = (SKULL_HAIR_LONG if long_hair else SKULL_HAIR) & ~bald
        skull_cols = np.where(hair_tri[:, None], np.array(hair, np.float32), np.array(skin, np.float32))
        face_cols = np.empty((len(FACE_TRIS), 3), np.float32)
        lab_col = {0: skin, 1: shade(col["lips"], 0.8), 2: col["lips"], 3: shade(hair, 0.8),
                   5: skin if bald else hair}
        for k, v in lab_col.items():
            face_cols[FACE_LABELS == k] = v
        neck_top = c - yh * fh * 0.25 - zh * fw * 0.35
        neck_bot = ((body[0] + body[1]) / 2 + yh * np.linalg.norm(body[0] - body[1]) * 0.06
                    if body is not None else neck_top - yh * fh * 0.6)
        sw = np.linalg.norm(body[0] - body[1]) if body is not None else fw * 2.2

        def head(img):
            # Neck.
            Vn, XYn, sn = proj(np.array([neck_bot, neck_top]))
            nr = max(sw * 0.14, fw * 0.38)
            render_parts(img, [limb_part(XYn[0], XYn[1], nr * sn[0], nr * 0.92 * sn[1], skin)],
                         line, bw, LIGHT2 * sw * 0.04 * sn[0])
            Vs, XYs, _ = proj(skull_V)
            Vf, XYf, sf = proj(F)
            ref = proj.view(skull_c)
            outline_hull(img, np.vstack([XYs, XYf[FACE_OVAL]]), line, bw)
            draw_mesh(img, Vs, XYs, SPHERE_T, skull_cols, ref)
            fwd = proj.R @ zh  # where the face points, in view space
            facing = fwd[2] < -0.12

            # Ears (little 3D discs on the sides of the head).
            for side in (234, 454):
                out = unit(F[side] - c)
                if (proj.R @ out)[2] > 0.35:
                    continue  # on the far side
                a = unit(-zh * 0.6 + out * 0.8)
                ec = F[side] + a * fw * 0.05 - zh * fw * 0.06
                tt = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                ring = ec + np.outer(np.sin(tt), yh) * fh * 0.13 + np.outer(np.cos(tt), a) * fw * 0.09
                _, XYe, _ = proj(ring)
                render_parts(img, [(XYe, skin, None)], line, bw * 0.8, LIGHT2 * fw * 0.01 * self.ss)
                cv2.fillPoly(img, [i32(lerp(XYe.mean(0), XYe, 0.5))], shade(skin, 0.75), AA)

            if facing:
                # Eyeballs sit behind the eye holes of the mesh.
                for e in EYES:
                    poly = XYf[e]
                    ec2 = poly.mean(0)
                    cv2.fillPoly(img, [i32(lerp(ec2, poly, 1.15))], (245, 242, 242), AA)
                    ii = min(IRISES, key=lambda k: np.linalg.norm(XYf[k] - ec2))
                    ic, ir = XYf[ii], np.linalg.norm(XYf[ii + 1] - XYf[ii]) * 1.05

                    def iris(t, o, ic=ic, ir=ir):
                        q = ic - o
                        cv2.circle(t, ip(q), max(1, int(ir)), shade(col["eye"], 0.7), -1, AA)
                        cv2.circle(t, ip(q + np.array([0, ir * 0.12])), max(1, int(ir * 0.8)), col["eye"], -1, AA)
                        cv2.circle(t, ip(q), max(1, int(ir * 0.45)), (20, 15, 15), -1, AA)
                        cv2.circle(t, ip(q + LIGHT2 * ir * 0.45), max(1, int(ir * 0.25)), (255, 255, 255), -1, AA)
                    clipped(img, lerp(ec2, poly, 1.15), iris)
                # Inside of the mouth: dark, with teeth and tongue.
                inner = XYf[LIPS_INNER]
                mw = np.linalg.norm(XYf[61] - XYf[291])
                gap = np.linalg.norm(XYf[13] - XYf[14])
                cv2.fillPoly(img, [i32(inner)], (50, 30, 90), AA)
                if gap > mw * 0.06:
                    dn2 = unit(XYf[152] - XYf[10])

                    def mouth(t, o):
                        top = inner[:11] - o
                        teeth = np.vstack([top, (top + dn2 * max(gap * 0.38, mw * 0.06))[::-1]])
                        cv2.fillPoly(t, [i32(teeth)], (240, 242, 245), AA)
                        cv2.ellipse(t, ip(XYf[14] - o - dn2 * gap * 0.15),
                                    (max(1, int(mw * 0.28)), max(1, int(gap * 0.4))), 0, 0, 360,
                                    (120, 110, 225), -1, AA)
                    clipped(img, inner, mouth)

            # The face itself: your real face shape as a toon-shaded 3D mesh.
            draw_mesh(img, Vf, XYf, FACE_TRIS, face_cols, ref)

            if facing:
                for e in EYES:
                    up9 = XYf[e[:9]]
                    ew = np.linalg.norm(up9[0] - up9[8])
                    ec2 = XYf[e].mean(0)
                    cv2.polylines(img, [i32(lerp(ec2, up9, 1.1))], False, line, max(2, int(ew * 0.1)), AA)
                    upv = unit(XYf[10] - XYf[152])
                    for k in range(3):
                        p = lerp(ec2, up9[k], 1.1)
                        d = unit(unit(p - ec2) * 0.6 + upv * 0.8)
                        cv2.line(img, ip(p), ip(p + d * ew * (0.28 - 0.06 * k)), line, max(1, int(ew * 0.06)), AA)
                for i in CHEEKS:
                    soft_dot(img, XYf[i], fw * 0.08 * sf[i], (130, 120, 245), 0.3)
                cv2.polylines(img, [i32(XYf[LIPS_INNER[:11]])], False, shade(col["lips"], 0.45),
                              max(1, int(bw * 0.7)), AA)

        items.append((proj.view(c)[2] + fw * 0.15, head))

    def shape_cap(self, skull_c, radii, Rh, yh, o2, xh2, yh2, fw2):
        """The hair on your head, stretched ring by ring to your real hair outline."""
        hs = self.hair
        loc = SPHERE_V * SKULL_BUMPS[:, None]
        nlat, nlon = 10, 18
        u_sc = (skull_c[:2] - o2) @ xh2 / fw2
        ks = []
        for i in range(1, nlat):
            th = math.pi * i / nlat
            ids = 1 + (i - 1) * nlon + np.arange(nlon)
            if math.cos(th) < -0.05:
                break  # only the top half: below that the hair hangs down (see hair_items)
            ctr = skull_c + yh * math.cos(th) * radii[1]
            r = int(np.clip(round(((ctr[:2] - o2) @ yh2 / fw2 - hs.V0) / (hs.V1 - hs.V0) * (hs.NB - 1)), 0, hs.NB - 1))
            ring_r = max(radii[0] * math.sin(th), 1e-6)
            for side, sel, col_i, sign in ((0, loc[ids, 0] < 0, 0, -1), (1, loc[ids, 0] >= 0, 3, 1)):
                if hs.pres[r, side] < 0.5 or np.isnan(hs.ext[r, col_i]):
                    continue
                k = float(np.clip((hs.ext[r, col_i] - u_sc) * sign * fw2 / ring_r, 0.95, 1.9))
                loc[ids[sel], 0] *= k
                ks.append(k)
        if ks:  # big hair is big all round
            loc[_vh & (loc[:, 2] < 0.3), 2] *= float(np.clip(1 + (np.mean(ks) - 1) * 0.6, 1, 1.5))
        if hs.top is not None:
            v_top = ((skull_c + yh * radii[1])[:2] - o2) @ yh2 / fw2
            extra = (v_top - hs.top) * fw2
            if extra > 0:
                loc[_vh & (loc[:, 1] > 0), 1] *= min(1.5, 1 + extra / radii[1])
        return skull_c + (loc * radii) @ Rh.T

    def hair_items(self, items, proj, F, body, col, bw, c, fw, o2, xh2, yh2, fw2):
        """Locks of hair beside your face (and over your chest if they reach it),
        and long hair hanging down your back, all from your real hair outline."""
        hs = self.hair
        hair, line = np.array(col["hair"], float), col["line"]
        v_eye = ((F[33, :2] + F[263, :2]) / 2 - o2) @ yh2 / fw2
        v_chin = (F[152, :2] - o2) @ yh2 / fw2
        if body is not None:
            ls, rs = body[0], body[1]
            sw = np.linalg.norm(ls[:2] - rs[:2])
            zc = (ls[2] + rs[2]) / 2
            sh_v = ((ls[:2] + rs[:2]) / 2 - o2) @ yh2 / fw2
            tx0, tx1 = min(ls[0], rs[0]), max(ls[0], rs[0])
        else:
            sw, zc, sh_v = fw * 2.2, c[2] + fw * 0.6, v_chin + 0.9
            tx0 = tx1 = None
        z_face = c[2]
        span = max(sh_v - v_chin - 0.1, 0.2)

        def P3(u, v, z):
            p = o2 + xh2 * u * fw2 + yh2 * v * fw2
            return np.array([p[0], p[1], z])

        v_start = max(v_eye - 0.55, (hs.top if hs.top is not None else v_eye) + 0.3)
        rows_ok = [r for r in range(hs.NB) if hs.rows[r] >= v_start]
        lit, dark = tuple(int(x) for x in hair), shade(hair, 0.72)

        # Locks in front.
        for side in (0, 1):
            run = hs.side(side, rows_ok)
            if len(run) < 2:
                continue
            outer = hs.ext[run, 0 if side == 0 else 3]
            inner = hs.ext[run, 1 if side == 0 else 2]
            vs = hs.rows[run]
            o_pts, i_pts = [], []
            for uo, ui, v in zip(outer, inner, vs):
                t = float(np.clip((v - v_chin - 0.1) / span, 0, 1))
                xmid = (o2 + xh2 * (uo + ui) / 2 * fw2)[0]
                inside = tx0 is None or tx0 - sw * 0.05 < xmid < tx1 + sw * 0.05
                z = z_face + ((zc - sw * 0.3 if inside else zc) - z_face) * t
                o_pts.append(P3(uo, v, z))
                i_pts.append(P3(ui, v, z))
            tip = (o_pts[-1] + i_pts[-1]) / 2 + np.array([0, (vs[1] - vs[0]) * fw2 * 1.5, 0])
            poly = np.array(o_pts + [tip] + i_pts[::-1])

            def lock(img, poly=poly, n=len(o_pts)):
                _, XY, _ = proj(poly)  # no line along the top: it grows out of the hair on the head
                cv2.polylines(img, [i32(XY)], False, line, max(2, int(round(bw * 2))), AA)
                cv2.fillPoly(img, [i32(XY)], lit, AA)
                o, inn = XY[:n], XY[n + 1:][::-1]
                for f, cc, th in ((0.3, dark, 0.6), (0.62, dark, 0.6), (0.48, tint(lit, 0.25), 0.5)):
                    cv2.polylines(img, [i32(lerp(o, inn, f)[: max(2, int(n * (0.5 if th == 0.5 else 0.95)))])],
                                  False, cc, max(1, int(round(bw * th))), AA)
            items.append((proj.view(poly).min(0)[2] - fw * 0.05, lock))

        # Long hair down your back: a curved sheet behind your head and body.
        run = []
        for r in rows_ok:
            if (hs.pres[r] > 0.5).any():
                if run and r - run[-1] > 2:
                    break
                run.append(r)
            elif run and r - run[-1] > 2:
                break
        if len(run) < 2:
            return
        ncol = 9
        V = []
        for r in run:
            e, pr_ = hs.ext[r], hs.pres[r] > 0.5
            L = e[0] if pr_[0] else e[2]
            R = e[3] if pr_[1] else e[1]
            if np.isnan(L) or np.isnan(R):
                L, R = (np.nanmin(e), np.nanmax(e)) if not np.isnan(e).all() else (-0.5, 0.5)
            v = hs.rows[r]
            t = float(np.clip((v - v_chin) / span, 0, 1))
            depth = fw * 1.05 + ((zc + sw * 0.34) - (z_face + fw * 1.05)) * t  # just outside the skull
            for j in range(ncol):
                q = j / (ncol - 1)
                d = math.sqrt(max(0.0, 1 - (2 * q - 1) ** 2))
                V.append(P3(L + q * (R - L), v, z_face + fw * 0.1 + d * max(depth, fw * 0.5)))
        V = np.array(V)
        T = []
        for i in range(len(run) - 1):
            for j in range(ncol - 1):
                a, b = i * ncol + j, i * ncol + j + 1
                T += [(a, a + ncol, b), (b, a + ncol, b + ncol)]
        T = np.array(T, np.int32)
        rim = np.r_[np.arange(0, len(V), ncol), np.arange(len(V) - ncol, len(V)),
                    np.arange(ncol - 1, len(V), ncol)[::-1]]

        def back(img):
            Vv, XY, _ = proj(V)
            cv2.polylines(img, [i32(XY[rim])], True, line, max(2, int(round(bw * 2))), AA)
            draw_mesh(img, Vv, XY, T, np.repeat([hair * 0.9], len(T), 0), proj.view(c), cull=False)
        items.append((proj.view(V.mean(0))[2], back))

    def simple_head_items(self, items, proj, P, col, bw):
        """Head from the body tracker only (face too small / turned away)."""
        sw = np.linalg.norm(P[L_SH] - P[R_SH])
        r = max(20.0, sw * 0.36)
        xh = unit(P[L_EYE] - P[R_EYE]) if np.linalg.norm(P[L_EYE] - P[R_EYE]) > 1 else np.array([1.0, 0, 0])
        yh = np.array([0, -1.0, 0])
        yh = unit(yh - xh * (yh @ xh))
        zh = unit(np.cross(xh, yh))
        if zh[2] > 0:
            zh = -zh
        c = P[NOSE] - zh * r * 0.6
        Rh = np.stack([xh, yh, zh], 1)
        V0 = c + (SPHERE_V * SKULL_BUMPS[:, None] * np.array([r, r * 1.1, r])) @ Rh.T
        cols = np.where(SKULL_HAIR[:, None] & (SPHERE_V[SPHERE_T].mean(1)[:, 1:2] > 0.3),
                        np.array(col["hair"], np.float32), np.array(col["skin"], np.float32))
        mid = (P[L_SH] + P[R_SH]) / 2

        def head(img):
            Vn, XYn, sn = proj(np.array([mid, c]))
            render_parts(img, [limb_part(XYn[0], XYn[1], sw * 0.13 * sn[0], sw * 0.12 * sn[1], col["skin"])],
                         col["line"], bw, LIGHT2 * sw * 0.04 * sn[0])
            V, XY, _ = proj(V0)
            outline_hull(img, XY, col["line"], bw)
            draw_mesh(img, V, XY, SPHERE_T, cols, proj.view(c))
            if (proj.R @ zh)[2] < -0.2:
                for e in (L_EYE, R_EYE):
                    _, XYe, se = proj(P[e][None])
                    cv2.circle(img, ip(XYe[0]), max(2, int(r * 0.1 * se[0])), col["line"], -1, AA)
        items.append((proj.view(c)[2], head))

    # ---------------------------------------------------------- hands
    def hand_items(self, items, proj, H, col, bw):
        skin, line = col["skin"], col["line"]
        s3 = np.linalg.norm(H[9] - H[0])
        fr = max(2.0, s3 * 0.11)
        palm_ids = [0, 1, 2, 5, 9, 13, 17]

        side = unit(H[17] - H[5]) * s3 * 0.28
        palm_pts = np.vstack([H[palm_ids], H[0] + side, H[0] - side * 0.6])  # give the wrist some width

        def palm(img):
            V, XY, s = proj(palm_pts)
            hull = cv2.convexHull(i32(XY).reshape(-1, 1, 2)).reshape(-1, 2).astype(float)
            render_parts(img, [(hull, skin, None)], line, bw, LIGHT2 * fr * 0.35 * s.mean())
        items.append((proj.view(H[palm_ids].mean(0))[2], palm))

        for chain in FINGERS:
            def finger(img, chain=chain):
                V, XY, s = proj(H[chain])
                r = fr * (1.15 if chain[0] == 1 else 1.0)
                parts = [limb_part(XY[k], XY[k + 1], r * (1 - 0.08 * k) * s[k], r * (0.92 - 0.08 * k) * s[k + 1],
                                   skin) for k in range(len(chain) - 1)]
                render_parts(img, parts, line, bw, LIGHT2 * fr * 0.35 * s[0])
                d = unit(XY[-1] - XY[-2])
                cv2.ellipse(img, ip(XY[-1] - d * fr * 0.15 * s[-1]),
                            (max(1, int(fr * 0.45 * s[-1])), max(1, int(fr * 0.4 * s[-1]))),
                            math.degrees(math.atan2(d[1], d[0])), 0, 360, tint(skin, 0.45), -1, AA)
            items.append((proj.view(H[chain].mean(0))[2] - fr * 0.3, finger))


# ====================================================================== floor, shadows, output

def draw_floor(bg, proj, B, body, w, h):
    """A 3D floor grid under you: it turns with the view."""
    out = bg.copy()
    S = proj.ss
    floor_y = h * 0.97
    if body is not None:
        P, shown = body[2], body[3]
        feet = [P[i, 1] for i in (L_AN, R_AN, L_FT, R_FT) if shown[i]]
        if feet:
            floor_y = max(feet) + 8
    cx, cz = proj.pivot[0], proj.pivot[2]
    step = w / 8
    xs = cx + np.arange(-14, 15) * step
    zs = cz + np.arange(-6, 20) * step
    lines = [np.array([[x, floor_y, zs[0]], [x, floor_y, zs[-1]]]) for x in xs] + \
            [np.array([[xs[0], floor_y, z], [xs[-1], floor_y, z]]) for z in zs]
    overlay = np.zeros((h, w), np.float32)
    for L3 in lines:
        pts = np.linspace(L3[0], L3[1], 12)
        V = proj.view(pts)
        if (V[:, 2] < -proj.f * 0.7).any():
            continue
        XY, _ = proj.screen(V)
        cv2.polylines(overlay, [i32(XY / S)], False, 1.0, 1, AA)
    out += (255 - out) * overlay[..., None] * 0.18
    return out


def composite(bg, layer, ground, proj, S):
    """Shrink the big drawing (smooth edges), add shadows, put it on the background."""
    h, w = bg.shape[:2]
    _, a_full = cv2.threshold(cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY), 0, 255, cv2.THRESH_BINARY)
    colr = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.resize(a_full, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    out = bg
    if ground is not None:
        (gc, rx, rz) = ground
        tt = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = gc + np.stack([np.cos(tt) * rx, np.zeros_like(tt) + 6, np.sin(tt) * rz], 1)
        XY, _ = proj.screen(proj.view(ring))
        g = np.zeros((h, w), np.float32)
        cv2.fillPoly(g, [i32(XY / S)], 1.0, AA)
        g = cv2.GaussianBlur(g, (0, 0), max(2.0, rz / 3))
        out = out * (1 - 0.45 * g)[..., None]
    sh = cv2.GaussianBlur(a, (0, 0), max(3, w / 110))
    sh = cv2.warpAffine(sh, np.float32([[1, 0, w * 0.012], [0, 1, h * 0.018]]), (w, h))
    out = out * (1 - 0.3 * sh)[..., None]
    out = out * (1 - a[..., None]) + colr
    return out.clip(0, 255).astype(np.uint8)


def draw_dots(frame, pr, fr, hr, objs=()):
    h, w = frame.shape[:2]
    for tr in objs:
        x, y, bw_, bh = tr["box"].astype(int)
        cv2.rectangle(frame, (x, y), (x + bw_, y + bh), (0, 200, 255), 2, AA)
        text(frame, NICE_NAMES.get(tr["name"], tr["name"]), (x + 3, max(14, y - 5)), 0.45)
    for lm in (fr.face_landmarks[0][::3] if fr.face_landmarks else []):
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 255), -1)
    for lm in (pr.pose_landmarks[0] if pr.pose_landmarks else []):
        if (lm.visibility or 0) > 0.5:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1, AA)
    for hand in hr.hand_landmarks:
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (255, 0, 255), -1, AA)


HELP = ["Mouse drag: rotate    Double-click / R: reset view", "A / D: turn    W / S: tilt    Space: auto-spin",
        "C: colors    V: view    L: tracking dots    P: save picture",
        "O: objects on/off    + / -: quality    H: hide help    Q: quit"]


def text(img, s, org, scale=0.55):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, AA)


def compose(frame, avatar, hud):
    view = np.hstack([frame, avatar]) if hud["side"] else avatar.copy()
    if hud.get("status"):
        text(view, hud["status"], (10, view.shape[0] - 12))
    if hud.get("help"):
        for i, s in enumerate(HELP):
            text(view, s, (10, 24 + i * 24))
    return view


# ====================================================================== camera

NO_HANDS = types.SimpleNamespace(hand_landmarks=[], handedness=[])


class Camera:
    """Reads the webcam on its own thread and always hands out the NEWEST frame."""

    def __init__(self, index, width=1280, height=720):
        self.cap = None
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(index, be)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok:
                self.cap, self.frame, self.count = cap, frame, 1
                break
            cap.release()
        if self.cap is None:
            sys.exit(f"Could not open camera {index}. Try --camera 1, close other apps using the "
                     "camera, or check your camera privacy settings.")
        self.cond = threading.Condition()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.count = frame, self.count + 1
                self.cond.notify_all()

    def read(self, last_count):
        with self.cond:
            self.cond.wait_for(lambda: self.count != last_count or not self.running, timeout=1.0)
            return self.frame, self.count

    def close(self):
        self.running = False
        self.cap.release()


def splash(win, msg, size=(1280, 400)):
    img = np.full((size[1], size[0], 3), (60, 40, 30), np.uint8)
    ts = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
    cv2.putText(img, msg, ((size[0] - ts[0]) // 2, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2, AA)
    cv2.imshow(win, img)
    cv2.waitKey(1)


def wants_hands(pr, hr, frame_no, every):
    """Finger tracking is the slowest model: only run it when hands are likely visible."""
    if hr.hand_landmarks or frame_no % (5 * every) == 0:
        return True
    if pr.pose_landmarks:
        for i in (L_WR, R_WR, 17, 18, 19, 20):
            lm = pr.pose_landmarks[0][i]
            if (lm.visibility or 0) > 0.4 and -0.05 < lm.x < 1.05 and -0.05 < lm.y < 1.05:
                return True
    return False


def run_camera(args):
    win = "Avatar Cam 3D"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1600, 450)
    splash(win, "Starting camera...")
    t0 = time.time()
    cam = Camera(args.camera)
    print(f"Camera ready in {time.time() - t0:.1f}s")
    splash(win, "Loading the tracking models (first run downloads them)...")
    t1 = time.time()
    trackers = Trackers(video=True)
    auto_q = args.quality == "auto"
    level = 0 if auto_q else ["high", "medium", "low", "potato"].index(args.quality)
    trackers.pose(LEVELS[level]["pose"])
    trackers.detector(LEVELS[level]["obj"], wait=True)
    print(f"Models ready in {time.time() - t1:.1f}s")

    view = View()
    drag = {"pt": None}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["pt"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            drag["pt"] = None
        elif event == cv2.EVENT_MOUSEMOVE and drag["pt"] is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            dx, dy = x - drag["pt"][0], y - drag["pt"][1]
            view.yaw = (view.yaw + dx * 0.5) % 360
            view.pitch = float(np.clip(view.pitch - dy * 0.5, -80, 80))
            drag["pt"] = (x, y)
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            view.reset()
    cv2.setMouseCallback(win, on_mouse)

    pool = ThreadPoolExecutor(max_workers=5)  # the trackers run at the same time
    things = ObjectTracker()
    avatar = Avatar(ss=LEVELS[level]["ss"])
    hud = dict(side=True, help=True, dots=True, objects=True)
    theme_idx = args.theme
    t_start = time.time()
    last_ts, fps, prev, count, frame_no = -1, 0.0, time.time(), 0, 0
    slow_since, help_until = None, time.time() + 8
    pending = None
    last_pr = types.SimpleNamespace(pose_landmarks=[])
    last_hr = NO_HANDS

    while True:
        lv = LEVELS[level]
        frame, count = cam.read(count)
        frame = cv2.flip(frame, 1)  # mirror
        scale = lv["size"] / frame.shape[0]
        if scale != 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        done = None
        if pending is not None:  # results of the previous frame
            pframe, futs, pts_, skipped = pending
            pr, fr = futs[0].result(), futs[1].result()
            if futs[3] is not None:
                things.update(futs[3].result(), pframe, pts_)
            elif not hud["objects"]:
                things.reset()
            if futs[4] is not None:
                seg = futs[4].result().category_mask.numpy_view().reshape(pframe.shape[:2]).copy()
                apply_segmentation(avatar, pframe, seg, fr, pr)
            # Finger tracking may skip frames to save power: keep the last hands meanwhile.
            hr = futs[2].result() if futs[2] is not None else (last_hr if skipped else NO_HANDS)
            done = (pframe, pr, fr, hr, pts_)
            last_pr, last_hr = pr, hr

        ts = max(int((time.time() - t_start) * 1000), last_ts + 1)
        last_ts = ts
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_no += 1
        skip = frame_no % lv["hand_every"] != 0
        det = trackers.detector(lv["obj"])
        futs = [pool.submit(trackers.pose(lv["pose"]).detect_for_video, img, ts),
                pool.submit(trackers.face.detect_for_video, img, ts),
                pool.submit(trackers.hand.detect_for_video, img, ts)
                if not skip and wants_hands(last_pr, last_hr, frame_no, lv["hand_every"]) else None,
                pool.submit(det.detect, frame)
                if hud["objects"] and det is not None and frame_no % lv["obj_every"] == 0 else None,
                pool.submit(trackers.segment.segment_for_video, img, ts)
                if frame_no % lv["seg_every"] == 0 else None]
        pending = (frame, futs, ts / 1000.0, skip)

        if done is None:
            continue
        pframe, pr, fr, hr, tsec = done
        if pframe.shape[0] != lv["size"]:
            continue  # quality just changed
        if view.spin:
            view.yaw = (view.yaw + 1.5) % 360
        th = THEMES[theme_idx % len(THEMES)]
        objs = things.visible()
        out = avatar.render(pframe, pr, fr, hr, th, view, tsec, objs)
        if hud["dots"]:
            draw_dots(pframe, pr, fr, hr, objs)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
        prev = now
        # Auto quality: step down if too slow for 2 seconds.
        if auto_q and now - t_start > 4 and level < len(LEVELS) - 1:
            if fps < TARGET_FPS:
                slow_since = slow_since or now
                if now - slow_since > 2:
                    level += 1
                    avatar.reset(LEVELS[level]["ss"])
                    things.reset()
                    slow_since = None
                    print(f"Running slow ({fps:.0f} fps): switching to {LEVELS[level]['name']} quality")
            else:
                slow_since = None
        hud["help"] = hud.get("help_forced", now < help_until)
        hud["status"] = (f"{fps:4.1f} fps | quality: {lv['name']}{' (auto)' if auto_q else ''} | "
                         f"theme: {th['name']} | dots: {'on' if hud['dots'] else 'off'} | "
                         f"objects: {', '.join(NICE_NAMES.get(o['name'], o['name']) for o in objs) or '-'}"
                         f"{'' if hud['objects'] else ' (off)'} | hair: {avatar.hair.length or '-'} | H: help")
        cv2.imshow(win, compose(pframe, out, hud))

        key = cv2.waitKey(1)
        if key != -1:
            ch = chr(key & 0xFF).lower()
            if ch == "q" or key & 0xFF == 27:
                break
            elif ch == "c":
                theme_idx += 1
            elif ch == "v":
                hud["side"] = not hud["side"]
            elif ch == "l":
                hud["dots"] = not hud["dots"]
            elif ch == "o":
                hud["objects"] = not hud["objects"]
                print("Object detection", "on" if hud["objects"] else "off")
            elif ch == "h":
                hud["help_forced"] = not hud.get("help_forced", now < help_until)
            elif ch == "p":
                name = os.path.join(HERE, time.strftime("avatar_%Y%m%d_%H%M%S.png"))
                cv2.imwrite(name, compose(pframe, out, hud))
                print("Saved", name)
            elif ch == "a":
                view.yaw = (view.yaw - 15) % 360
            elif ch == "d":
                view.yaw = (view.yaw + 15) % 360
            elif ch == "w":
                view.pitch = max(-80, view.pitch - 10)
            elif ch == "s":
                view.pitch = min(80, view.pitch + 10)
            elif ch == "r":
                view.reset()
            elif ch == " ":
                view.spin = not view.spin
            elif ch in "+=-_":
                auto_q = False
                level = max(0, level - 1) if ch in "+=" else min(len(LEVELS) - 1, level + 1)
                avatar.reset(LEVELS[level]["ss"])
                things.reset()
                print("Quality:", LEVELS[level]["name"])
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    pool.shutdown(wait=True)
    trackers.close()
    cam.close()
    cv2.destroyAllWindows()


def apply_segmentation(avatar, frame, mask, fr, pr):
    """Hair shape and exact colors from the hair / skin / clothes mask."""
    h, w = frame.shape[:2]
    avatar.seg_colors(frame, mask)
    if fr.face_landmarks:
        F2 = np.array([[l.x * w, l.y * h] for l in fr.face_landmarks[0]])
        sh = None
        if pr.pose_landmarks:
            P = pr.pose_landmarks[0]
            if min(P[L_SH].visibility or 0, P[R_SH].visibility or 0) > 0.5:
                sh = np.array([[P[L_SH].x * w, P[L_SH].y * h], [P[R_SH].x * w, P[R_SH].y * h]])
        avatar.hair.update(mask, F2, sh)


def run_image(args):
    frame = cv2.imread(args.image)
    if frame is None:
        sys.exit(f"Could not read image: {args.image}")
    scale = 480 / frame.shape[0]
    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    trackers = Trackers(video=False)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    pr, fr, hr = trackers.pose("pose_full").detect(img), trackers.face.detect(img), trackers.hand.detect(img)
    seg = trackers.segment.segment(img).category_mask.numpy_view().reshape(frame.shape[:2]).copy()
    things = ObjectTracker()
    things.update(trackers.detector("yolox_s", wait=True).detect(frame), frame, 0.0)
    objs = [o for o in things.tracks if o["score"] > 0.35]
    trackers.close()
    th = THEMES[args.theme % len(THEMES)]
    view = View()
    view.yaw, view.pitch = args.yaw, args.pitch
    avatar = Avatar(ss=2)
    for i in range(30):  # let the colors and the hair shape settle
        apply_segmentation(avatar, frame, seg, fr, pr)
        for o in objs:
            o["fresh"] = True
        out = avatar.render(frame, pr, fr, hr, th, view, float(i), objs)
    draw_dots(frame, pr, fr, hr, objs)
    cv2.imwrite(args.out, compose(frame, out, dict(side=not args.avatar_only)))
    print(f"Saved {args.out}  (body: {bool(pr.pose_landmarks)}, face: {bool(fr.face_landmarks)}, "
          f"hands: {len(hr.hand_landmarks)}, things: {[o['name'] for o in objs]}, "
          f"hair: {avatar.hair.length or '-'})")


def main():
    ap = argparse.ArgumentParser(description="Live 3D cartoon avatar from your webcam.")
    ap.add_argument("--camera", type=int, default=0, help="webcam number (default 0)")
    ap.add_argument("--theme", type=int, default=0, help="starting color theme (0 = your real colors)")
    ap.add_argument("--quality", default="auto", choices=["auto", "high", "medium", "low", "potato"])
    ap.add_argument("--image", help="make a cartoon from a photo instead of the webcam")
    ap.add_argument("--out", default="avatar_out.png", help="output file for --image")
    ap.add_argument("--yaw", type=float, default=0, help="--image only: turn the 3D view (degrees)")
    ap.add_argument("--pitch", type=float, default=0, help="--image only: tilt the 3D view (degrees)")
    ap.add_argument("--avatar-only", action="store_true", help="--image only: save just the cartoon")
    args = ap.parse_args()
    if args.image:
        run_image(args)
    else:
        run_camera(args)


if __name__ == "__main__":
    main()
