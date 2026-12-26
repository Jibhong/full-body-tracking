"""3-camera ChArUco calibration (cameras may differ). Writes cameras.npz."""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

SQUARE, MARKER = 0.04, 0.03  # metres: MEASURE your print and edit these
aruco = cv2.aruco
board = aruco.CharucoBoard((5, 7), SQUARE, MARKER,
                           aruco.getPredefinedDictionary(aruco.DICT_4X4_50))
detector = aruco.CharucoDetector(board)


def center_crop(img):
    """Full-resolution 4:3 center crop (no squeezing)."""
    h, w = img.shape[:2]
    cw, ch = min(w, round(h * 4 / 3)), min(h, round(w * 3 / 4))
    x, y = (w - cw) // 2, (h - ch) // 2
    return img[y:y + ch, x:x + cw]


def detect(img):
    """Detect at full resolution; return points in 640x480 coordinates."""
    crop = center_crop(img)
    corners, ids, _, _ = detector.detectBoard(crop)
    if ids is None or len(ids) < 8:
        return None
    obj_points, img_points = board.matchImagePoints(corners, ids)
    scale = 640 / crop.shape[1]
    return obj_points, ((img_points + 0.5) * scale - 0.5).astype(np.float32)


p = argparse.ArgumentParser()
p.add_argument("--cams", type=int, nargs=3, default=[0, 1, 2])
p.add_argument("--res", type=int, nargs=2, default=[1920, 1080],
               help="capture width and height")
p.add_argument("--level", choices=["upright", "flat"], default="upright",
               help="how the board sits for the final shot")
p.add_argument("--shots", type=int, default=25, help="lens shots per camera")
p.add_argument("--still", type=float, default=0.3,
               help="seconds the board must hold still before a shot is taken "
                    "(lens, pairs and level shots; lower = faster, riskier)")
p.add_argument("--level-wait", type=float, default=5.0,
               help="seconds to wait before the final level shot can be taken")
p.add_argument("--ref", help="existing sequence folder with joints3d.npy")
p.add_argument("--out", default="rig/my_rig")
p.add_argument("--board", action="store_true", help="only create board.png")
a = p.parse_args()

if a.board:
    cv2.imwrite("board.png", board.generateImage((2000, 2800), marginSize=0))
    print("saved board.png")
    raise SystemExit
if not a.ref:
    p.error("--ref is required")
if a.still <= 0 or a.level_wait < 0:
    p.error("--still must be > 0 and --level-wait >= 0")

# Load first, so a wrong path fails before you do all the shots
joints = np.load(Path(a.ref) / "joints3d.npy")

caps = []
for i in a.cams:
    c = cv2.VideoCapture(i)
    if not c.isOpened():
        raise SystemExit(f"could not open camera {i}")
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, a.res[0])
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, a.res[1])
    print(f"camera {i}: {int(c.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    caps.append(c)

# No FIX_* flags: estimate the full distortion model (k1, k2, p1, p2, k3).
# The previous flags forced distortion to zero, which made every ray in
# live mode wrong near the edges of real (distorted) webcam lenses.
FLAGS = 0


def keyed(d):
    return {tuple(o.ravel()): i.ravel() for o, i in zip(*d)}


def moved(d, e):
    """Mean pixel distance between the corners two detections share."""
    x, y = keyed(d), keyed(e)
    common = x.keys() & y.keys()
    if len(common) < 6:
        return 1e9
    return np.mean([np.linalg.norm(x[k] - y[k]) for k in common])


anchor = [None] * 3  # detection where the current still period began
since = [0.0] * 3


def capture():
    """Read all cameras, show them, return detections and still durations."""
    while True:
        reads = [c.read() for c in caps]
        if all(ok for ok, _ in reads):
            break
        if cv2.waitKey(30) & 0xFF == ord("q"):
            raise SystemExit
    frames = [f for _, f in reads]
    found = [detect(f) for f in frames]

    now = time.monotonic()
    still = [0.0] * 3
    for i, d in enumerate(found):
        if d is None:
            anchor[i] = None
        elif anchor[i] is None or moved(d, anchor[i]) > 3:
            anchor[i], since[i] = d, now
        else:
            still[i] = now - since[i]
    return frames, found, still


def show(frames, found, message, labels):
    panels = []
    for i, (f, d) in enumerate(zip(frames, found)):
        panel = cv2.resize(center_crop(f), (640, 480))
        cv2.putText(panel, f"view{i} {'OK' if d else '--'} {labels[i]}",
                    (10, 30), 0, 1, (0, 255, 0) if d else (0, 0, 255), 2)
        panels.append(panel)
    view = np.hstack(panels)
    cv2.putText(view, message, (10, 465), 0, 0.9, (0, 255, 255), 2)
    cv2.imshow("calibrate", cv2.resize(view, None, fx=0.7, fy=0.7))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise SystemExit


def beep():
    print("\a", end="", flush=True)


# 1) Lens shots: saved when the board is still and in a new place
shots = [[], [], []]
while min(len(s) for s in shots) < a.shots:
    frames, found, still = capture()
    for i, d in enumerate(found):
        if (still[i] > a.still and len(shots[i]) < a.shots
                and all(moved(d, old) > 30 for old in shots[i])):
            shots[i].append(d)
            beep()
    show(frames, found, f"1/3 LENS: hold still {a.still:g}s, then move",
         [f"{len(s)}/{a.shots}" for s in shots])

Ks, dists = [], []
for i in range(3):
    err, K, dist, _, _ = cv2.calibrateCamera(
        [d[0] for d in shots[i]], [d[1] for d in shots[i]], (640, 480),
        None, None, flags=FLAGS)
    print(f"view{i} reprojection error: {err:.2f} px  dist={np.round(dist.ravel(), 4)}")
    Ks.append(K)
    dists.append(dist.astype(np.float32).reshape(5))


def pose(i, d):
    """4x4 board -> camera transform."""
    ok, rvec, tvec = cv2.solvePnP(d[0], d[1], Ks[i], dists[i])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T


def linked(pairs):
    """Transforms from camera 0 to every camera reachable by good pairs."""
    T = {0: np.eye(4)}
    for _ in range(2):
        for (i, j), samples in pairs.items():
            if len(samples) < 8:
                continue
            t = np.array([s[:3, 3] for s in samples])
            best = samples[np.argmin(
                np.linalg.norm(t - np.median(t, axis=0), axis=1))]
            # best maps camera j coordinates to camera i coordinates
            if i in T and j not in T:
                T[j] = np.linalg.inv(best) @ T[i]
            elif j in T and i not in T:
                T[i] = best @ T[j]
    return T


# 2) Link cameras: any two seeing the still board at once
pairs = {(0, 1): [], (0, 2): [], (1, 2): []}
last = {k: None for k in pairs}
while len(linked(pairs)) < 3:
    frames, found, still = capture()
    for i, j in pairs:
        if still[i] > a.still and still[j] > a.still:
            old = last[i, j]
            if old is None or max(moved(found[i], old[0]),
                                  moved(found[j], old[1])) > 20:
                pairs[i, j].append(pose(i, found[i]) @
                                   np.linalg.inv(pose(j, found[j])))
                last[i, j] = found[i], found[j]
                beep()
    counts = "  ".join(f"{i}+{j}:{min(len(v), 8)}/8"
                       for (i, j), v in pairs.items())
    show(frames, found, f"2/3 PAIRS (need two links): {counts}", [""] * 3)
links = linked(pairs)

# 3) Level shot: tells the script which way is up
start = time.monotonic()
while True:
    frames, found, still = capture()
    wait = a.level_wait - (time.monotonic() - start)
    ready = [i for i in range(3) if still[i] > a.still]
    if wait <= 0 and ready:
        break
    text = (f"3/3 put board {a.level.upper()}, not in hands" +
            (f" ({wait:.0f}s)" if wait > 0 else ""))
    show(frames, found, text, [""] * 3)
beep()

for c in caps:
    c.release()
cv2.destroyAllWindows()

# World "up" axis taken from the dataset (ankles -> nose)
body = (joints[:, 0] - joints[:, [15, 16]].mean(axis=1)).mean(axis=0)
axis = int(np.argmax(np.abs(body)))
up = np.zeros(3)
up[axis] = np.sign(body[axis])
x = np.roll(np.eye(3)[axis], 1)
T_wb = np.eye(4)
if a.level == "flat":  # printed side faces up
    T_wb[:3, :3] = np.column_stack([x, np.cross(-up, x), -up])
else:  # board vertical, top edge up
    T_wb[:3, :3] = np.column_stack([x, -up, np.cross(x, -up)])

ref = ready[0]
board_to_cam0 = np.linalg.inv(links[ref]) @ pose(ref, found[ref])
c2w = []
for i in range(3):
    T_cb = links[i] @ board_to_cam0
    # OpenCV camera axes -> OpenGL axes used by the viewer
    c2w.append(T_wb @ np.linalg.inv(T_cb) @ np.diag([1, -1, -1, 1]))
for i, j in pairs:
    gap = np.linalg.norm(c2w[i][:3, 3] - c2w[j][:3, 3])
    print(f"distance between camera {i} and {j}: {gap:.2f} m")

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
np.savez(out / "cameras.npz", K=Ks[0].astype(np.float32),
         K_views=np.stack(Ks).astype(np.float32),
         dist_views=np.stack(dists).astype(np.float32),
         cam_to_world=np.stack(c2w).astype(np.float32))
shutil.copy(Path(a.ref) / "joints3d.npy", out / "joints3d.npy")
print("saved", out)
