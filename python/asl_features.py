"""Shared feature code. Must stay identical to features() / resample() in index.html.

Hand vector (63 floats): landmarks in pixel space (x*W, y*H, z*W), wrist-relative,
divided by the largest 3D distance from the wrist.
Frame vector (126 floats): up to two hands, sorted left-to-right by wrist x.
Motion vector (1040 floats): 8 evenly resampled frames x (126 * 0.5 + 4 wrist deltas * 4).
"""
import numpy as np

MOTION_SPEED = 0.012   # wrist movement per frame (normalised image units) that counts as "moving"
MOTION_STILL = 6       # still frames that end a sign


def hand_vec(landmarks, W, H):
    p = np.array([[l.x * W, l.y * H, l.z * W] for l in landmarks], dtype=np.float64)
    p -= p[0].copy()
    s = np.linalg.norm(p, axis=1).max()
    return (p / (s if s > 1e-6 else 1)).flatten()


def features(hands, W, H):
    v = np.zeros(126)
    for k, l in enumerate(sorted(hands, key=lambda h: h[0].x)[:2]):
        v[k * 63:(k + 1) * 63] = hand_vec(l, W, H)
    return v


def wrist4(hands):
    w = [0.0, 0.0, 0.0, 0.0]
    for k, l in enumerate(sorted(hands, key=lambda h: h[0].x)[:2]):
        w[k * 2], w[k * 2 + 1] = l[0].x, l[0].y
    return w


def trim_still(frames):
    """Drop still frames before the first movement and after the last one,
    the same way the app starts and stops a motion capture."""
    if len(frames) < 3:
        return frames
    speed = [0.0] + [float(np.hypot(frames[i][1][0] - frames[i - 1][1][0], frames[i][1][1] - frames[i - 1][1][1]))
                     for i in range(1, len(frames))]
    moving = [i for i, s in enumerate(speed) if s > MOTION_SPEED]
    if not moving:
        return frames
    a, b = max(0, moving[0] - 1), min(len(frames), moving[-1] + 1)
    return frames[a:b] if b - a >= 10 else frames


def motion_vector(frames):
    """frames: list of (126-vec, wrist4). Same as resample() in the app."""
    idx = [int(np.floor(i * (len(frames) - 1) / 7 + .5)) for i in range(8)]   # Math.round, not banker's rounding
    out = []
    for i in idx:
        v, w = frames[i]
        out += list(np.asarray(v) * .5) + [(w[j] - frames[0][1][j]) * 4 for j in range(4)]
    return [round(float(x), 3) for x in out]
