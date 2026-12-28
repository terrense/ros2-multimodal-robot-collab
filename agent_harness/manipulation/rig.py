"""Static public Panda rig calibration. Pure Python for host and isolated policy.

Use configure once before the first measurement of each episode. All positions
given to the controller are measured in metres relative to the work surface.
One active profile per process. No simulator imports, task IDs or object data.
"""

from math import isfinite, pi, sqrt, tan

# Public agentview poses (wxyz), workspace origins and 45 degree vertical FOV.
# LIBERO 8f1084e, libero/libero/envs/problems/libero_*_manipulation.py.
# Table and kitchen have the same calibration. Living/study use the physical
# plane of the published static box (centre + rotated vertical half-size),
# independent of object placement and the task sampling reference height.
_LOW = (0.6182166934013367, 0.3432307541370392, 0.3432314395904541, 0.6182177066802979)
_HIGH = (0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349)
PROFILES = {
    # robosuite 1.4 TableArena: published agentview pose, table plane, 45 deg FOV.
    "suite_table": ((0.0, 0.0, 0.8), (0.5, 0.0, 1.35), (0.653, 0.271, 0.271, 0.653)),
    "floor": ((0.0, 0.0, 0.0), (0.8965773716836134, 5.216182733499864e-7, 0.65), _LOW),
    "table": ((0.0, 0.0, 0.9), (0.6586131746834771, 0.0, 1.6103500240372423), _HIGH),
    "living": ((0.0, 0.0, 0.43676), (0.6065773716836134, 0.0, 0.96), _LOW),
    "study": ((-0.2, 0.0, 0.88513), (0.4586131746834771, 0.0, 1.6103500240372423), _HIGH),
}
SPAN = 2 * tan(pi / 8)
LIMITS = ((-360, 320), (-410, 410), (15, 400))  # desk-relative mm


def configure(profile: str):
    global OFFSET, CAM, ROT, PROFILE
    if profile not in PROFILES:
        raise ValueError("unsupported public camera calibration")
    origin, camera, quat = PROFILES[profile]
    norm = sqrt(sum(n * n for n in quat))
    w, x, y, z = (n / norm for n in quat)
    ROT = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    OFFSET = origin
    CAM = tuple(c - o for c, o in zip(camera, origin, strict=True))
    PROFILE = profile


configure("floor")


def normalize(s):
    """Translate EEF telemetry once, before any feature, control or policy use."""
    pos = s["pos"]
    if len(pos) != 3 or not all(isfinite(x) for x in pos):
        raise ValueError("invalid EEF position")
    xyz = [float(x) - o for x, o in zip(pos, OFFSET, strict=True)]
    # Preserve a floating numpy vector without requiring numpy in the guest.
    if hasattr(pos, "astype"):
        vector = pos.astype(float, copy=True)
        vector[:] = xyz
        xyz = vector
    return dict(pos=xyz, quat=s["quat"], opening=s["opening"], images=s["images"])


def ray(u, v):
    # Both raw OpenGL image axes have already been reversed by the adapter.
    x, y = (0.5 - u / 999) * SPAN, (0.5 - v / 999) * SPAN
    return tuple(r[0] * x + r[1] * y - r[2] for r in ROT)


def locate(u, v, height):
    """Intersect the requested 0..999 image point with a desk-relative mm plane."""
    d = ray(u, v)
    if not all(isfinite(n) for n in (*d, height)) or d[2] >= -1e-6:
        raise ValueError("invalid projection ray")
    scale = (height / 1000 - CAM[2]) / d[2]
    return tuple(c + scale * r for c, r in zip(CAM, d, strict=True))


def locate_mm(u, v, height):
    return [round(x * 1000) for x in locate(u, v, height)]
