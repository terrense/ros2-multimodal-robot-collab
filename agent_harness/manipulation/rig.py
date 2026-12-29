"""Public Panda rig calibration. Pure Python for host and isolated policy.

Use configure once before the first measurement of each episode. All positions
given to the controller are measured in metres relative to the work surface.
One active profile per execution context. No simulator imports, task IDs or object data.
"""

from collections import namedtuple
from contextvars import ContextVar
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
_SPAN = 2 * tan(pi / 8)
LIMITS = ((-360, 320), (-410, 410), (15, 400))  # desk-relative mm
XY_TOL_MM = 5

_Rig = namedtuple("_Rig", "PROFILE OFFSET CAM ROT SPAN wrist")


def _rotation(quat):
    if len(quat) != 4 or not all(map(isfinite, quat)):
        raise ValueError("invalid camera quaternion")
    norm = sqrt(sum(n * n for n in quat))
    if norm < 1e-12 or not isfinite(norm):
        raise ValueError("invalid camera quaternion")
    w, x, y, z = (n / norm for n in quat)
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _make(profile, origin, camera, quat, span=_SPAN, wrist=None):
    if (
        len(origin) != 3
        or len(camera) != 3
        or span <= 0
        or not all(map(isfinite, (*origin, *camera, span)))
    ):
        raise ValueError("invalid public calibration")
    relative = tuple(c - o for c, o in zip(camera, origin, strict=True))
    return _Rig(profile, tuple(origin), relative, _rotation(quat), span, wrist)


_FLOOR = _make("floor", *PROFILES["floor"])
_active = ContextVar("panda_rig", default=_FLOOR)


def __getattr__(name):
    # Preserve the public rig.CAM etc. while isolating simultaneous contexts.
    if name in {"PROFILE", "OFFSET", "CAM", "ROT", "SPAN"}:
        return getattr(_active.get(), name)
    raise AttributeError(name)


def configure(profile: str):
    if profile not in PROFILES:
        raise ValueError("unsupported public camera calibration")
    _active.set(_make(profile, *PROFILES[profile]))


def configure_public(*, origin, camera, wxyz, span, wrist_offset, wrist_wxyz):
    """Select a rectified square camera and a measured hand-relative OpenGL mount."""
    if len(wrist_offset) != 3 or not all(map(isfinite, wrist_offset)):
        raise ValueError("invalid wrist translation")
    wrist = (tuple(wrist_offset), _rotation(wrist_wxyz))
    _active.set(_make("public", origin, camera, wxyz, span, wrist))


def wrist_mount():
    return _active.get().wrist


def normalize(s):
    """Translate EEF telemetry once, before any feature, control or policy use."""
    pos = s["pos"]
    if len(pos) != 3 or not all(isfinite(x) for x in pos):
        raise ValueError("invalid EEF position")
    xyz = [float(x) - o for x, o in zip(pos, _active.get().OFFSET, strict=True)]
    # Preserve a floating numpy vector without requiring numpy in the guest.
    if hasattr(pos, "astype"):
        vector = pos.astype(float, copy=True)
        vector[:] = xyz
        xyz = vector
    return dict(pos=xyz, quat=s["quat"], opening=s["opening"], images=s["images"])


def ray(u, v):
    # Both raw OpenGL image axes have already been reversed by the adapter.
    current = _active.get()
    x, y = (0.5 - u / 999) * current.SPAN, (0.5 - v / 999) * current.SPAN
    return tuple(r[0] * x + r[1] * y - r[2] for r in current.ROT)


def locate(u, v, height):
    """Intersect the requested 0..999 image point with a desk-relative mm plane."""
    d = ray(u, v)
    if not all(isfinite(n) for n in (*d, height)) or d[2] >= -1e-6:
        raise ValueError("invalid projection ray")
    camera = _active.get().CAM
    scale = (height / 1000 - camera[2]) / d[2]
    return tuple(c + scale * r for c, r in zip(camera, d, strict=True))


def locate_mm(u, v, height):
    return [round(x * 1000) for x in locate(u, v, height)]
