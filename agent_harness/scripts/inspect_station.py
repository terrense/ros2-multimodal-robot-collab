"""Read-only checks for a public station. No simulation, inference or network."""

import argparse
import importlib
import json
from hashlib import file_digest
from pathlib import Path

from agent_harness.manipulation import protocol, rig


def describe(profile):
    plane, camera, wxyz = rig.PROFILES[profile]
    return dict(
        profile=profile,
        camera_position_m=camera,
        camera_wxyz=wxyz,
        plane_origin_m=plane,
        fovy_degrees=45,
        limits_mm=rig.LIMITS,
        sensors=["front_rgb_uint8_256", "wrist_rgb_uint8_256", "eef_m", "eef_xyzw", "gap_m"],
        actions=protocol.BOUNDS,
        action_units="integer, millimetres, degrees, pixels normalized to [0,999], ticks",
        confirmation="measure pose, aperture and images after commands",
        limitations=["no contact sensor", "no measured depth", "no object identity sensor"],
    )


def verify_weights(folder, hashes):
    checks = {}
    for filename, expected in hashes.items():
        try:
            with (folder / filename).open("rb") as f:
                checks[filename] = (
                    "ok" if file_digest(f, "sha256").hexdigest() == expected else "mismatch"
                )
        except OSError:
            checks[filename] = "unreadable"
    return checks


def inspect(profile, weights=None):
    modules = ["numpy", "scipy.spatial.transform", "cv2", "PIL.Image"]
    if weights is not None:
        modules.extend(["onnxruntime", "tokenizers"])
    results = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
            if (
                name == "onnxruntime"
                and "CPUExecutionProvider" not in module.get_available_providers()
            ):
                results[name] = "no CPU provider"
            else:
                results[name] = "ok"
        except (OSError, ImportError, AttributeError, RuntimeError) as exc:
            results[name] = type(exc).__name__
    confirmed = all(x == "ok" for x in results.values())
    assets = None
    if weights is not None and confirmed:
        from agent_harness.manipulation.semantic import FILES

        assets = verify_weights(weights, FILES)
        confirmed = all(x == "ok" for x in assets.values())
    return dict(
        station=describe(profile),
        imports=results,
        clip_requested=weights is not None,
        assets=assets,
        offline_checks_passed=confirmed,
        unchecked=["live calibration", "model inference", "policy isolation", "hardware safety"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(rig.PROFILES), required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    report = inspect(args.profile, args.weights)
    print(json.dumps(report, indent=2))
    return int(not report["offline_checks_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
