# SPDX-License-Identifier: MIT
"""Reproduce the frozen XY comparison offline, using one RUA Core checkout."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(name, data, expected):
    actual = digest(data)
    if actual != expected:
        raise RuntimeError(f"{name} SHA-256 mismatch, got {actual}, expected {expected}")
    return actual


def estimator(core, fingerprint):
    module = core / "agent_harness" / "manipulation" / "plane_rgb.py"
    return verify("plane_rgb.py", module.read_bytes().replace(b"\r\n", b"\n"), fingerprint)


def worker(core, fingerprint, options):
    """Consume only camera packets plus the fixed measurement options."""
    estimator(core, fingerprint)
    sys.path.insert(0, str(core))
    from agent_harness.manipulation import plane_rgb

    if Path(plane_rgb.__file__).resolve() != core / "agent_harness/manipulation/plane_rgb.py":
        raise RuntimeError("estimator imported from unexpected location")
    for line in sys.stdin.buffer:
        packet = json.loads(line)
        if set(packet) != {"image", "K", "world_T_camera", "plane_z_m"}:
            raise ValueError("unexpected input fields")
        b = np.frombuffer(base64.b64decode(packet.pop("image"), validate=True), np.uint8)
        rgb = cv2.cvtColor(cv2.imdecode(b, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        try:
            m = plane_rgb.measure_color(rgb, **packet, **options)
            result = dict(
                center=m["center_m"],
                arc="arc_support_deg" in m,
                strip="occlusion_radius_m" in m,
                size=m["size_m"],
                yaw=m["yaw_rad"],
            )
        except ValueError as exc:
            result = {"reject": str(exc)}
        print(json.dumps(result, allow_nan=False))


def measure(core, source_hash, options, payload):
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "WINDIR")}
    with tempfile.TemporaryDirectory() as tmp:
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            TEMP=tmp,
            TMP=tmp,
            TMPDIR=tmp,
        )
        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(SCRIPT),
            "--worker",
            str(core),
            source_hash,
            json.dumps(options),
        ]
        reply = subprocess.run(
            cmd, cwd=tmp, input=payload, env=env, stdout=subprocess.PIPE, timeout=180, check=True
        )
    return reply.stdout.splitlines()


def score(output, xy_m, tolerance):
    if xy_m is None:
        return dict(passed="reject" in output, error_mm=None)
    if "reject" in output:
        return dict(passed=False, error_mm=None)
    error = float(1000 * np.linalg.norm(np.subtract(xy_m, output["center"][:2])))
    return dict(passed=error <= tolerance, error_mm=error)


def tally(rows):
    pairs = [(r["default"]["passed"], r["cap_4mm"]["passed"]) for r in rows]
    return [
        len(pairs),
        sum(a for a, _ in pairs),
        sum(b for _, b in pairs),
        sum(not a and b for a, b in pairs),
        sum(a and not b for a, b in pairs),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=HERE.parents[2])
    parser.add_argument("--cases", type=Path, help="Create a new JSONL file of labels and outcomes")
    args = parser.parse_args()
    core = args.core.resolve(strict=True)
    sys.path.insert(0, str(HERE))
    from scenes import generate

    protocol = json.loads((HERE / "protocol.json").read_bytes())
    expected = protocol["sha256"]
    hashes = {"plane_rgb.py": estimator(core, expected["plane_rgb.py"])}
    payload, labels = generate(protocol)
    hashes["images"] = verify("images", payload, expected["images"])
    answers = json.dumps(labels, separators=(",", ":")).encode()
    hashes["labels"] = verify("labels", answers, expected["labels"])
    rows = [dict(index=i, group=g, xy_m=xy) for i, (g, xy) in enumerate(labels)]
    for name, variant in protocol["variants"].items():
        options = protocol["shared"] | variant
        lines = measure(core, hashes["plane_rgb.py"], options, payload)
        hashes[name] = verify(name, b"\n".join(lines), expected[name])
        for row, line in zip(rows, lines, strict=True):
            output = json.loads(line)
            outcome = score(output, row["xy_m"], protocol["xy_tolerance_mm"])
            row[name] = dict(measurement=output, **outcome)

    estimator(core, hashes["plane_rgb.py"])
    counts = {g: tally(r for r in rows if r["group"] == g) for g in protocol["groups"]}
    counts["all"] = tally(rows)
    if counts != protocol["expected"]:
        raise RuntimeError(f"score mismatch, got {counts}")
    if args.cases:
        with args.cases.open("x", encoding="utf8", newline="\n") as file:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=file)
    print(
        json.dumps(
            dict(
                verified=True,
                name=protocol["name"],
                sha256=hashes,
                columns=protocol["expected_columns"],
                groups=counts,
                python=sys.version.split()[0],
                numpy=np.__version__,
                opencv=cv2.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
    else:
        main()
