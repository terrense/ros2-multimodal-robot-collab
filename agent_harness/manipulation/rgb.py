"""Public dual-RGB front end. No instruction, object models or simulator handles."""

import io
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import rig
from .geometry3d import _wrist
from .vision import locate, project, ray

_MAX_BOX_PX = 300


def wrist_view(s, xyz):
    origin, camera = _wrist(s)
    x, y, z = camera.T @ (xyz - origin)
    if z >= -0.01:
        return -1000, -1000
    return tuple(
        np.rint(384 + np.array([x, y]) / z * (384 / math.tan(math.radians(37.5))))
        .astype(int)
        .tolist()
    )


def nonfloor(rgb):
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (sat > 62) | (lum < 108)


def split(rgb, x, y, w, h):
    # A tall merged mask may have two materials separated by a broad, nearly
    # horizontal seam. Look for a broad edge with low local texture.
    if h < 2.3 * w or w < 14:
        return None
    patch = rgb[y : y + h, x : x + w]
    c = patch[:, w // 4 : 3 * w // 4].astype(float)
    contrast = np.median(np.abs(c[4:] - c[:-4]).max(axis=2), axis=1)
    fg = nonfloor(patch)
    widths = fg.sum(axis=1)
    if np.percentile(widths[: h // 3], 50) < 0.64 * w:
        return None
    choices = []
    for j in range(round(0.93 * w), h - round(0.93 * w)):
        if contrast[j - 2] < 45:
            continue
        # Prefer a coherent face-to-face transition over printed lines.
        stripe = np.abs(c[j + 2] - c[j - 2]).max(axis=1)
        consensus = np.percentile(stripe, 20)
        rough = np.median(np.std(c[[j - 2, j + 2]], axis=1))
        choices.append((consensus - rough - 0.3 * j, j))
    return max(choices)[1] if choices and max(choices)[0] > 0 else None


def boxes(rgb):
    m = cv2.morphologyEx(nonfloor(rgb).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    rects = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if (
            min(w, h) < 15
            or max(w, h) > _MAX_BOX_PX
            or cv2.contourArea(c) < 0.32 * w * h
            or min(x, y) < 1
        ):
            continue
        if x + w >= 768 or y + h >= 768:
            continue
        seam = split(rgb, x, y, w, h)
        for a, b in [(0, seam), (seam, h)] if seam else [(0, h)]:
            f = m[y + a : y + b, x : x + w]
            ys, xs = np.where(f)
            if len(xs) < 70:
                continue
            left_edge, r = np.percentile(xs, [1, 99])
            rects.append((x + int(left_edge), y + a, int(r - left_edge + 1), b - a, b < h))
    rects.sort(key=lambda b: -b[2] * b[3])
    result = []
    for x, y, w, h, cut in rects:
        if any(
            i <= x + w / 2 < i + k and j <= y + h / 2 < j + left_edge
            for i, j, k, left_edge, _ in result
        ):
            continue
        result.append((x, y, w, h, cut))
    return sorted(result[:10], key=lambda b: b[0] + b[2] / 2)


def geometry(rgb, box):
    CAM = np.asarray(rig.CAM)
    ROT = np.asarray(rig.ROT)
    x, y, w, h, cut = box
    m = nonfloor(rgb[y : y + h, x : x + w])
    # A curved silhouette grows from a narrow cap toward a full diameter.
    rim = m[: max(3, round(0.08 * w))].mean()
    shoulder = m[min(h - 1, round(0.15 * w)) : max(round(0.15 * w) + 1, round(0.29 * w))].mean()
    cap = rim < 0.7 and shoulder > 0.71 and w > 22 and h > 0.8 * w
    u = (x + w / 2) * 999 / 768
    d = ray(u, (y + h / 2) * 999 / 768)
    scale = -d[2] / np.linalg.norm(d)
    pad = min(0.41 * h, 0.5 * w * scale)
    top = y + pad
    bottom = y + h - (0 if cut else pad)
    base = locate(u, bottom * 999 / 768, 0)
    dt = ray(u, top * 999 / 768)
    v = (top + bottom) / 2 * 999 / 768
    # Solve on the dominant horizontal component of the optical axis.
    # In a nadir view silhouette height provides no vertical baseline, even
    # away from the principal point. Below two native pixels of parallax,
    # project the ray to the datum for indexing only, never to a grasp pose.
    axis = int(np.argmax(abs(ROT[:2, 2])))
    baseline = 2 * rig.SPAN / 256
    observable = min(abs(ROT[axis, 2]), abs(dt[axis])) > baseline
    if observable:
        estimate = (CAM[2] + dt[2] * (base[axis] - CAM[axis]) / dt[axis]) * 0.5
        z = int(round(np.clip(estimate * 1000, 16, 160)))
    else:
        z = 0
    xyz = locate(round(u), round(v), z)
    # Pinch span should describe the body at contact, not a bounding box
    # spanning the widest lip/handle and the full perspective skew.
    spans = []
    for row in m[h // 3 : 2 * h // 3]:
        xs = np.flatnonzero(row)
        if len(xs) >= 2:
            spans.append(int(xs[-1] - xs[0] + 1))
    pinch = max(0.6 * w, float(np.median(spans))) if spans else w
    width = round(np.linalg.norm(ROT[:, 2] @ (CAM - xyz)) * rig.SPAN * pinch / 768 * 1000)
    kind = (
        "wide"
        if width > 115
        else ("elongated" if h > 1.9 * w else ("round_top" if cap else "compact"))
    )
    return dict(
        u=round(u),
        v=round(v),
        width_px=w,
        height_px=h,
        width_mm=width,
        xyz_mm=np.rint(xyz * 1000).astype(int).tolist(),
        z_hint_mm=z,
        kind=kind,
        split=cut,
        **({} if observable else dict(height_source="unobservable", contact_rejected=True)),
    )


def _registered_height(region):
    """Keep observed material separate from a lower, independently checked contact."""
    if region.get("height_source") != "unobservable":
        return
    region.pop("edge_hypotheses", None)
    m = region.get("measurement") or {}
    if m.get("status") != "measured":
        return
    region.update(height_source="registered_surface", xyz_mm=m["xyz_mm"], z_hint_mm=m["xyz_mm"][2])
    from .scene_geometry import comparable_contact

    contact = region.get("depth_contact")
    if not comparable_contact(region, contact):
        return
    point = rig.locate_mm(contact["u"], contact["v"], contact["height"])
    if math.dist(point[:2], m["xyz_mm"][:2]) > 5 or contact["height"] >= m["xyz_mm"][2]:
        return
    # Keep only the checked pose. The generic RGB centre and synthetic
    # angles cannot be inferred from the measurement of a visible point.
    region.update(depth_only=True, height_source="registered_contact")
    region.pop("contact_rejected", None)


def png(img):
    b = io.BytesIO()
    img.save(b, format="PNG", compress_level=2)
    return b.getvalue()


def crop(pic, rect, w):
    x, y, a, b = rect
    out = pic.crop(
        (
            max(x - a // 2, 0),
            max(y - b // 2, 0),
            min(x + a // 2, pic.width),
            min(y + b // 2, pic.height),
        )
    )
    out = ImageOps.mirror(out)
    out = out.point([round(255 * (v / 255) ** 0.65) for v in range(256)] * 3)
    return ImageOps.contain(out, (w, w), Image.Resampling.LANCZOS)


def _grid(im):
    return cv2.resize(im, (768, 768), interpolation=cv2.INTER_CUBIC)


def _wide_regions(image, grid):
    """Recover long foreground silhouettes only when the ordinary proposals are empty."""
    # A dark occluder can connect the foreground to the frame border. Keep
    # luminance and chroma components separate, without choosing a target hue.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate(
        (lab[:4], lab[-4:], lab[:, :4].transpose(1, 0, 2), lab[:, -4:].transpose(1, 0, 2))
    )
    delta = lab - np.median(border, axis=(0, 1))
    chroma = np.linalg.norm(delta[..., 1:], axis=2)
    size = len(image)
    scale = len(grid) // size
    masks = (chroma > 16, np.abs(delta[..., 0]) > 64)
    # A smooth illumination gradient can produce a convincing closed mask.
    # Require a local contrast transition along most of its actual perimeter.
    contrast = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).max(axis=2)
    result = []
    for mask in masks:
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if (
                w * scale <= _MAX_BOX_PX
                or w > 0.8 * size
                or not 1.8 <= w / h <= 6
                or min(x, y, size - x - w, size - y - h) < 3
            ):
                continue
            area = cv2.contourArea(c)
            if (
                area < 0.5 * w * h
                or area < 0.7 * cv2.contourArea(cv2.convexHull(c))
                or mask[y : y + h, x : x + w].mean() < 0.45
                or (contrast[c[:, 0, 1], c[:, 0, 0]] >= 36).mean() < 0.60
            ):
                continue
            box = (x * scale, y * scale, w * scale, h * scale, False)
            try:
                with np.errstate(divide="raise", invalid="raise"):
                    region = geometry(grid, box)
                # Check the entire visible span at the estimated height. A
                # partial silhouette is not evidence of a narrower contact.
                ends = [
                    locate(p * 999 / size, region["v"], region["z_hint_mm"]) for p in (x, x + w)
                ]
            except (ValueError, FloatingPointError):
                continue
            span = round(1000 * np.linalg.norm(ends[1] - ends[0]))
            if not 89 <= span <= 410 or not all(
                lo <= v <= hi for v, (lo, hi) in zip(region["xyz_mm"], rig.LIMITS, strict=True)
            ):
                continue
            region.update(
                kind="wide", width_mm=span, center_span_exceeds_jaw=True, wide_rgb_fallback=True
            )
            result.append((box, region))
    # Do not emit competing contact hypotheses for overlapping silhouettes.
    return sorted(result, key=lambda pair: -pair[0][2] * pair[0][3])[:1]


def observe(s):
    rgb, eye = s["images"]
    if (
        rgb.shape != eye.shape
        or rgb.shape != (256, 256, 3)
        or rgb.dtype != np.uint8
        or eye.dtype != np.uint8
    ):
        raise ValueError("expected native uint8 256-square RGB pair")
    # Filters use a 768 px processing grid. This is a resize of the same
    # sensor frames, never a second render. width_px/height_px use this grid.
    raw_eye = Image.fromarray(eye)
    raw_base = Image.fromarray(rgb)
    rgb, eye = (_grid(im) for im in (rgb, eye))
    rects = boxes(rgb)
    regions = [geometry(rgb, b) for b in rects]
    # Filter unphysical projections of overhead robot parts.
    pairs = [
        (b, r)
        for b, r in zip(rects, regions, strict=True)
        if all(abs(n) < 440 for n in r["xyz_mm"][:2])
    ]
    from .affordances import proposals

    pairs = proposals(np.asarray(raw_base), pairs, geometry)
    if s.get("depth_m") is not None:
        from .depth import add_contacts

        pairs = add_contacts(s, pairs)
    if not pairs:
        pairs = _wide_regions(np.asarray(raw_base), rgb)
    base, near = Image.fromarray(rgb), Image.fromarray(eye)
    marked = raw_base.copy()
    pen = ImageDraw.Draw(marked)
    font = ImageFont.load_default(size=21)
    marker = ImageFont.load_default(size=10)
    sheet = Image.new(
        "RGB",
        (300 * max(1, min(4, len(pairs))), 324 * max(1, math.ceil(len(pairs) / 4))),
        (19, 28, 43),
    )
    draw = ImageDraw.Draw(sheet)
    for i, ((x, y, w, h, _), r) in enumerate(pairs):
        _registered_height(r)
        r["id"] = i + 1
        a, b = round(r["u"] * 256 / 999), round(r["v"] * 256 / 999)
        pen.ellipse((a - 2, b - 2, a + 2, b + 2), outline="cyan", width=1)
        pen.text(
            (min(240, (x + w) // 3 + 1), y // 3),
            str(i + 1),
            fill="cyan",
            stroke_fill="black",
            stroke_width=1,
            font=marker,
        )
        if r.get("surface"):
            m = r["surface"]
            sx, sy = round(m["u"] * 256 / 999), round(m["v"] * 256 / 999)
            pen.rectangle((sx - 3, sy - 3, sx + 3, sy + 3), outline="#fcaa32")
        left, up = i % 4 * 300, i // 4 * 324
        draw.rectangle((left + 3, up + 3, left + 296, up + 319), fill="#22334a")
        height_label = "unknown" if r.get("height_source") == "unobservable" else f"~{r['z_hint_mm']}mm"
        draw.text(
            (left + 10, up + 4),
            f"#{i + 1}    ({r['u']}, {r['v']})   {height_label}",
            font=font,
            fill="cyan",
        )
        tile = crop(base, (x + w // 2, y + h // 2, w + 8, h + 8), 213)
        sheet.paste(tile, (left + (300 - tile.width) // 2, up + 30 + (213 - tile.height) // 2))
        cx, cy = wrist_view(s, np.array(r["xyz_mm"]) / 1000)
        if -128 <= cx < 896 and -128 <= cy < 896:
            cx, cy = int(np.clip(cx, 75, 692)), int(np.clip(cy, 75, 692))
            aux = crop(near, (cx, cy, 212, 212), 148)
            aux = aux.transpose(Image.Transpose.ROTATE_90)
            sheet.paste(aux, (left + 291 - aux.width, up + 315 - aux.height))
        draw.text((left + 12, up + 269), r["kind"], font=font, fill="white")
        draw.text((left + 12, up + 292), f"W ~{r['width_mm']}mm", font=font, fill="#d4e6fa")
    measured = nonfloor(eye[380:614, 266:502])
    pixels = round(1000 * measured.mean())
    # The two views should agree with a non-floor silhouette moving above the
    # work surface. No contact sensor, object identity or physical pose queried.
    x, y = project(s["pos"], 768)
    patch = rgb[max(y + 6, 0) : max(y + 49, 0), max(x - 23, 0) : max(x + 23, 0)]
    carried = bool(
        patch.size and nonfloor(patch).mean() > 0.4 and pixels > 240 and s["pos"][2] > 0.10
    )
    sheet = sheet.resize((sheet.width // 2, sheet.height // 2), Image.Resampling.LANCZOS)
    return dict(regions=[r for _, r in pairs], hand_pixels=pixels, carried=carried), [
        png(marked),
        png(raw_eye),
        png(sheet),
    ]


def refine(s, xyz, *, source=None):
    """Optional second-view correction at hover. Reject partial or distant fits."""
    if s["images"][1].shape != (256, 256, 3):
        return xyz
    if source is not None:
        from .stereo import refine_center

        # A failed two-view check must not fall through to a wrist-only blob
        # that may belong to a neighbour. Keep the original contact instead.
        corrected = refine_center(source, s, xyz)
        return xyz if corrected is None else corrected
    x, y, z = xyz
    top = np.array([x, y, 2 * z])
    cx, cy = wrist_view(s, top)
    if not (60 < cx < 708 and 60 < cy < 708):
        return xyz
    eye = _grid(s["images"][1])
    mask = nonfloor(eye).astype(np.uint8)
    # Only trust an isolated, compact silhouette at the chosen point.
    contours = cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[0]
    for c in contours:
        if cv2.pointPolygonTest(c, (cx, cy), False) < 0 or len(c) < 5:
            continue
        (u, v), (a, b), _ = cv2.fitEllipse(c)
        if a < 42 or b > 232 or a / b < 0.78 or cv2.contourArea(c) < 0.70 * a * b:
            continue
        # Convert residual in sensor pixels to metric XY at the estimated surface.
        C, R = _wrist(s)
        D = R @ np.array(
            [
                (384 - u) * math.tan(math.radians(37.5)) / 384,
                (384 - v) * math.tan(math.radians(37.5)) / 384,
                -1.0,
            ]
        )
        delta = (C + D * ((top[2] - C[2]) / D[2]) - top)[:2]
        if np.linalg.norm(delta) < 0.022:
            return np.r_[top[:2] + 0.55 * delta, z]
    return xyz
