"""Open-vocabulary region ranking and conservative visual load continuity.

Only receives ordinary RGB arrays and measured hand pose/opening in metres.
The quantized Xenova conversion of CLIP ViT-B/32 is local and hash-pinned.
Cosines are scaled integers, not probabilities or object labels. No downloads.
"""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .vision import project

# https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523
FILES = {
    "vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
}
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _views(s):
    front, wrist = s["images"]
    for im in (front, wrist):
        if im.shape != (256, 256, 3) or im.dtype != np.uint8:
            raise ValueError("expected two 256-square RGB sensor frames")
    return front, wrist


def _crop(im, x, y, width, height):
    x, y = round(x), round(y)
    w, h = max(3, round(width / 2)), max(3, round(height / 2))
    x0, y0 = max(0, x - w), max(0, y - h)
    x1, y1 = min(256, x + w + 1), min(256, y + h + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("projection outside frame")
    return im[y0:y1, x0:x1]


def _front(front, region, pad=1.1):
    return _crop(
        front,
        region["u"] * 256 / 999,
        region["v"] * 256 / 999,
        region["width_px"] * pad / 3,
        region["height_px"] * pad / 3,
    )


def _prepare(crop):
    # Restore printed label orientation and letterbox without distorting shape.
    h, w = crop.shape[:2]
    scale = 224 / max(h, w)
    x, y = max(1, round(w * scale)), max(1, round(h * scale))
    tile = cv2.resize(crop[:, ::-1], (x, y), interpolation=cv2.INTER_CUBIC)
    pixels = np.broadcast_to(MEAN, (224, 224, 3)).copy()
    i, j = (224 - y) // 2, (224 - x) // 2
    pixels[i : i + y, j : j + x] = np.power(tile.astype(np.float32) / 255, 0.76)
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)


def _hist(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    # Keep achromatics together. Weight chromatic packaging above backgrounds.
    hsv[hsv[..., 1] < 42, 0] = 0
    h = cv2.calcHist([hsv], [0, 1, 2], None, [10, 3, 4], [0, 180, 0, 256, 0, 256])
    h[:, 1:, :] *= 2
    return h / max(1, h.sum())


def _overlap(a, b):
    return round(float(np.minimum(_hist(a), _hist(b)).sum()) * 1000)


class Semantic:
    """Pass a flat directory of the three FILES, or None for geometry-only tests."""

    def __init__(self, root):
        self.root = Path(root) if root is not None else None
        self._image = self._language = self._tok = None
        self._key = self._embeddings = None
        self._region_ids = None
        self._phrases = {}

    def _load(self):
        if self._image is not None:
            return
        for name, expected in FILES.items():
            with (self.root / name).open("rb") as stream:
                digest = sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Vision asset verification failed for {name}")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        opt.enable_cpu_mem_arena = opt.enable_mem_pattern = False

        def open_model(name):
            return ort.InferenceSession(
                str(self.root / name), opt, providers=["CPUExecutionProvider"]
            )

        self._tok = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self._tok.enable_truncation(max_length=77)
        self._language = open_model("text_model_quantized.onnx")
        self._image = open_model("vision_model_quantized.onnx")

    def _text(self, phrase):
        if phrase not in self._phrases:
            vectors = []
            for prompt in (phrase, "a close-up photo of " + phrase):
                ids = np.array([self._tok.encode(prompt).ids], np.int64)
                feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
                inputs = {t.name: feed[t.name] for t in self._language.get_inputs()}
                vectors.append(self._language.run(["text_embeds"], inputs)[0][0])
            if len(self._phrases) >= 16:
                self._phrases.clear()
            self._phrases[phrase] = _unit(_unit(np.stack(vectors)).mean(0))
        return self._phrases[phrase]

    def _encode(self, images):
        # A single crop at a time bounds the activations and prevents a new
        # distractor from changing quantization ranges of existing crops.
        return _unit(
            np.stack(
                [
                    self._image.run(
                        ["image_embeds"], {"pixel_values": np.ascontiguousarray(_prepare(im)[None])}
                    )[0][0]
                    for im in images
                ]
            )
        )

    def rank(self, s, regions, phrase):
        front, _ = _views(s)
        if not isinstance(phrase, str) or len(phrase) > 512:
            raise ValueError("expected a short text query")
        if self.root is None or not regions or not phrase.strip():
            return dict(status="uncertain", best_id=None, ranking=[], margin_milli=0)
        self._load()
        # Ensemble a tight crop, the measured extent and a little context.
        # A few pixels of uncertainty matter at low resolution. Cache only
        # immutable content hashes and features, never a label or choice.
        crops = [[_front(front, r, scale) for r in regions] for scale in (0.88, 1.0, 1.4)]
        key = tuple(
            (crop.shape, sha256(crop.tobytes()).digest()) for group in crops for crop in group
        )
        if key != self._key:
            self._embeddings = _unit(np.mean([self._encode(group) for group in crops], axis=0))
            self._key = key
        self._region_ids = tuple(r["id"] for r in regions)
        scores = self._embeddings @ self._text(phrase.strip())
        ranking = sorted(
            [
                dict(id=int(r["id"]), score_milli=round(1000 * float(v)))
                for r, v in zip(regions, scores, strict=True)
            ],
            key=lambda r: -r["score_milli"],
        )
        margin = ranking[0]["score_milli"] - ranking[1]["score_milli"] if len(ranking) > 1 else 0
        confident = ranking[0]["score_milli"] >= 190 and margin >= 6
        return dict(
            status="candidate" if confident else "uncertain",
            best_id=ranking[0]["id"] if confident else None,
            ranking=ranking,
            margin_milli=margin,
        )

    def lookalikes(self, regions, exemplar):
        """Compare only crops in the just-ranked observation."""
        if self._embeddings is None or self._region_ids != tuple(r["id"] for r in regions):
            return set()
        index = next(i for i, r in enumerate(regions) if r["id"] == exemplar)
        similarities = self._embeddings @ self._embeddings[index]
        width = regions[index]["width_mm"]
        return {
            r["id"] for r, score in zip(regions, similarities, strict=True)
            if score >= 0.94 and 0.8 * width <= r["width_mm"] <= 1.25 * width
        }

    def instance_family(self, regions, singles, scores):
        """Find repeated instances without assuming the strongest text match is one.

        Exclude duplicate outlines *before* comparing pairs. Membership needs
        direct visual support from both endpoints, never a chain of weak links.
        No extra encoder pass or long-lived object ID is needed.
        """
        if (not scores or self._embeddings is None
                or self._region_ids != tuple(r["id"] for r in regions)):
            return set()
        peak = max(scores.values())
        by_id = {
            r["id"]: r for r in singles
            if scores.get(r["id"], 0) >= max(190, peak - 32) and r["width_mm"] > 0
        }
        indices = {key: i for i, key in enumerate(self._region_ids)}
        similarities = self._embeddings @ self._embeddings.T

        def agreement(a, b):
            x, y = by_id[a], by_id[b]
            ratio = min(x["width_mm"], y["width_mm"]) / max(x["width_mm"], y["width_mm"])
            if ratio < 0.80:
                return 0
            return round(1000 * float(similarities[indices[a], indices[b]]) - 80 * (1 - ratio))

        pairs = []
        for a, x in by_id.items():
            for b, y in by_id.items():
                if b <= a or max(scores[a], scores[b]) < peak - 16:
                    continue
                if np.linalg.norm(np.subtract(x["xyz_mm"][:2], y["xyz_mm"][:2])) < 0.6 * min(
                    x["width_mm"], y["width_mm"]
                ):
                    continue
                similarity = agreement(a, b)
                if similarity >= 925:
                    pairs.append((similarity - (peak - max(scores[a], scores[b])), a, b))
        if not pairs:
            return set()
        pairs.sort(reverse=True)
        best, a, b = pairs[0]
        group = {a, b}
        for key in by_id.keys() - group:
            if min(agreement(a, key), agreement(b, key)) >= 925:
                group.add(key)
        if any(best - score < 10 and group.isdisjoint({x, y}) for score, x, y in pairs[1:]):
            return set()
        return group

    def verify(self, before, after, region, phrase=""):
        """Test whether the observed load resembles the selected pre-pick crop.

        The phrase is optional supporting evidence. A match never establishes
        an instance identity or task success. Noise or occlusion should abstain.
        """
        front0, wrist0 = _views(before)
        front1, wrist1 = _views(after)
        gap = round(float(after["opening"]) * 1000)
        z = round(float(after["pos"][2]) * 1000)
        result = dict(status="uncertain", gap_mm=gap)
        if region is None or not 5 < gap < 70 or z < region["z_hint_mm"] + 40:
            return result
        x, y = project(after["pos"], 256)
        if not (8 < x < 248 and 5 < y < 242):
            return result
        # Project the region footprint to the moving jaw. Sample the lower
        # half of the grasp, not the wrist housing immediately above it.
        w, h = max(10, region["width_px"] / 3), max(10, region["height_px"] / 3)
        ref = _front(front0, region, 0.94)
        carried = _crop(front1, x, y + min(11, 0.23 * h), w, 0.86 * h)
        vacated = _front(front1, region, 0.94)
        eye = wrist1[126:201, 89:167]
        eye0 = wrist0[126:201, 89:167]
        source_change = 1000 - _overlap(ref, vacated)
        wrist_change = 1000 - _overlap(eye, eye0)
        color = _overlap(ref, carried)
        wrist = _overlap(ref, eye)
        result.update(
            source_change=source_change,
            wrist_change=wrist_change,
            front_color=color,
            wrist_color=wrist,
        )
        if self.root is None or wrist_change < 70 or source_change < 100:
            return result
        self._load()
        a, b, c = self._encode([ref, carried, np.rot90(eye)])
        sim = round(float(max(a @ b, a @ c)) * 1000)
        result.update(similarity_milli=sim)
        if phrase.strip():
            query = self._text(phrase.strip())
            result["source_text_milli"] = round(float(a @ query) * 1000)
            result["held_text_milli"] = round(float(max(b @ query, c @ query)) * 1000)
        if max(color, wrist) < 100 and sim < 560:
            result["status"] = "mismatch"
        elif color >= 230 and wrist >= 110 and sim >= 680:
            result["status"] = "supported"
        return result
