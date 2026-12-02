"""nexadoc-50k papermask dataset: preflight, canonical ordering, rejection-sampled augmentation."""
from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.framing import reframe
from src.utils.preprocess import letterbox
from src.utils.size import size_wh

SPLITS = ("train", "val", "test")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_AREA = 64.0


class PreflightError(RuntimeError):
    """The dataset on disk does not match the expected contract."""


def resolve_data_root(root: str) -> Path:
    p = Path(root)
    if (p / "papermask").is_dir():
        p = p / "papermask"
    return p


def _fail(msg: str) -> None:
    raise PreflightError(msg)


def preflight(root: str, splits=SPLITS, sample: int = 0) -> dict[str, int]:
    """Check the dataset contract.

    ``sample=0`` validates every label and image, which is slow on network
    mounts (50k ``stat`` calls on Kaggle). Training uses a small sample and
    relies on the loader for the rest; ``--preflight`` uses the full scan.
    """
    base = resolve_data_root(root)
    counts: dict[str, int] = {}
    for split in splits:
        d = base / split
        if not (d / "images").is_dir():
            _fail(f"missing split directories under {base}: ['{split}']")
        labels_path = d / "labels.json"
        if not labels_path.is_file():
            _fail(f"missing {labels_path}")
        try:
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            _fail(f"{labels_path} is not valid JSON: {exc}")
        if not isinstance(labels, dict) or any(not isinstance(v, list) for v in labels.values()):
            _fail(f"{labels_path}: not a filename->corners map (legacy [{{'value':..}}] shape?)")

        # A full walk is one ``stat`` per image. On Kaggle's FUSE mount that
        # is ~50k round-trips and dominates startup, so training only checks
        # the first ``sample`` entries. ``--preflight`` keeps sample=0.
        checked = list(labels.items())
        if sample > 0:
            checked = checked[:sample]

        missing = [k for k, _ in checked if not (d / "images" / k).is_file()]
        if missing:
            _fail(f"{split}: {len(missing)} labels have no image, e.g. {missing[:5]}")

        for name, quad in checked:
            if not (isinstance(quad, list) and len(quad) == 4):
                _fail(f"{split}/{name}: expected exactly 4 points, got {len(quad) if isinstance(quad, list) else type(quad)}")
            pts = np.asarray(quad, np.float32)
            if pts.shape != (4, 2):
                _fail(f"{split}/{name}: expected shape (4,2), got {pts.shape}")
            if pts.min() < -0.001 or pts.max() > 1.001:
                _fail(f"{split}/{name}: coordinates outside [0,1]")
            if len(np.unique(pts, axis=0)) != 4:
                _fail(f"{split}/{name}: duplicate corner points")
            if _area(order_corners(pts) * 256.0) < MIN_AREA:
                _fail(f"{split}/{name}: degenerate quad (area < {MIN_AREA} px^2)")
        counts[split] = len(labels)
    return counts


def _area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _cross2(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return TL, TR, BR, BL for a convex page quad.

    The old min-sum/max-sum heuristic breaks as soon as the page is rotated
    more than ~20 degrees: the sum ranking of the top and left corners can
    swap, producing duplicate corners.  Sort cyclically around the centroid
    first, then pick the corner whose outgoing edge points right and whose
    incoming edge points up.  This is stable for the rotations and mild
    perspective in real phone photos.
    """
    pts = np.asarray(pts, np.float32)
    if pts.shape != (4, 2):
        raise ValueError("order_corners expects a (4, 2) array")
    centre = pts.mean(axis=0, keepdims=True)
    rel = pts - centre
    cyclic = pts[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]

    best_i, best_score = 0, -1e9
    for i in range(4):
        cur = cyclic[i]
        prev = cyclic[(i - 1) % 4]
        nxt = cyclic[(i + 1) % 4]
        e_prev = cur - prev
        e_next = nxt - cur
        n_prev = float(np.linalg.norm(e_prev)) + 1e-6
        n_next = float(np.linalg.norm(e_next)) + 1e-6
        # TL: top edge points +x, left edge points -y (image y grows down).
        score = (e_next[0] / n_next) - (e_prev[1] / n_prev)
        if score > best_score:
            best_i, best_score = i, score

    out = np.roll(cyclic, -best_i, axis=0)
    signed = (np.dot(out[:, 0], np.roll(out[:, 1], -1))
              - np.dot(out[:, 1], np.roll(out[:, 0], -1)))
    if signed < 0:
        out = out[[0, 3, 2, 1]]
    return out


def valid_quad(pts: np.ndarray, img_size) -> bool:
    pts = np.asarray(pts, np.float32)
    if pts.shape != (4, 2) or len(np.unique(pts, axis=0)) != 4:
        return False
    img_w, img_h = size_wh(img_size)
    if pts[:, 0].min() < 0 or pts[:, 0].max() > img_w:
        return False
    if pts[:, 1].min() < 0 or pts[:, 1].max() > img_h:
        return False
    if _area(pts) < MIN_AREA:
        return False
    # convex: all cross products share a sign
    cross = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        cross.append(_cross2(b - a, c - b))
    cross = np.array(cross)
    return bool(np.all(cross > 0) or np.all(cross < 0))


def _train_transform(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.HueSaturationValue(10, 15, 10, p=0.3),
            # std_range is a fraction of the pixel range: sqrt(10)/255 .. sqrt(30)/255,
            # i.e. the same noise the legacy var_limit=(10, 30) asked for.
            A.GaussNoise(std_range=(0.0124, 0.0215), p=0.2),
            A.Affine(rotate=(-8, 8), scale=(0.95, 1.05), shear=(-3, 3),
                     border_mode=cv2.BORDER_REPLICATE, p=0.5),
            A.Perspective(scale=(0.01, 0.03), p=0.3),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


class PaperCornerDataset(Dataset):
    def __init__(self, root: str, split: str, img_size=256,
                 augment: bool = False, seed: int = 0, repeat: int = 1,
                 framing: bool = False):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.root = resolve_data_root(root)
        self.split = split
        self.img_size = size_wh(img_size)
        self.img_w, self.img_h = self.img_size
        self.augment = augment
        self.framing = framing
        self.repeat = repeat
        self.images_dir = self.root / split / "images"
        self.labels = json.loads((self.root / split / "labels.json").read_text(encoding="utf-8"))
        self.names = sorted(self.labels)
        self.seed = seed
        self.tf = _train_transform(img_size) if augment else None
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.names) * self.repeat

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> dict:
        name = self.names[index % len(self.names)]
        path = self.images_dir / name
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"unreadable image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        corners_px = np.asarray(self.labels[name], np.float32) * np.array(
            [rgb.shape[1], rgb.shape[0]], np.float32)
        if rgb.shape[:2] != (self.img_h, self.img_w):
            # Letterbox, never squash: a non-square source keeps its geometry.
            rgb, scale, pad_x, pad_y = letterbox(rgb, self.img_size)
            corners_px = corners_px * scale + np.array([pad_x, pad_y], np.float32)

        corners = corners_px.astype(np.float32)

        if self.tf is not None:
            self._rng = np.random.default_rng([self.seed, self.epoch, index])
            aug = self._augment(rgb, corners)
            if aug is not None:
                rgb, corners = aug
            # else: 5 bad draws -> keep the clean (letterboxed) sample as-is

        corners = order_corners(corners)
        if not valid_quad(corners, self.img_size):
            raise ValueError(f"{self.split}/{name}: invalid quad after augmentation")

        x = rgb.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            "corners": torch.from_numpy(corners),
            "name": name,
        }

    def _augment(self, rgb: np.ndarray, corners: np.ndarray):
        """Return ``(image, corners)`` or ``None`` if every draw was unusable."""
        for _ in range(5):
            out = self.tf(image=rgb, keypoints=corners.tolist())
            img = out["image"]
            pts = np.asarray(out["keypoints"], np.float32)
            if self.framing:
                img, pts = reframe(img, pts, self.img_size, rng=self._rng)
            if pts.shape == (4, 2) and valid_quad(order_corners(pts), self.img_size):
                return img, pts
        return None


def build_datasets(cfg: dict) -> tuple[PaperCornerDataset, PaperCornerDataset, PaperCornerDataset]:
    data = cfg["data"]
    common = dict(root=data["root"], img_size=data["img_size"])
    train = PaperCornerDataset(split="train", augment=data["augment"],
                               framing=bool(data.get("framing", False)),
                               seed=cfg["seed"], repeat=1, **common)
    val = PaperCornerDataset(split="val", augment=False, **common)
    test = PaperCornerDataset(split="test", augment=False, **common)
    return train, val, test
