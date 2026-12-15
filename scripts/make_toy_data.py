"""Create a tiny synthetic YOLO dataset to smoke-test the training pipeline."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE / "data" / "toy"


def main(n: int = 64, size: int = 320, seed: int = 0) -> None:
    rng = random.Random(seed)
    for split, count in (("train", n), ("val", max(8, n // 4)), ("test", max(8, n // 4))):
        (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            arr = (np.random.rand(size, size, 3) * 40 + 100).astype(np.uint8)
            img = Image.fromarray(arr)
            dr = ImageDraw.Draw(img)
            lines = []
            for _ in range(rng.randint(1, 3)):
                x1, y1 = rng.randint(0, size - 80), rng.randint(0, size - 80)
                x2, y2 = x1 + rng.randint(20, 70), y1 + rng.randint(20, 70)
                dr.line([(x1, y1), (x2, y2)], fill=(20, 20, 20), width=2)
                cx, cy = (x1 + x2) / 2 / size, (y1 + y2) / 2 / size
                bw, bh = (x2 - x1) / size, (y2 - y1) / size
                lines.append(f"{rng.randint(0, 3)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            img.save(ROOT / "images" / split / f"toy_{split}_{i:04d}.jpg", quality=90)
            (ROOT / "labels" / split / f"toy_{split}_{i:04d}.txt").write_text("\n".join(lines) + "\n")

    (ROOT / "toy.yaml").write_text(
        f"path: {ROOT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: d00\n  1: d10\n  2: d20\n  3: d40\n",
        encoding="utf-8",
    )
    print("toy dataset at", ROOT)


if __name__ == "__main__":
    main()
