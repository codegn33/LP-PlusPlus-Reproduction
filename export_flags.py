"""Export anonymous per-index correctness flags from a completed experiment."""

import json
from pathlib import Path
import sys


def export(root):
    masks = {}
    for dataset, folder in [
        ("caltech101", "caltech-101"),
        ("dtd", "dtd"),
        ("oxford_pets", "oxford_pets"),
    ]:
        split = next((root / "data" / folder).glob("split_zhou_*.json"))
        truth = [r[1] for r in json.loads(split.read_bytes())["test"]]
        for file in sorted((root / "results").glob(f"*_{dataset}_*_*.json")):
            task = json.loads(file.read_bytes())
            hits = bytes(int(p == t) for p, t in zip(task["pred"], truth, strict=True))
            if sum(hits) != task["correct"]:
                raise ValueError(file.name)
            flags = sum(hit << i for i, hit in enumerate(hits))
            masks[file.stem] = flags.to_bytes((len(hits) + 7) // 8, "little").hex()
    if len(masks) != 300:
        raise ValueError("Expected 300 tasks")
    Path("correctness.json").write_text(json.dumps(masks, indent=1), encoding="utf8")


if __name__ == "__main__":
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
