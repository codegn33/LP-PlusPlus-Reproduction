"""Check the published run without PyTorch, model downloads or image files."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SIZES = {"caltech101": 2465, "dtd": 1692, "oxford_pets": 3669}


def rows(name):
    with (ROOT / f"reference_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent record: {label}")


def main():
    tasks = rows("tasks")
    summary = rows("summary")
    intervention = rows("ablation")
    flags = json.loads((ROOT / "correctness.json").read_text(encoding="utf8"))
    by_id = {f"{r['method']}_{r['dataset']}_{r['k']}_{r['seed']}": r for r in tasks}
    cells = {(r["dataset"], int(r["k"])): r for r in summary}
    heads = {(r["dataset"], int(r["seed"])): r for r in intervention}
    check(
        len(tasks) == len(by_id) == len(flags) == 300 and set(flags) == set(by_id),
        "task grid",
    )
    check(
        len(summary) == len(cells) == 15 and len(intervention) == len(heads) == 30,
        "summary grid",
    )
    lp = []
    pp = []
    errors = []
    wins = 0
    total = 0
    for ds, n in SIZES.items():
        for k in (1, 2, 4, 8, 16):
            cell = cells[ds, k]
            pairs = []
            rescued = harmed = 0
            for seed in range(1, 11):
                keys = [f"{method}_{ds}_{k}_{seed}" for method in ("LP", "PP")]
                a, b = (by_id[key] for key in keys)
                check(a["sha"] == b["sha"] and len(a["sha"]) == 64, keys)
                masks = []
                for key in keys:
                    r = by_id[key]
                    mask = int.from_bytes(bytes.fromhex(flags[key]), "little")
                    hit = mask.bit_count()
                    check(
                        mask.bit_length() <= n
                        and int(r["n"]) == n
                        and hit == int(r["correct"]),
                        key,
                    )
                    check(abs(100 * hit / n - float(r["accuracy"])) < 1e-6, key)
                    total += n
                    masks.append(mask)
                x, y = masks
                rescued += (y & ~x).bit_count()
                harmed += (x & ~y).bit_count()
                pairs.append((x.bit_count(), y.bit_count()))
                if k == 1:
                    h = heads[ds, seed]
                    full = int(h["full"])
                    check(
                        int(h["n"]) == n
                        and full == y.bit_count()
                        and h["selected_epoch"] == b["epoch"],
                        keys,
                    )
                    check(
                        full - int(h["visual"]) == int(h["rescued"]) - int(h["harmed"]),
                        keys,
                    )
                    check(
                        full - int(h["zero"])
                        == int(h["over_zero"]) - int(h["lost_zero"]),
                        keys,
                    )
            l, p = zip(*pairs)
            delta = [100 * (y - x) / n for x, y in pairs]
            g = mean(delta)
            margin = 2.262157 * stdev(delta) / math.sqrt(10)
            values = dict(
                den=10 * n,
                lp_correct=sum(l),
                pp_correct=sum(p),
                lp=100 * mean(l) / n,
                pp=100 * mean(p) / n,
                rescued=rescued,
                harmed=harmed,
                won=sum(d > 0 for d in delta),
                gain=g,
                lo=g - margin,
                hi=g + margin,
            )
            for field, v in values.items():
                check(abs(v - float(cell[field])) < 1e-6, (ds, k, field))
            lp.append(values["lp"])
            pp.append(values["pp"])
            wins += values["won"]
            errors.append(abs(values["pp"] - float(cell["paper_pp"])))
            print(
                f"{ds:12} K={k:2} LP {lp[-1]:.2f}% LP++ {pp[-1]:.2f}% gain {g:+.2f} pp"
            )
            if (ds, k) == ("oxford_pets", 2):
                loo = [100 * (sum(p) - v) / (9 * n) for v in p]
                print(f"  Leave-one-seed-out means: {min(loo):.2f}% to {max(loo):.2f}%")
    print(
        f"PASS: {len(tasks)} tasks, {total:,} correctness bits, {wins}/150 wins, {len(heads)} interventions"
    )
    print(
        f"LP {mean(lp):.2f}% | LP++ {mean(pp):.2f}% | gain {mean(pp) - mean(lp):+.2f} pp | LP++ MAE {mean(errors):.2f} pp"
    )


if __name__ == "__main__":
    main()
