from pathlib import Path as P
import csv, glob, json, hashlib, statistics as st, os, math, sys

os.chdir(P(__file__).resolve().parent)
names = ["caltech101", "dtd", "oxford_pets"]
labels = ["Caltech101", "DTD", "Oxford Pets"]
shots = [1, 2, 4, 8, 16]
# Standard LP and LP++, Huang et al., supplemental Table 6
paper = [
    [[68.88, 78.41, 84.91, 88.70, 91.14], [88.56, 89.53, 90.87, 91.84, 92.73]],
    [[29.63, 41.19, 51.72, 58.78, 64.56], [46.97, 52.44, 57.75, 62.42, 66.40]],
    [[30.62, 42.64, 55.60, 67.32, 76.23], [84.24, 85.74, 86.94, 87.71, 88.38]],
]
folders = ["caltech-101", "dtd", "oxford_pets"]


def read(m, d, k, i):
    return json.loads(P("results", f"{m}_{d}_{k}_{i}.json").read_text())


def write(name, rows):
    with open("results/" + name + ".csv", "w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def report():
    tasks = []
    rows = []
    byclass = []
    mismatch = []
    for j, d in enumerate(names):
        split = json.loads(next(P("data", folders[j]).glob("*.json")).read_bytes())
        test = split["test"]
        n = len(test)
        y = [r[1] for r in test]
        classmap = {a: b for _, a, b in test}
        for a, k in enumerate(shots):
            acc = [[], []]
            wins = losses = 0
            counters = [[0, 0, 0] for _ in classmap]
            epochs = []
            distinct = []
            for i in range(1, 11):
                pair = []
                sha = hashlib.sha256(
                    P("cache", d, f"{k}_{i}.pt").read_bytes()
                ).hexdigest()
                for h, m in enumerate(["LP", "PP"]):
                    r = read(m, d, k, i)
                    assert (
                        r["dataset"],
                        r["method"],
                        r["seed"],
                        r["k"],
                        r["n"],
                        r["sha"],
                    ) == (d, m, i, k, n, sha)
                    preds = r.pop("pred")
                    curve = r.pop("curve")
                    assert len(preds) == n
                    ok = [int(x == t) for x, t in zip(preds, y)]
                    assert (
                        sum(ok) == r["correct"]
                        and abs(r["accuracy"] - sum(ok) * 100 / n) < 1e-6
                    )
                    if h:
                        assert (
                            len(curve) == 300
                            and max(range(300), key=lambda q: (curve[q][2], q)) + 1
                            == r["epoch"]
                        )
                        epochs.append(r["epoch"])
                        distinct.append(r["nval"])
                    tasks.append(
                        dict(
                            r,
                            **{
                                q: r.get(q, "")
                                for q in ("C", "lrw", "lra", "alpha0", "alpha", "epoch")
                            },
                        )
                    )
                    pair.append(ok)
                    acc[h].append(r["accuracy"])
                for t, (x, z) in enumerate(zip(*pair)):
                    wins += z > x
                    losses += z < x
                    cnt = counters[y[t]]
                    cnt[0] += 1
                    cnt[1] += x
                    cnt[2] += z
            for c, (nt, lp, pp) in enumerate(counters):
                byclass.append(
                    dict(
                        dataset=d,
                        k=k,
                        classname=classmap[c],
                        n=nt,
                        lp=lp,
                        pp=pp,
                        delta=(pp - lp) * 100 / nt,
                    )
                )
            b, p = map(st.mean, acc)
            delta = [z - x for x, z in zip(*acc)]
            hw = 2.262157 * st.stdev(delta) / math.sqrt(10)
            rows.append(
                dict(
                    dataset=d,
                    k=k,
                    den=n * 10,
                    lp_correct=sum(round(x * n / 100) for x in acc[0]),
                    pp_correct=sum(round(x * n / 100) for x in acc[1]),
                    lp=b,
                    pp=p,
                    gain=p - b,
                    lo=p - b - hw,
                    hi=p - b + hw,
                    sd_lp=st.stdev(acc[0]),
                    sd_pp=st.stdev(acc[1]),
                    paper_lp=paper[j][0][a],
                    paper_pp=paper[j][1][a],
                    err_lp=b - paper[j][0][a],
                    err_pp=p - paper[j][1][a],
                    rescued=wins,
                    harmed=losses,
                    won=sum(x > 0 for x in delta),
                    median_epoch=st.median(epochs),
                    val_unique=st.mean(distinct),
                )
            )
            print(
                f"{d:12} {k:2} LP {b:.2f} PP {p:.2f} gain {p - b:+.2f} paper gap {p - paper[j][1][a]:+.2f}"
            )
    assert len(tasks) == 300
    write("tasks", tasks)
    write("summary", rows)
    write("classes", byclass)
    print(
        "PASS:",
        len(tasks),
        "tasks;",
        sum(r["n"] for r in tasks),
        "test decisions checked",
    )


if __name__ == "__main__":
    report()
