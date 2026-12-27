from analyze import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

mpl.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
navy = "#163851"
green = "#00766B"
rust = "#b94d21"
grey = "#52667c"


def output(fig, f):
    fig.savefig("figures/" + f + ".png", dpi=210, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(10, 4.9))
ax.set(xlim=(0, 10), ylim=(0, 5))
ax.axis("off")


def box(x, y, w, s, c=navy):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - 0.39),
            w,
            0.78,
            boxstyle="round,pad=0.04,rounding_size=.07",
            fc=c,
            ec="none",
        )
    )
    ax.text(x, y, s, ha="center", va="center", color="white", fontsize=12)


def arrow(a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.7, color=grey))


for y, ss in [
    (
        4.35,
        [
            "图像批次\nB × 3 × 224 × 224",
            "冻结 RN50\n注意力池化",
            "归一化图像特征\nF：B × 1024",
        ],
    ),
    (
        3.06,
        [
            "每类一句提示\nC × 77",
            "冻结 Transformer\n取 EOT 并投影",
            "归一化文本矩阵\nT：1024 × C",
        ],
    ),
]:
    for x, s in zip([1.4, 5, 8.6], ss):
        box(x, y, 2.68, s)
    for x in [2.8, 6.4]:
        arrow((x, y), (x + 0.8, y))
box(2.4, 1.71, 3.7, "视觉分数  FW^T + b\n学习权重 W 和偏置 b", green)
box(7.6, 1.71, 3.7, "图文相似度  FT\n按类乘以可学习系数 α", green)
ax.plot([7.22, 6.8, 6.8, 2.4, 2.4], [4.35, 4.35, 2.39, 2.39, 2.23], c=grey, lw=1.4)
arrow((2.4, 2.34), (2.4, 2.12))
arrow((6.8, 2.4), (6.8, 2.12))
arrow((8.6, 2.62), (8.6, 2.12))
box(
    5,
    0.45,
    5.8,
    "两项相加得到 B × C 分数\n训练：交叉熵　　预测：最大分数对应的类别",
    rust,
)
for x in [2.4, 7.6]:
    arrow((x, 1.29), (x, 0.87))
output(fig, "network")
rows = list(csv.DictReader(open("results/summary.csv", encoding="utf-8-sig")))
fig, axs = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
zero = {
    r["dataset"]: 100 * int(r["zero"]) / int(r["n"])
    for r in csv.DictReader(open("results/ablation.csv", encoding="utf-8-sig"))
}
for j, ax in enumerate(axs):
    vals = rows[5 * j : 5 * j + 5]
    ax.set_title(labels[j], color=navy)
    ax.set(xticks=range(5), xticklabels=shots, ylim=(20, 100), xlabel="每类训练图像数")
    ax.grid(axis="y", alpha=0.22)
    for key, c, m, lab in [
        ("lp", grey, "o", "Standard LP"),
        ("pp", green, "s", "LP++"),
    ]:
        ax.plot([float(v[key]) for v in vals], marker=m, lw=2, c=c, label=lab)
    ax.axhline(zero[names[j]], ls="--", color=rust, label="零样本 CLIP")
axs[0].set_ylabel("测试准确率（%）")
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.5, 1.1),
    ncol=3,
    frameon=False,
)
fig.tight_layout()
output(fig, "results")
r = read("PP", names[0], 1, 1)
loss, train, val = np.array(r["curve"]).T
it = np.arange(1, 301)
fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.2))
axs[0].plot(it, loss, c=navy, lw=2)
axs[0].set_ylabel("训练交叉熵")
axs[1].plot(it, train, c=grey, label="训练集")
axs[1].plot(it, val, c=green, label="验证集")
axs[1].set_ylabel("准确率（%）")
axs[1].legend(loc="center right", frameon=False)
for ax in axs:
    ax.axvline(r["epoch"], ls="--", c=rust)
    ax.set_xlabel("更新次数")
    ax.grid(alpha=0.18)
axs[0].text(38, 0.64, f"验证集选中第 {r['epoch']} 步", color=rust)
fig.tight_layout()
output(fig, "curve")
fig, ax = plt.subplots(figsize=(9.7, 3.2))
ax.axhline(85.74, c=rust, ls="--", lw=1.5, label="论文均值 85.74%")
vals = [read("PP", "oxford_pets", 2, i)["accuracy"] for i in range(1, 11)]
ax.axhline(st.mean(vals), c=navy, label=f"实测均值 {st.mean(vals):.2f}%")
ax.scatter(range(1, 11), vals, s=50, c=green, zorder=4)
ax.set(
    xticks=range(1, 11),
    ylabel="测试准确率（%）",
    xlabel="Oxford Pets，2-shot，随机种子",
    ylim=(79.8, 87.7),
)
ax.legend(ncols=2, frameon=False, loc="lower right")
ax.grid(axis="y", alpha=0.2)
output(fig, "seeds")
from PIL import Image, ImageOps

split = json.loads(next(P("data/dtd").glob("*.json")).read_bytes())["test"]
lookup = {c: n for f, c, n in split}
lp = read("LP", "dtd", 16, 1)["pred"]
pp = read("PP", "dtd", 16, 1)["pred"]
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.25))
cases = []
for ax, good in zip(axs, [True, False]):
    idx = next(
        i
        for i, (_, y, _) in enumerate(split)
        if (pp[i] == y) == good and (lp[i] == y) != good
    )
    f, y, t = split[idx]
    im = Image.open(P("data/dtd/images") / f).convert("RGB")
    ax.imshow(ImageOps.fit(im, (320, 320)))
    ax.axis("off")
    ax.set_title(
        f"真实：{t}\nLP: {lookup[lp[idx]]}   LP++: {lookup[pp[idx]]}",
        fontsize=12,
        color=navy,
    )
    cases.append([idx, f, t, lookup[lp[idx]], lookup[pp[idx]]])
print(cases)
output(fig, "cases")
P("figures/cases.json").write_text(json.dumps(cases))
for d in names:
    a = [
        r
        for r in csv.DictReader(open("results/ablation.csv", encoding="utf-8-sig"))
        if r["dataset"] == d
    ]
    print(d, {k: sum(int(r[k]) for r in a) for k in a[0] if k != "dataset"})
