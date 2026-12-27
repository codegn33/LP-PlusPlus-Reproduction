from features import *
import methods.linear_probe_p2 as plus, methods.linear_probe as base
import matplotlib.pyplot as plt, inspect, builtins


class Cached:
    dtype = torch.float16

    def encode_image(self, x):
        return x


class RecordLR(base.LogisticRegression):
    def predict(self, x):
        y = super().predict(x)
        if len(y) == N:
            trace.update(pred=y.tolist(), C=float(self.C))
        return y


base.LogisticRegression = RecordLR


def observe(*args, **kw):
    builtins.print(*args, **kw)
    if args[0] == "The accuracy for val data is ":
        v = sys._getframe(1).f_locals
        trace["curve"].append(
            [float(v["loss"].item()), float(v["acc"]), float(v["acc_val"])]
        )
        if not v["epoch"]:
            trace.update(
                lrw=float(v["lr_temp"]),
                lra=float(v["self"].lr_alpha),
                alpha0=float(v["final_init_alpha_mean"]),
            )
    elif args[0] == "The accuracy for test data is ":
        v = sys._getframe(1).f_locals
        trace.update(
            epoch=int(v["epoch"]) + 1,
            pred=v["logits_test"].detach().argmax(1).cpu().tolist(),
            alpha=float(v["alpha_vec"].detach().float().mean()),
        )


plus.print = observe
mode = sys.argv[1]
assert mode in ("LP", "PP")
start = time.time()
todo = [(s, k, i) for s in names for k in (1, 2, 4, 8, 16) for i in range(1, 11)]
if len(sys.argv) > 2:
    todo = todo[: int(sys.argv[2])]
for name, k, i in todo:
    tag = f"{mode}_{name}_{k}_{i}"
    file = P("results", tag + ".json")
    if file.exists():
        continue
    d = P("cache", name)
    f = d / f"{k}_{i}.pt"
    if not f.exists():
        raise FileNotFoundError(f"{f}: run python features.py first")
    test, y, text, order, classes = torch.load(d / "test.pt", weights_only=True)
    N = len(y)
    (tr, ty, paths), (va, vy, vpaths) = torch.load(f, weights_only=True)
    trace = dict(
        dataset=name,
        k=k,
        seed=i,
        method=mode,
        n=N,
        curve=[],
        nval=len(set(vpaths)),
        sha=hashlib.sha256(f.read_bytes()).hexdigest(),
    )
    random.seed(i)
    torch.manual_seed(i)
    # Advance through the same training sampler and validation loader seeds as main.py.
    for train in [True, False]:
        list(
            torch.utils.data.DataLoader(
                range(len(ty)), batch_size=256, shuffle=train, num_workers=0
            )
        )
    method = (plus.LinearProbe_P2 if mode == "PP" else base.LinearProbe)(
        dict(cfg, dataset=name, shots=k)
    )
    with (
        P("logs", tag + ".log").open("w") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        t = time.time()
        loss, acc = method(
            list(zip(tr.split(256), ty.split(256))),
            list(zip(va.split(256), vy.split(256))),
            test.cuda(),
            y.cuda(),
            text.cuda(),
            Cached(),
            classes,
        )
        trace.update(
            seconds=time.time() - t,
            accuracy=float(acc),
            correct=int((np.array(trace["pred"]) == y.numpy()).sum()),
            peakMiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        assert abs(trace["correct"] * 100 / N - acc) < 1e-6 and np.isfinite(loss)
        assert mode == "LP" or len(trace["curve"]) == 300
        plt.close("all")
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(trace, allow_nan=False))
    tmp.replace(file)
    print(
        time.strftime("%H:%M:%S"),
        tag,
        trace["correct"],
        N,
        round(acc, 4),
        round(trace["seconds"], 2),
        round(time.time() - start, 2),
        flush=True,
    )
