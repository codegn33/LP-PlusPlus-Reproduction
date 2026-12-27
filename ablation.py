from features import *
from analyze import read, write
import methods.linear_probe_p2 as pp


class Cached:
    dtype = torch.float16

    def encode_image(self, z):
        return z


# Read the original forward's tensors at validation-selected epochs. No update changes.
def observe(*args, **kw):
    if args[0] == "The accuracy for test data is ":
        v = sys._getframe(1).f_locals
        result.update(
            full=v["logits_test"].detach().argmax(1).tolist(),
            visual=v["vision_logits_test"].detach().argmax(1).tolist(),
            epoch=v["epoch"] + 1,
        )


pp.print = observe
rows = []
for d in names:
    path = P("cache", d)
    x, y, t, order, classes = torch.load(path / "test.pt", weights_only=True)
    zero = (x.cuda() @ t.cuda()).argmax(1).cpu()
    print(d, "zero", int((zero == y).sum()), "/", len(y))
    for i in range(1, 11):
        result = {}
        (tr, ty, _), (va, vy, _) = torch.load(path / f"1_{i}.pt", weights_only=True)
        random.seed(i)
        torch.manual_seed(i)
        for train in [True, False]:
            list(
                torch.utils.data.DataLoader(
                    range(len(ty)), batch_size=256, shuffle=train, num_workers=0
                )
            )
        with (
            P("logs", f"head_{d}_{i}.log").open("w") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            pp.LinearProbe_P2(dict(cfg, dataset=d, shots=1))(
                [(tr, ty)], [(va, vy)], x.cuda(), y.cuda(), t.cuda(), Cached(), classes
            )
        old = read("PP", d, 1, i)
        assert old["pred"] == result["full"] and old["epoch"] == result["epoch"]
        full = torch.tensor(result["full"]) == y
        vis = torch.tensor(result["visual"]) == y
        rows.append(
            dict(
                dataset=d,
                seed=i,
                n=len(y),
                zero=int((zero == y).sum()),
                selected_epoch=result["epoch"],
                visual=int(vis.sum()),
                full=int(full.sum()),
                rescued=int((full & ~vis).sum()),
                harmed=int((vis & ~full).sum()),
                over_zero=int((full & (zero != y)).sum()),
                lost_zero=int((~full & (zero == y)).sum()),
            )
        )
    print(
        "visual / full",
        sum(r["visual"] for r in rows[-10:]),
        sum(r["full"] for r in rows[-10:]),
    )
write("ablation", rows)
print("30/30 original decisions reproduced at every test index")
