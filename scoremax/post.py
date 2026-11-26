import sys

import numpy as np

from scoremax.blend import decode, diff, sigmoid, truth
from scoremax.common import LABELS, OUT

THR = [0.2, 0.3, 0.3, 0.3, 0.3]


def fold_tests(name, folds=None, kind="ema"):
    run = OUT / name
    paths = sorted(run.glob(f"fold*_test_{kind}.npy"))
    if folds is not None:
        paths = [p for p in paths if int(p.name[4]) in folds]
    return np.mean([np.load(p) for p in paths], 0), len(paths)


def named_bce(logits, labels):
    p = sigmoid(logits[:, 2:])
    eps = 1e-6
    return float(-(labels[:, 2:] * np.log(p + eps) + (1 - labels[:, 2:]) * np.log(1 - p + eps)).sum())


def proxy(arms, reference):
    ref = np.mean([fold_tests(*r)[0] if isinstance(r, tuple) else fold_tests(r)[0] for r in reference], 0)
    ref_pred = decode(ref, THR)
    print("reference positives", dict(zip(LABELS, ref_pred.sum(0).tolist())))
    for label, name, folds in arms:
        test, n = fold_tests(name, folds)
        pred = decode(test, THR)
        d = diff(ref_pred, pred)
        p = sigmoid(test)
        gray = ((p[:, 2:] >= 0.05) & (p[:, 2:] < 0.95)).sum(0).tolist()
        named_changes = sum(d["added"][l] + d["removed"][l] for l in LABELS[2:])
        print(f"{label:28s} folds {n} | named disagreements vs ref {named_changes:3d} (added {[d['added'][l] for l in LABELS[2:]]}, removed {[d['removed'][l] for l in LABELS[2:]]}) | soft BCE vs ref {named_bce(test, ref_pred):7.1f} | gray {gray}")


def pooled(full, rows, views, mode):
    out = full.copy()
    if len(rows) == 0:
        return out
    stack = np.concatenate([full[rows][None], views], 0)
    if mode == "max":
        out[rows, 2:] = stack[:, :, 2:].max(0)
    elif mode == "top2":
        out[rows, 2:] = np.sort(stack[:, :, 2:], 0)[-2:].mean(0)
    elif mode == "mean":
        out[rows, 2:] = stack[:, :, 2:].mean(0)
    return out


def crops(name, kind="ema"):
    run = OUT / name
    _, y = truth()
    folds = sorted(int(p.name[4]) for p in run.glob("fold*_test_crops.npz"))
    for mode in ("none", "mean", "top2", "max"):
        oof = np.full(y.shape, np.nan, np.float32)
        tests = []
        for k in folds:
            val_rows = np.load(run / f"fold{k}_val_rows.npy")
            val = np.load(run / f"fold{k}_val_{kind}.npy")
            test = np.load(run / f"fold{k}_test_{kind}.npy")
            if mode != "none":
                vc = np.load(run / f"fold{k}_val_crops.npz")
                tc = np.load(run / f"fold{k}_test_crops.npz")
                val = pooled(val, np.searchsorted(val_rows, vc["rows"]), vc["logits"], mode)
                test = pooled(test, tc["rows"], tc["logits"], mode)
            oof[val_rows] = val
            tests.append(test)
        done = ~np.isnan(oof).any(1)
        pred = decode(oof[done], THR)
        t = y[done]
        fn = ((pred[:, 2:] == 0) & (t[:, 2:] == 1)).sum(0).tolist()
        fp = ((pred[:, 2:] == 1) & (t[:, 2:] == 0)).sum(0).tolist()
        test = np.mean(tests, 0)
        tp = decode(test, THR)
        if mode == "none":
            base = tp
        print(f"{name} crops={mode:5s} OOF n {int(done.sum())} named BCE {named_bce(oof[done], t):6.2f} FN {fn} FP {fp} | test named {tp[:, 2:].sum(0).tolist()} changes vs none {diff(base, tp)['rows']}")
        np.save(run / f"test_crops_{mode}.npy", test)


if __name__ == "__main__":
    if sys.argv[1] == "crops":
        for name in sys.argv[2:]:
            crops(name)
