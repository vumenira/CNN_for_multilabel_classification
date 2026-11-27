import numpy as np

from scoremax.blend import LABELS, decode, load_submission, sigmoid, write_submission
from scoremax.common import OUT
from scoremax.make_sub import ensemble

FAMILIES = {
    "evab": ["eva02b448:0.125", "eva02b448_m:0.25", "eva02b448_ma:0.625"],
    "evab_p3": ["eva02b448_p3m:1:r3"],
    "evab_p5": ["eva02b448_p5ma:1:r5"],
    "eval": ["eva02l448_ma:1"],
    "eval_p5": ["eva02l448_p5ma:1:r5"],
    "clipb": ["cnxb_clip384:1"],
    "clipb_p2": ["cnxb_clip384_p2m:1:r2"],
    "clipl_p5": ["cnxl_clip384_p5m:1:r5"],
    "in22k": ["cnxb384:1"],
    "in22k_p5": ["cnxb384_p5m:1:r5"],
}
CANDIDATES = {
    "A_clean_mix": (["evab", "eval", "clipb", "in22k"], {}),
    "B_all10": (list(FAMILIES), {}),
    "C_noEvaL": ([n for n in FAMILIES if not n.startswith("eval")], {}),
    "D_evab_in22k": (["evab", "evab_p3", "evab_p5", "in22k", "in22k_p5"], {}),
    "E_evab_cnx": (["evab", "evab_p3", "evab_p5", "clipb", "clipb_p2", "clipl_p5", "in22k", "in22k_p5"], {}),
    "F_all10_in22k2x": (list(FAMILIES), {"in22k": 2, "in22k_p5": 2}),
}
KNOWN = {807: "Co", 17152: "C", 335: "Db"}


def code(v):
    short = {"Cat": "C", "Dog": "D", "Moris": "m", "Motya": "o", "Biatrix": "b"}
    return "".join(short[l] for l, x in zip(LABELS, v) if x) or "-"


def specs(names, weights):
    out = []
    for n in names:
        for s in FAMILIES[n]:
            parts = s.split(":")
            parts[1] = str(float(parts[1]) * weights.get(n, 1.0))
            out.append(":".join(parts))
    return out


if __name__ == "__main__":
    reference = load_submission(OUT / "subs" / "cand_E9.csv")
    for tag, (names, weights) in CANDIDATES.items():
        _, _, test = ensemble(specs(names, weights), "prob")
        np.save(OUT / "subs" / f"logits_{tag}.npy", test)
        for t in (0.3, 0.4, 0.5):
            pred = decode(test, [0.2, 0.3, t, t, t], combos="open")
            write_submission(pred, OUT / "subs" / f"d4_{tag}_t{int(t * 100)}.csv")
            changed = np.flatnonzero((reference[:, 2:] != pred[:, 2:]).any(1))
            known = sum(code(pred[r]) == v for r, v in KNOWN.items())
            print(f"{tag:16s} thr {t}: named {pred[:, 2:].sum(0).tolist()} known {known}/3 | vs E9 {len(changed)}: " + " ".join(f"{i}:{code(reference[i])}>{code(pred[i])}" for i in changed[:12]))
