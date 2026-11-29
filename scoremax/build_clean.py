import numpy as np

from scoremax import build_d4, build_d5
from scoremax.blend import decode, load_submission, write_submission
from scoremax.build_d4 import code, specs
from scoremax.common import OUT
from scoremax.make_sub import ensemble

CLEAN = {
    "c1_evab_in22k": ["evab", "in22k"],
    "c2_evab_in22k_m": ["evab", "in22k", "in22k_m"],
    "c3_evab_in22k_m_inl": ["evab", "in22k", "in22k_m", "inl"],
    "c4_plus_clip_eval": ["evab", "in22k", "in22k_m", "inl", "clipb", "eval"],
    "c5_evab_only": ["evab"],
}

if __name__ == "__main__":
    reference = load_submission(OUT / "subs" / "d5_Q_D_in21k_all_t50_cd50.csv")
    for tag, names in CLEAN.items():
        _, _, test = ensemble(specs(names, {}), "prob")
        for t in (0.3, 0.4, 0.5):
            pred = decode(test, [0.5, 0.5, t, t, t], combos="open")
            write_submission(pred, OUT / "subs" / f"clean_{tag}_t{int(t * 100)}.csv")
            named = np.flatnonzero((reference[:, 2:] != pred[:, 2:]).any(1))
            other = int((reference[:, :2] != pred[:, :2]).any(1).sum())
            known = sum(code(pred[r]) == v for r, v in build_d5.KNOWN.items())
            print(f"{tag:20s} thr {t}: known {known}/6 | vs A: cat/dog rows {other}, named {len(named)}: " + " ".join(f"{i}:{code(reference[i])}>{code(pred[i])}" for i in named[:14]))
