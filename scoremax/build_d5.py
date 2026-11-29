import numpy as np

from scoremax import build_d4
from scoremax.blend import decode, load_submission, write_submission
from scoremax.build_d4 import code, specs
from scoremax.common import OUT
from scoremax.make_sub import ensemble

NEW = {
    "inl_p5": ["cnxl384_in22k_p5m:1:r5"],
    "clipb_p5": ["cnxb_clip384_p5m:1:r5"],
    "evab_p5c": ["eva02b448_p5m:1:r5"],
    "in22k_p5s": ["cnxb384_p5m_s7:1:r5"],
    "inl_p5s": ["cnxl384_in22k_p5m_s7:1:r5"],
    "v2_p5": ["cnxv2b384_p5m:1:r5"],
    "vit21k_p5": ["vitb_augreg384_p5m:1:r5"],
    "inl": ["cnxl384_in22k_m:1"],
    "in22k_m": ["cnxb384_m:1"],
    "in22k_p5a": ["cnxb384_p5a:1:r5a"],
    "in22k_p5b": ["cnxb384_p5b:1:r5b"],
    "inl_p5a": ["cnxl384_in22k_p5a:1:r5a"],
    "inl_p5b": ["cnxl384_in22k_p5b:1:r5b"],
}
build_d4.FAMILIES.update(NEW)
D = ["evab", "evab_p3", "evab_p5", "in22k", "in22k_p5"]
CANDIDATES = {
    "G_D_inl": D + ["inl_p5"],
    "H_D_inl_evac": D + ["inl_p5", "evab_p5c"],
    "I_D_all_new": D + ["inl_p5", "evab_p5c", "in22k_p5s", "clipb_p5"],
    "J_in22k_only": ["in22k", "in22k_p5", "inl_p5", "in22k_p5s"],
    "K_evab_in22k_r5": ["evab", "evab_p5", "evab_p5c", "in22k", "in22k_p5", "inl_p5", "in22k_p5s"],
    "L_D_in22k_new": D + ["inl_p5", "in22k_p5s"],
    "M_in22k2x": (D + ["inl_p5", "in22k_p5s"], {"in22k": 2, "in22k_p5": 2, "in22k_p5s": 2, "inl_p5": 2}),
    "N_in22k_evabase": ["evab", "in22k", "in22k_p5", "in22k_p5s", "inl_p5"],
    "P_in21k_all": ["evab", "in22k", "in22k_p5", "in22k_p5s", "inl_p5", "inl_p5s", "v2_p5"],
    "Q_D_in21k_all": D + ["inl_p5", "in22k_p5s", "inl_p5s", "v2_p5"],
    "S_Q_base": D + ["inl_p5", "in22k_p5s", "inl_p5s", "v2_p5", "inl", "in22k_m"],
    "T_N_base": ["evab", "in22k", "in22k_p5", "in22k_p5s", "inl_p5", "inl_p5s", "inl", "in22k_m"],
    "V_Q_cross": D + ["inl_p5", "in22k_p5s", "inl_p5s", "v2_p5", "in22k_p5a", "in22k_p5b", "inl_p5a", "inl_p5b"],
    "Y_Q_cross3": D + ["inl_p5", "in22k_p5s", "inl_p5s", "v2_p5", "in22k_p5a", "inl_p5a", "inl_p5b"],
    "Z_N_cross3": ["evab", "in22k", "in22k_p5", "in22k_p5s", "inl_p5", "inl_p5s", "v2_p5", "in22k_p5a", "inl_p5a", "inl_p5b"],
    "W_N_cross": ["evab", "in22k", "in22k_p5", "in22k_p5s", "inl_p5", "inl_p5s", "in22k_p5a", "in22k_p5b", "inl_p5a", "inl_p5b"],
    "X_cross_only": ["in22k_p5a", "in22k_p5b", "inl_p5a", "inl_p5b"],
    "R_Q_vit": D + ["inl_p5", "in22k_p5s", "inl_p5s", "v2_p5", "vit21k_p5"],
}
KNOWN = {807: "Co", 17152: "C", 14108: "Co", 335: "Db", 12862: "Cmo", 12733: "Co"}


def available(name):
    return all(any((OUT / s.split(":")[0]).glob("fold*_test_ema.npy")) for s in build_d4.FAMILIES[name])


if __name__ == "__main__":
    reference = load_submission(OUT / "subs" / "d4_D_evab_in22k_t40.csv")
    for tag, names in CANDIDATES.items():
        names, weights = names if isinstance(names, tuple) else (names, {})
        names = [n for n in names if available(n)]
        if not names:
            continue
        _, _, test = ensemble(specs(names, weights), "prob")
        np.save(OUT / "subs" / f"logits_d5_{tag}.npy", test)
        for t in (0.3, 0.4, 0.5):
            pred = decode(test, [0.2, 0.3, t, t, t], combos="open")
            write_submission(pred, OUT / "subs" / f"d5_{tag}_t{int(t * 100)}.csv")
            write_submission(decode(test, [0.5, 0.5, t, t, t], combos="open"), OUT / "subs" / f"d5_{tag}_t{int(t * 100)}_cd50.csv")
            named = np.flatnonzero((reference[:, 2:] != pred[:, 2:]).any(1))
            other = int((reference[:, :2] != pred[:, :2]).any(1).sum())
            known = sum(code(pred[r]) == v for r, v in KNOWN.items())
            print(f"{tag:16s} {len(names)} fam thr {t}: named {pred[:, 2:].sum(0).tolist()} known {known}/6 | vs D: cat/dog rows {other}, named {len(named)}: " + " ".join(f"{i}:{code(reference[i])}>{code(pred[i])}" for i in named[:12]))
