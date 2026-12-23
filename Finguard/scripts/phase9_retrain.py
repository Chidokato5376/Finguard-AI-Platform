"""FA 2.0 Phase 9 — train lại GBDT M2s theo thời gian (rolling) và kiểm chứng trên LI-Medium.

    python -X utf8 scripts/phase9_retrain.py prepare                # ma trận HI-Medium train+val (memmap)
    python -X utf8 scripts/phase9_retrain.py run --seeds 1,2,3      # các mô hình theo mốc thời gian
    python -X utf8 scripts/phase9_retrain.py li --seeds 1,2,3       # LI-Medium: học train, chấm val
    python -X utf8 scripts/phase9_retrain.py report

Giao thức: reports/phase_09_retrain/protocol.md (ghi TRƯỚC khi có kết quả). KHÔNG đọc tập test nào.
Điểm từng mô hình được ghi ra ngay nên chạy lại cùng lệnh là chạy tiếp.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import phase3_benchmark as P3  # noqa: E402
from src.data.scenarios.store import read_split  # noqa: E402

HI, LI = ROOT / "data/processed_hi_medium", ROOT / "data/processed_li_medium"
OUT = ROOT / "reports/phase_09_retrain"
SCORES = OUT / "scores"
CACHE = ROOT / "data/phase9_cache"
MODELS = ROOT / "models/fa2_phase9"
# Danh sách cột lấy từ file lưu cùng điểm Phase 8, KHÔNG từ P3.gbdt_sets(): hàm đó đọc prototype/bundle/results.json,
# mà gói web đã chuyển sang 42 cột nên "28 cột gốc" của nó không còn đúng.
_P8 = ROOT / "reports/phase_08_validation/scores/val/seed1"
FEATS, FEATS_M0S = (json.loads((_P8 / f"{n}.json").read_text(encoding="utf-8"))["features"] for n in ("G_M2s", "G_M0s"))
assert len(FEATS) == len(set(FEATS)) == 42 and len(FEATS_M0S) == 28 and set(FEATS_M0S) < set(FEATS)
DAY = 86400
BUDGET = {"critical": 1726 / 2301773, "medium": 7159 / 2301773}   # ngân sách 🔴/🟡 đã dùng trên val-báo-cáo
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("phase9")


def ts(s: str) -> int:
    return int(pd.Timestamp(s).timestamp())


T = {d: ts(f"2022-09-{d:02d}") for d in range(1, 17)}
BLOCKS = {"E1": (T[9], T[10]), "E2": (T[10], T[12]), "E3": (T[12], T[13]), "E4": (T[13], T[14]), "E5": (T[14], T[16])}
# chiến lược -> khối -> (đầu, cuối) của dữ liệu huấn luyện, [đầu, cuối)
PLAN = {
    "co_dinh": {b: (0, T[9]) for b in BLOCKS},
    "mo_rong": {b: (0, s) for b, (s, _) in BLOCKS.items()},
    "cua_so_5n": {b: (s - 5 * DAY, s) for b, (s, _) in BLOCKS.items() if b != "E1"},
    "co_dinh_tre2n": {b: (0, T[7]) for b in BLOCKS},
    "mo_rong_tre2n": {b: (0, s - 2 * DAY) for b, (s, _) in BLOCKS.items()},
}


def new_model(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", early_stopping=False, random_state=seed)


def seconds(x: pd.Series) -> np.ndarray:
    return pd.to_datetime(x).dt.as_unit("s").astype("int64").to_numpy()


def build_matrix(folder: Path, splits, name: str) -> None:
    """X (float32, memmap) + y, t, tài khoản, cờ val — xếp theo thời gian."""
    if (CACHE / f"{name}_meta.npz").exists():
        log.info("Đã có ma trận %s", name)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = ["label", "eval_universe", "timestamp", "account_id"]
    parts = []
    for s in splits:
        m = read_split(folder / f"amlworld_{s}.parquet", meta)
        parts.append(pd.DataFrame({"y": m["label"].astype(bool), "u": m["eval_universe"].fillna(True).astype(bool),
                                   "t": seconds(m["timestamp"]), "a": pd.util.hash_array(m["account_id"].astype(str).to_numpy()),
                                   "val": s == "val"}))
    d = pd.concat(parts, ignore_index=True)
    order = np.argsort(d["t"].to_numpy(), kind="stable")
    order = order[d["u"].to_numpy()[order]]
    x = np.lib.format.open_memmap(CACHE / f"{name}_x.npy", "w+", np.float32, (len(order), len(FEATS)), fortran_order=True)
    for j, f in enumerate(FEATS):
        x[:, j] = np.concatenate([read_split(folder / f"amlworld_{s}.parquet", ["label", f])[f].to_numpy(np.float32) for s in splits])[order]
    x.flush()
    np.savez(CACHE / f"{name}_meta.npz", y=d["y"].to_numpy()[order], t=d["t"].to_numpy()[order],
             a=d["a"].to_numpy()[order], val=d["val"].to_numpy()[order])
    log.info("Ma trận %s: %d dòng, %d dương", name, len(order), int(d["y"].to_numpy()[order].sum()))


def load_hi():
    z = np.load(CACHE / "hi_meta.npz")
    return np.load(CACHE / "hi_x.npy", mmap_mode="r"), z["y"], z["t"], z["a"], z["val"]


def fit(x, y, lo, hi, seed):
    t0 = time.monotonic()
    m = new_model(seed).fit(np.asarray(x[lo:hi]), y[lo:hi])
    return m, time.monotonic() - t0


def score(m, x, lo, hi) -> np.ndarray:
    return m.predict_proba(np.asarray(x[lo:hi]))[:, 1].astype(np.float32)


def val_half(val, t) -> tuple[int, int]:
    """val-báo-cáo = nửa sau (theo thời gian) của val, đúng định nghĩa Phase 8."""
    idx = np.flatnonzero(val)
    return int(idx[len(idx) // 2]), int(idx[-1]) + 1


def cmd_prepare(_):
    build_matrix(HI, ("train", "val"), "hi")


def cmd_run(args):
    import joblib

    x, y, t, _, val = load_hi()
    cut = lambda s: int(np.searchsorted(t, s))  # noqa: E731
    n_val0, n_end = val_half(val, t)
    jobs: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
    for strat, per in PLAN.items():
        for b, (lo, hi) in per.items():
            jobs.setdefault((cut(lo), cut(hi)), []).append((f"{strat}.{b}", cut(BLOCKS[b][0]), cut(BLOCKS[b][1])))
    jobs.setdefault((0, n_val0), []).append(("hoc_them_val_chon.VBC", n_val0, n_end))
    for seed in [int(s) for s in args.seeds.split(",")]:
        d = SCORES / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        for (lo, hi), outs in jobs.items():
            if all((d / f"{n}.npy").exists() for n, _, _ in outs):
                continue
            m, sec = fit(x, y, lo, hi, seed)
            for n, a, b in outs:
                np.save(d / f"{n}.npy", score(m, x, a, b))
            if any(n.startswith("hoc_them") for n, _, _ in outs):
                (MODELS / f"seed{seed}").mkdir(parents=True, exist_ok=True)
                joblib.dump(m, MODELS / f"seed{seed}/M2s_train_val_chon.joblib", compress=3)
            with open(OUT / "fits.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"seed": seed, "lo": lo, "hi": hi, "rows": hi - lo, "pos": int(y[lo:hi].sum()),
                                    "fit_seconds": round(sec, 1), "outs": [n for n, _, _ in outs]}) + "\n")
            log.info("seed %d [%d:%d] học %.0f s → %s", seed, lo, hi, sec, ", ".join(n for n, _, _ in outs))


def cmd_li(args):
    import joblib

    build_matrix(LI, ("train", "val"), "li")
    z = np.load(CACHE / "li_meta.npz")
    x, y, val = np.load(CACHE / "li_x.npy", mmap_mode="r"), z["y"], z["val"]
    n0, n1 = int(np.flatnonzero(val)[0]), len(y)
    assert val[n0:].all()
    m0s = [FEATS.index(f) for f in FEATS_M0S]
    for seed in [int(s) for s in args.seeds.split(",")]:
        d = SCORES / f"li_seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "M2s_tu_HI.npy").exists():
            m = joblib.load(ROOT / f"models/fa2_phase8/HI-Medium/seed{seed}/G_M2s.joblib")
            np.save(d / "M2s_tu_HI.npy", score(m, x, n0, n1))
        if not (d / "M2s_hoc_LI.npy").exists():
            m, sec = fit(x, y, 0, n0, seed)
            np.save(d / "M2s_hoc_LI.npy", score(m, x, n0, n1))
            log.info("LI seed %d M2s học %.0f s", seed, sec)
        if not (d / "M0s_hoc_LI.npy").exists():
            t0 = time.monotonic()
            m = new_model(seed).fit(np.asarray(x[:n0][:, m0s]), y[:n0])
            np.save(d / "M0s_hoc_LI.npy", m.predict_proba(np.asarray(x[n0:n1][:, m0s]))[:, 1].astype(np.float32))
            log.info("LI seed %d M0s học %.0f s", seed, time.monotonic() - t0)


# ------------------------------------------------------------------ báo cáo
def wap(y, order, w=None) -> float:
    yo = y[order].astype(np.float64)
    wo = np.ones(len(order)) if w is None else w[order]
    tp, n = np.cumsum(wo * yo), np.cumsum(wo)
    return float(np.sum(wo * yo * tp / np.maximum(n, 1e-9)) / max(tp[-1], 1e-9))


def describe(y, s) -> dict:
    o = np.argsort(-s, kind="stable")
    r = {"rows": len(y), "pos": int(y.sum()), "prauc": wap(y, o), "prauc_sklearn": P3.ap(y, s.astype(np.float64))}
    for k, share in BUDGET.items():
        n = round(share * len(y))
        tp = int(y[o[:n]].sum())
        r |= {f"{k}_n": n, f"{k}_tp": tp, f"{k}_precision": tp / n, f"{k}_recall": tp / y.sum()}
    return r


def compare(y, acc, pairs: dict, boots: int = 200) -> dict:
    """Hiệu PR-AUC (A − B) trung bình trên các seed; bootstrap Poisson theo TÀI KHOẢN GỬI, ghép cặp.

    pairs: tên -> list[(khối, y, acc, [(sA, sB) theo seed])]. Trung bình đều theo khối."""
    rng = np.random.default_rng(0)
    out = {}
    for name, blocks in pairs.items():
        prep = []
        for yb, ab, ss in blocks:
            _, code = np.unique(ab, return_inverse=True)
            prep.append((yb, code, code.max() + 1, [(np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")) for a, b in ss]))
        stat = lambda ws: np.mean([np.mean([wap(yb, oa, w) - wap(yb, ob, w) for oa, ob in os])  # noqa: E731
                                   for (yb, _, _, os), w in zip(prep, ws)])
        point = stat([None] * len(prep))
        bs = [stat([rng.poisson(1, k).astype(np.float64)[c] for _, c, k, _ in prep]) for _ in range(boots)]
        per_seed = [[wap(yb, oa) - wap(yb, ob) for oa, ob in os] for yb, _, _, os in prep]
        out[name] = {"diff": point, "ci95": [float(v) for v in np.percentile(bs, [2.5, 97.5])], "per_block_seed": per_seed}
        log.info("%s: %+.4f [%+.4f; %+.4f]", name, point, *out[name]["ci95"])
    return out


def cmd_report(args):
    res = {"blocks": {}, "val_bao_cao": {}, "li_medium": {}, "compare": {}}
    x, y, t, acc, val = load_hi()
    cut = lambda s: int(np.searchsorted(t, s))  # noqa: E731
    seeds = sorted(int(p.name[4:]) for p in SCORES.glob("seed*") if (p / "hoc_them_val_chon.VBC.npy").exists())
    res["seeds"] = seeds
    S = lambda n: [np.load(SCORES / f"seed{s}/{n}.npy") for s in seeds]  # noqa: E731
    pairs: dict[str, list] = {}
    for b, (a, e) in BLOCKS.items():
        lo, hi = cut(a), cut(e)
        yb, ab = np.asarray(y[lo:hi]), acc[lo:hi]
        got = {k: S(f"{k}.{b}") for k in PLAN if b in PLAN[k]}
        res["blocks"][b] = {k: [describe(yb, s) for s in v] for k, v in got.items()}
        if b != "E1":
            for n, (p, q) in {"mo_rong - co_dinh": ("mo_rong", "co_dinh"), "cua_so_5n - mo_rong": ("cua_so_5n", "mo_rong"),
                              "mo_rong_tre2n - co_dinh_tre2n": ("mo_rong_tre2n", "co_dinh_tre2n")}.items():
                pairs.setdefault(n, []).append((yb, ab, list(zip(got[p], got[q]))))
    # val-báo-cáo: mô hình web (train) so với học thêm val-chọn. Điểm cũ theo thứ tự file → xếp lại theo thời gian.
    lo, hi = val_half(val, t)
    m = read_split(HI / "amlworld_val.parquet", ["eval_universe", "timestamp", "label"])
    u, tv = m["eval_universe"].fillna(True).astype(bool).to_numpy(), seconds(m["timestamp"])
    o = np.argsort(tv, kind="stable")
    o = o[u[o]]
    o = o[len(o) // 2:]
    assert np.array_equal(m["label"].astype(bool).to_numpy()[o], y[lo:hi])
    old = [np.load(ROOT / f"reports/phase_08_validation/scores/val/seed{s}/G_M2s.npy")[o] for s in seeds]
    new = S("hoc_them_val_chon.VBC")
    yb = np.asarray(y[lo:hi])
    res["val_bao_cao"] = {"mo_hinh_web": [describe(yb, s) for s in old], "hoc_them_val_chon": [describe(yb, s) for s in new]}
    pairs["hoc_them_val_chon - mo_hinh_web"] = [(yb, acc[lo:hi], list(zip(new, old)))]
    if list(SCORES.glob("li_seed*/M0s_hoc_LI.npy")):
        z = np.load(CACHE / "li_meta.npz")
        v = z["val"]
        yl, al = z["y"][v], z["a"][v]
        ls = sorted(p.parent for p in SCORES.glob("li_seed*/M0s_hoc_LI.npy"))
        g = {k: [np.load(p / f"{k}.npy") for p in ls] for k in ("M2s_tu_HI", "M2s_hoc_LI", "M0s_hoc_LI")}
        res["li_medium"] = {k: [describe(yl, s) for s in q] for k, q in g.items()}
        pairs["LI: M2s - M0s (học LI)"] = [(yl, al, list(zip(g["M2s_hoc_LI"], g["M0s_hoc_LI"])))]
        pairs["LI: học LI - chuyển từ HI"] = [(yl, al, list(zip(g["M2s_hoc_LI"], g["M2s_tu_HI"])))]
    res["compare"] = compare(None, None, pairs, args.boots)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("Ghi %s", OUT / "results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "li", "report"])
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--boots", type=int, default=200)
    a = ap.parse_args()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    globals()[f"cmd_{a.cmd}"](a)
