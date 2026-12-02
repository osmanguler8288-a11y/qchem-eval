#!/usr/bin/env python
"""严重度分级 + 适用域界定 + 「模型是否只是规则」的检验。

回答三个问题（对应 `docs/下一步实验计划_v0.2.md`）：

  1. 33 条正例按严重度怎么分？A 拓扑 / B 数值重（dev>100%）/ C 数值临界（20–40%）。
  2. 换成「严重 = A+B」当目标，各排序的前 k 个抓到几条严重问题、几个真问题分子？
  3. LR(A1) 与「键长降序」到底是不是同一件事？

## 为什么要单开

`topk_tasks.py` 把 33 条正例一视同仁，只问「覆盖多少条」。但 `dev=0.21` 的
临界噪声和「丢失一个 BCP」在物理上完全不是一回事，混在一起会让结论来回翻。
本脚本把目标换成「严重条数」，并额外给出「前 k 个里有几个分子真有严重问题」
——后者才是复核时的决策语言（一个分子只查一次）。

## 适用域

21 条严重问题全部落在 C–Ti（19）与 I–Ti（2）；而 S–Ti 的键长下限 2.46 Å
比 C–Ti 的上限 2.54 Å 差不多, P–Ti 那根 2.61 Å 是全库最长。所以按绝对键长
排序时 8 根 S/P 配位键必然霸榜，全是干净键。

剔除含 Ti–S / Ti–P 的分子后（22 个分子），严重条数 21 一条没丢——说明这 4 个
分子对目标零贡献，纯粹是噪声源。剔除后纯键长降序前 6 = 13 条严重、6/6 分子。

注意这是**事后发现**，剔除依据必须是元素对（化学先验），不能是「模型在这几个
分子上表现差」，否则就是拿测试集挑子集。脚本把两种口径都打印出来对照。

用法：
    python severity_topk.py                    # 默认 26 分子 + 22 分子子域
    python severity_topk.py --boot 4000        # 重采样次数
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import budget_tracks as bt  # noqa: E402
import miss_audit as ma  # noqa: E402
import ml_baseline as mb  # noqa: E402
import two_track as tt  # noqa: E402

# 严重度阈值。C 类的下限就是 label_verdict 判 bad 的阈值，上限取 40%：
# 40% 以上的只剩 0.40 / 2.11 / 3.83 三条，归入 B。
DEV_C_LO = 0.20
DEV_C_HI = 0.40

# 适用域的分流依据：这两类元素对是强给体配位，键长天然长，且 21 条严重里
# 一条都不在这里。按元素对分流符合化学先验，不是在测试集上挑分子。
EXCLUDE_PAIRS = ("S-Ti", "P-Ti")

KS = (3, 6, 13)


def grade(u):
    """三级严重度。返回 'A' / 'B' / 'C' / None。"""
    if not u["bad"]:
        return None
    if u["kind"] == "拓扑":
        return "A"
    d = abs(u["rel_dev"]) if u["rel_dev"] is not None else 0.0
    return "B" if d > DEV_C_HI * 2.5 else "C"


def load(units_csv, audit_csv, verdict_csv, relabel_csv):
    uncertain = ma.load_uncertain(relabel_csv) if os.path.exists(relabel_csv) else None
    units, dropped = ma.load_all(units_csv, audit_csv, verdict_csv,
                                 strict=False, uncertain=uncertain)
    for u in units:
        u["sev"] = grade(u)
    return units, dropped, uncertain


def scores(units):
    """三套打分：纯键长（零训练）、两个 LOGO 模型。"""
    af = mb.load_atomforce(os.path.join(HERE, "eqv2_stats", "atomforce.json"))
    y = np.array([1 if u["bad"] else 0 for u in units])
    groups = np.array([u["mol_id"] for u in units])
    r = np.array([u["r_mlip"] if u["r_mlip"] == u["r_mlip"] else 3.0 for u in units], float)
    rel = np.array(mb._rel_len(units), float)
    absrel = np.abs(rel - 1.0)

    out = {
        "rule:len（纯 r）": r,
        "rule:len+relabs": (rankdata(r) + rankdata(absrel)) / 2.0,
    }
    for code in ("A1", "A2"):
        cols = bt.FEATURE_SETS[code][0]
        out[f"LR({code} = {'+'.join(cols)})"] = tt.logo_scores(
            tt.design(units, af, cols), y, groups, seeds=ma.SEEDS)
    return out


def mol_index(units):
    idx = {}
    for i, u in enumerate(units):
        idx.setdefault(u["mol_id"], []).append(i)
    return idx, sorted(idx)


def mol_score(vec, idx, mols):
    return {m: float(max(vec[i] for i in idx[m])) for m in mols}


def topk_stats(units, idx, ms, k):
    """前 k 个分子里：严重条数、临界条数、有严重问题的分子数。"""
    order = sorted(ms, key=lambda m: (-ms[m], m))[:k]
    jj = [j for m in order for j in idx[m]]
    return {
        "sev": sum(1 for i in jj if units[i]["sev"] in ("A", "B")),
        "crit": sum(1 for i in jj if units[i]["sev"] == "C"),
        "mol": sum(1 for m in order if any(units[i]["sev"] in ("A", "B") for i in idx[m])),
        "order": order,
    }


def report(title, units, sc, total_sev):
    idx, mols = mol_index(units)
    print(f"\n{'=' * 92}")
    print(f"{title}")
    print(f"单元 {len(units)}｜分子 {len(mols)}｜严重(A+B) {total_sev}｜"
          f"临界(C) {sum(1 for u in units if u['sev'] == 'C')}")
    print("=" * 92)

    ms_of = {name: mol_score(v, idx, mols) for name, v in sc.items()}

    # oracle：按分子内坏记录数降序，代表「名单长度固定时的真实上界」
    nbad = {m: sum(1 for i in idx[m] if units[i]["bad"]) for m in mols}
    for k in KS:
        print(f"\n-- 前 {k} 个分子")
        print("| 排序方式 | 严重 ｜ 有严重问题分子 | 临界 |")
        print("|---|---|---:|")
        for name, ms in ms_of.items():
            s = topk_stats(units, idx, ms, k)
            print(f"| {name} | {s['sev']} ｜ {s['mol']}/{k} | {s['crit']} |")
        order = sorted(mols, key=lambda m: (-nbad[m], m))[:k]
        jj = [j for m in order for j in idx[m]]
        sev = sum(1 for i in jj if units[i]["sev"] in ("A", "B"))
        crit = sum(1 for i in jj if units[i]["sev"] == "C")
        mmol = sum(1 for m in order if any(units[i]["sev"] in ("A", "B") for i in idx[m]))
        print(f"| oracle（按坏记录数） | {sev} ｜ {mmol}/{k} | {crit} |")

    # 前 6 名明细，用来肉眼确认误报长什么样
    for name in ("rule:len（纯 r）", "rule:len+relabs"):
        if name not in sc:
            continue
        s = topk_stats(units, idx, ms_of[name], 6)
        print(f"\n  {name} 前 6：")
        for m in s["order"]:
            i = max(idx[m], key=lambda i: sc[name][i])
            u = units[i]
            dev = "—" if u["rel_dev"] is None else f"{u['rel_dev']:+.2f}"
            print(f"    {m:8s} {str(u['bond']):10s} {str(u['elem_pair']):6s} "
                  f"r={u['r_mlip']} dev={dev} sev={u['sev']}")
    return ms_of


def dominance(units, sc):
    """检验：LR(A1) 与纯键长降序是不是同一个排序。"""
    r = sc["rule:len（纯 r）"]
    print(f"\n{'=' * 92}")
    print("「模型」与纯键长排序的一致性")
    print("=" * 92)
    for name in sc:
        if not name.startswith("LR"):
            continue
        rho = spearmanr(sc[name], r).correlation
        o1 = np.argsort(-sc[name], kind="stable")
        o2 = np.argsort(-r, kind="stable")
        print(f"  {name:22s} vs 纯 r：Spearman={rho:.4f}  逐位一致={np.mean(o1 == o2):.1%}")
    print("\n  说明：单特征线性模型 + 单调正系数 ⇒ 排序必然与特征同序。"
          "\n        所以 LR(A1) 不是「模型」，它就是一条键长规则。")


def bootstrap(units, sc, n=2000, seed=0, k=6):
    """分子重采样，看两条排序的前 k 严重条数差是否稳定。"""
    idx, mols = mol_index(units)
    a_name = "rule:len（纯 r）"
    b_name = "rule:len+relabs"
    if a_name not in sc or b_name not in sc:
        return
    ma_, mb_ = mol_score(sc[a_name], idx, mols), mol_score(sc[b_name], idx, mols)
    sev = {m: sum(1 for i in idx[m] if units[i]["sev"] in ("A", "B")) for m in mols}

    def top6(ms, subset):
        order = sorted(subset, key=lambda m: (-ms[m], m))[:k]
        return sum(sev[m] for m in order)

    rng = np.random.default_rng(seed)
    a, b = [], []
    for _ in range(n):
        sub = list({int(x) for x in rng.integers(0, len(mols), len(mols))})
        sub = [mols[i] for i in sub]
        if len(sub) < 8:
            continue
        a.append(top6(ma_, sub))
        b.append(top6(mb_, sub))
    a, b = np.array(a), np.array(b)
    d = a - b
    print(f"\n{'=' * 92}")
    print(f"bootstrap（{n} 次分子重采样，前 {k} 严重条数）")
    print("=" * 92)
    for tag, v in ((a_name, a), (b_name, b)):
        print(f"  {tag:22s} 中位 {np.median(v):.0f} "
              f"[{np.percentile(v, 2.5):.0f}, {np.percentile(v, 97.5):.0f}]")
    print(f"  {'差值':22s} 中位 {np.median(d):+.0f} "
          f"[{np.percentile(d, 2.5):+.0f}, {np.percentile(d, 97.5):+.0f}]  "
          f"P(纯r 更好)={np.mean(d > 0):.2f}")
    print("  区间跨 0 时只能写「方向性」，不能写「显著」。")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out_v2", "units.csv"))
    ap.add_argument("--audit", default=os.path.join(HERE, "eval_out_v2", "audit_topo.csv"))
    ap.add_argument("--verdict", default=os.path.join(HERE, "eval_out_v2", "label_verdict.csv"))
    ap.add_argument("--relabel", default=os.path.join(HERE, "eval_out_v2", "label_relabel_deep.csv"))
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap 次数，0 关闭")
    args = ap.parse_args(argv[1:])

    units, dropped, uncertain = load(args.units, args.audit, args.verdict, args.relabel)
    print(f"单元 {len(units)}｜剔除 {len(dropped)}｜"
          f"待定标签 {len(uncertain) if uncertain else 0} 条不计入正例")

    from collections import Counter
    c = Counter(u["sev"] for u in units if u["bad"])
    print(f"三级严重度：A 拓扑 {c['A']}（{len({u['mol_id'] for u in units if u['sev'] == 'A'})} 分子）"
          f"｜B 数值重 {c['B']}｜C 数值临界 {c['C']}"
          f"（{len({u['mol_id'] for u in units if u['sev'] == 'C'})} 分子）")

    # 元素对明细：这张表直接说明为什么会误报
    print("\n元素对分布（严重 = A+B）：")
    print("| 元素对 | 单元数 | r 范围 (Å) | 严重 | 临界 |")
    print("|---|---:|---|---:|---:|")
    for ep, n in Counter(u["elem_pair"] for u in units).most_common():
        sub = [u for u in units if u["elem_pair"] == ep]
        rs = [u["r_mlip"] for u in sub if u["r_mlip"] == u["r_mlip"]]
        sev = sum(1 for u in sub if u["sev"] in ("A", "B"))
        crit = sum(1 for u in sub if u["sev"] == "C")
        print(f"| {ep} | {n} | {min(rs):.2f}–{max(rs):.2f} | {sev} | {crit} |")

    # 口径一：全部分子
    sc = scores(units)
    total = sum(1 for u in units if u["sev"] in ("A", "B"))
    report("口径一：全部分子", units, sc, total)
    dominance(units, sc)

    # 口径二：剔除含 Ti–S / Ti–P 配位的分子
    out_mol = {u["mol_id"] for u in units if u["elem_pair"] in EXCLUDE_PAIRS}
    print(f"\n\n{'#' * 92}")
    print(f"# 口径二：适用域（剔除含 {EXCLUDE_PAIRS[0]} / {EXCLUDE_PAIRS[1]} 配位的分子）")
    print(f"# 被剔除：{'、'.join(sorted(out_mol))}（{len(out_mol)} 个）")
    print("#" * 92)
    keep = [u for u in units if u["mol_id"] not in out_mol]
    kept_sev = sum(1 for u in keep if u["sev"] in ("A", "B"))
    print(f"\n剔除后严重条数 {kept_sev} / 剔除前 {total}"
          f"（{'一条没丢' if kept_sev == total else '有正例被剔除，需重新审视分流依据'}）")
    sc2 = scores(keep)
    report("口径二：22 分子子域", keep, sc2, kept_sev)
    if args.boot:
        bootstrap(keep, sc2, n=args.boot)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
