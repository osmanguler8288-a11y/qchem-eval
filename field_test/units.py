#!/usr/bin/env python3
r"""统一候选单元、缺失状态与标签 —— 评测的唯一单元表。

## 这个文件解决三种混在一起的问题

### 问题一：候选单元由谁决定

现在的表（`bonds_long.csv`）里，一个键之所以成为「一行」，是因为**它在这一侧
或那一侧的 QTAIM 结果里出现了临界点**。这有两个后果：

  · 几何上明显属于配位壳层、但两侧都没有临界点的原子对，根本不出现在表里。
    实测 R3 几何选出 52 个单元，只有 41 个进得了表 —— 另外 11 个被静默吞掉。
  · 「临界点消失」（lost）这个失效模式，反而因为参照侧有记录才被看见。也就是说
    单元集合本身依赖于参照答案，这正是复核要买的东西。

改法：单元由 `scope.py` 按**几何距离**选出，与任何一方的 QTAIM 结果无关。
表里没数值没关系，状态写清楚就行。

### 问题二：缺失状态没有被区分

原来只有 `paired / lost / new` 三种，而且 `rel_dev` 为空时 `severity()` 直接
退回 `"border"`。这一句把两件完全不同的事合并了：

  · 「偏差在 5%–20% 之间」（真的边界样本）
  · 「算不出相对偏差」（分母太小，或根本没有值）

前者该进 border 层，后者该进「无定义」并排除出分母。混在一起会让 border 层的
统计虚高，也让任何按 severity 分层的抽样都不可信。

补齐为四种状态：`paired / lost / new / absent`，加五种标签状态。

### 问题三：标签规则散落在各个下游脚本里

`rule_baseline.py` 把 lost 当 bad（对），但把 new **静默当成没问题**（错）——
`load_units()` 只判断 `status == "lost"`，new 的行 `rel_dev` 为空、`bad` 记为
False 就溜过去了。`budget_eval.py` 又各自实现了一遍。两处口径一旦分叉，
后面所有数字都不可比。

改法：标签只在这里算一次，下游一律读 `label` 列。

## 标签规则（写死，不按结果调）

| 状态 | 标签 | 理由 |
| --- | --- | --- |
| paired，\|rel_dev\| ≥ bad_from | **bad** | 偏差超阈值 |
| paired，\|rel_dev\| < bad_from | **ok** | 可用 |
| paired，\|value_ref\| < min_abs | **undefined** | 相对偏差无意义，不进分母 |
| lost（参照有临界点、MLIP 没有） | **bad** | 描述符消失，下游拿不到值 |
| new（MLIP 凭空多出临界点） | **bad** | 参照无从对齐，凭空多一个描述符 |
| absent（两侧都没有） | **undefined** | 没有描述符可算，既非好也非坏 |

**new 判 bad 是个改动**：它在物理上意味着「本来不该成键的地方成键了」，与 lost
同样是拓扑失效，必须复核。此前被当成 ok，等于把一类失效整个漏掉。

## 特征白名单

表里把原始量都存下来，另设 `feature_ok` 列标明能否当特征。判据是「复核之前拿
得到吗」：

  · 可以：`r_mlip_A`、MLIP 侧全部描述符、元素对、配位数
  · 不可以：`r_ref_A`、`dr_A`、参照侧任何描述符、`rel_dev` —— 都需要参照几何
    或参照密度，而那就是复核要买的东西

用法：
    python units.py                        # 读 scope_r3.csv + bonds_long.csv
    python units.py --desc lap_e_density
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DESC = "lap_e_density"
BAD_FROM = 0.20
MIN_ABS = 0.001

# 复核前拿得到的列。dr_A 与 value_ref / rel_dev 都不在内。
FEATURE_OK = {"r_mlip_A"}


def load_scope(path):
    """{(run_id, frozenset(标签对)): group}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["run_id"], frozenset((r["bond_a"], r["bond_b"])))] = r["group"]
    return out


def load_bonds(path, desc):
    """{(run_id, frozenset(标签对)): 行}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["descriptor"] != desc:
                continue
            out[(r["run_id"], frozenset(r["bond"].split("-")))] = r
    return out


def classify(row, bad_from, min_abs):
    """把 (状态, 数值) 折成 (label, label_state, reason)。

    这是整个评测里唯一算标签的地方。下游脚本不许再自己判 bad。
    """
    if row is None:
        return "undefined", "missing_both", "absent"

    status = row["status"]
    if status == "lost":
        return "bad", "missing_mlip", f"lost@{row['value_ref']}"
    if status == "new":
        return "bad", "missing_ref", f"new@{row['value_mlip']}"

    # paired
    if not row["value_ref"] or not row["value_mlip"]:
        return "undefined", "missing_value", "empty_value"
    v0 = float(row["value_ref"])
    if abs(v0) < min_abs:
        return "undefined", "below_min_abs", f"ref={v0:.2e}"
    if not row["rel_dev"]:
        return "undefined", "missing_rel", "rel_dev_empty"
    rd = float(row["rel_dev"])
    if abs(rd) >= bad_from:
        return "bad", "usable", f"rel={rd:+.3f}"
    return "ok", "usable", f"rel={rd:+.3f}"


def build_units(scope, bonds, bad_from=BAD_FROM, min_abs=MIN_ABS):
    """给定 scope 与 bonds，产出统一单元行。抽出来是为了让 thr_sweep.py
    能换阈值重算，而不必反复落盘再读回来。"""
    rows, orphan = [], 0
    for key, group in sorted(scope.items()):
        run_id, pair = key
        row = bonds.get(key)
        bond_name = row["bond"] if row else "-".join(
            sorted(pair, key=lambda s: (s.rstrip("0123456789"),
                                        int("".join(c for c in s if c.isdigit()) or 0))))
        label, state, reason = classify(row, bad_from, min_abs)
        rows.append({
            "run_id": run_id,
            "mol_id": row["mol_id"] if row else run_id.split("/")[0],
            "max_neighbors": row["max_neighbors"] if row else "",
            "group": group, "bond": bond_name,
            "elem_pair": row["elem_pair"] if row else "",
            "status": row["status"] if row else "absent",
            "r_ref_A": row["r_ref_A"] if row else "",
            "r_mlip_A": row["r_mlip_A"] if row else "",
            "dr_A": row["dr_A"] if row else "",
            "value_ref": row["value_ref"] if row else "",
            "value_mlip": row["value_mlip"] if row else "",
            "abs_dev": row["abs_dev"] if row else "",
            "rel_dev": row["rel_dev"] if row else "",
            "label": label, "label_state": state, "label_reason": reason,
            "feature_ok": "1",
        })
    for key in bonds:
        if key not in scope:
            orphan += 1
    return rows, orphan


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default=os.path.join(HERE, "eval_out", "scope_r3.csv"))
    ap.add_argument("--bonds", default=os.path.join(HERE, "eval_out", "bonds_long.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "eval_out"))
    ap.add_argument("--desc", default=DESC)
    ap.add_argument("--bad-from", type=float, default=BAD_FROM)
    ap.add_argument("--min-abs", type=float, default=MIN_ABS)
    args = ap.parse_args(argv[1:])

    if not os.path.exists(args.scope):
        raise SystemExit(f"缺 {args.scope}，先跑 scope.py")
    scope = load_scope(args.scope)
    bonds = load_bonds(args.bonds, args.desc)

    rows, orphan = build_units(scope, bonds, args.bad_from, args.min_abs)

    fields = ["run_id", "mol_id", "max_neighbors", "group", "bond", "elem_pair",
              "status", "r_ref_A", "r_mlip_A", "dr_A", "value_ref", "value_mlip",
              "abs_dev", "rel_dev", "label", "label_state", "label_reason", "feature_ok"]
    path = os.path.join(args.out, "units.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # ---------------- 分子级聚合
    agg = {}
    for r in rows:
        a = agg.setdefault(r["run_id"], {
            "run_id": r["run_id"], "mol_id": r["mol_id"],
            "max_neighbors": r["max_neighbors"], "n_units": 0,
            "n_bad": 0, "n_ok": 0, "n_undefined": 0,
            "n_lost": 0, "n_new": 0, "n_absent": 0,
            "_worst": -1.0, "worst_bond": "", "mol_label": "ok",
        })
        a["n_units"] += 1
        a[f"n_{r['label']}"] += 1
        if r["status"] in ("lost", "new", "absent"):
            a[f"n_{r['status']}"] += 1
        if r["label"] == "bad":
            a["mol_label"] = "bad"
            rd = abs(float(r["rel_dev"])) if r["rel_dev"] else 9.99   # lost/new 无值，排最前
            if rd > a["_worst"]:
                a["_worst"] = rd
                a["worst_bond"] = r["bond"]
    mol_rows = []
    for k in sorted(agg):
        a = agg[k]
        a.pop("_worst")
        mol_rows.append(a)
    mol_path = os.path.join(args.out, "units_mol.csv")
    with open(mol_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mol_rows[0].keys()))
        w.writeheader()
        w.writerows(mol_rows)

    # ---------------- 报告
    from collections import Counter
    cs, cl = Counter(r["status"] for r in rows), Counter(r["label"] for r in rows)
    print(f"描述符 {args.desc}｜R3 候选单元 {len(rows)}　（scope 外未计入 {orphan} 条）")
    print(f"状态： " + "  ".join(f"{k}={v}" for k, v in sorted(cs.items())))
    print(f"标签： " + "  ".join(f"{k}={v}" for k, v in sorted(cl.items())))
    print(f"\n{'run':<15}{'候选':>5}{'ok':>4}{'bad':>5}{'无定义':>7}"
          f"{'lost':>6}{'new':>5}{'absent':>8}")
    for a in mol_rows:
        print(f"{a['run_id']:<15}{a['n_units']:>5}{a['n_ok']:>4}{a['n_bad']:>5}"
              f"{a['n_undefined']:>7}{a['n_lost']:>6}{a['n_new']:>5}{a['n_absent']:>8}")
    n_den = len(rows) - cl.get("undefined", 0)
    print(f"\n有效分母 {n_den}（剔除 undefined {cl.get('undefined', 0)} 个）"
          f"｜bad 占比 {cl.get('bad', 0) / n_den:.1%}")

    man = os.path.join(args.out, "units_manifest.json")
    with open(man, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "generator": "units.py", "descriptor": args.desc,
            "scope": os.path.basename(args.scope),
            "bad_from": args.bad_from, "min_abs": args.min_abs,
            "rows": {"units": len(rows), "units_mol": len(mol_rows)},
            "status_counts": dict(cs), "label_counts": dict(cl),
            "feature_whitelist": sorted(FEATURE_OK | {"rho_mlip", "coordination",
                                                      "n_atoms", "charge"}),
        }, f, ensure_ascii=False, indent=2)
    print(f"-> {path}\n-> {mol_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
