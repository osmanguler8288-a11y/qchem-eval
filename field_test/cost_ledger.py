#!/usr/bin/env python
"""核时账本：把 `core_h.json` 拆成分步骤的账，并区分 A/B 两种复核场景。

对应 `docs/实验报告_R02_核时账本与AB场景.md` 与外部执行计划 v0.3 的 §4。

## 两种场景

  A  参考答案已存在（基准评测）：只需要付待评侧
      待评 PBE0 单点 + Multiwfn 拓扑分析
  B  全新分子、没有参考答案：还要先把参考建起来
      A 的全部 + 参考侧优化/单点 + 匹配与复核

`core_h.py` 的 `total` 只累计 `mlip`（待评侧单点）与 `qtaim_h`（Multiwfn），
参考侧放在 `ref_only`。所以：

      total(A) = mlip + qtaim
      total(B) = total(A) + ref_only

历史「40 核时」的全部结论都是 A 场景，不能直接说「新体系复核只要 40 核时」。

## 审计出来的三个漏洞（本脚本会打印）

1. **名字大小写不一致**：Multiwfn 批处理日志里 `barqiv / tishei / xuycav` 是小写，
   Gaussian 日志里是大写，`core_h.py` 按原样拼 key，于是这 3 个的 `qtaim_h`
   取不到。
2. **缺失不报错**：`total = sum(x for x in parts if x is not None)`，
   缺一步就只加另一部分，**静默低估**而不置空。
3. **失败作业消失**：`sp_hours` 读不到 `Normal termination` 就 `continue`，
   失败的、超时的、被杀掉的作业在账本里根本不存在，因此无法从账本统计
   失败重试成本。

## 输出

  cost_ledger.csv  每分子每步骤一行：核数 / 墙钟 / 核时 / 实测或估计 / 备注
  cost_summary.csv 每分子一行：A 成本、B 成本、完整性标记

用法：
    python cost_ledger.py
    python cost_ledger.py --qtaim-nproc 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MWF_NPROC_DEFAULT = 8       # core_h.py 里 --mwf-nproc 的默认值，Multiwfn 没有自报线程数


def norm(name):
    """统一成大写分子名（账本里混进了小写 key）。"""
    return name.upper()


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "eval_out_v2", "core_h.json"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_out_v2"))
    ap.add_argument("--qtaim-nproc", type=int, default=MWF_NPROC_DEFAULT)
    args = ap.parse_args(argv[1:])

    raw = json.load(open(args.json, encoding="utf-8"))

    # ---- 审计 1：小写 key
    lower = [k for k in raw if k != k.upper()]
    if lower:
        print(f"[审计1] 账本里有小写分子名 {lower}，与 Gaussian 日志的大写对不上，"
              f"这些分子的 qtaim_h 取不到")
    merged = {}
    for k, v in raw.items():
        merged[norm(k)] = v

    # ---- 审计 2：部分缺失被静默求和
    partial = [m for m, v in merged.items()
               if v.get("mlip") is None or v.get("qtaim_h") is None]
    if partial:
        print(f"[审计2] {len(partial)} 个分子缺某一步，total 是部分和（低估）：{sorted(partial)}")

    rows, summ = [], []
    for m in sorted(merged):
        v = merged[m]
        mlip, qtaim, ref = v.get("mlip"), v.get("qtaim_h"), v.get("ref_only")
        mlip_np = v.get("mlip_nproc")
        mlip_wall = v.get("mlip_wall_h")
        ref_np, ref_wall = v.get("orig_nproc"), v.get("orig_wall_h")

        if mlip is not None:
            rows.append({"mol_id": m, "step": "mlip_sp", "nproc": mlip_np,
                         "wall_h": mlip_wall, "core_h": round(mlip, 2),
                         "basis": "measured", "note": ""})
        if qtaim is not None:
            rows.append({"mol_id": m, "step": "qtaim", "nproc": args.qtaim_nproc,
                         "wall_h": round(qtaim / args.qtaim_nproc, 4),
                         "core_h": round(qtaim, 2), "basis": "measured",
                         "note": "线程数为常数假设"})
        else:
            rows.append({"mol_id": m, "step": "qtaim", "nproc": args.qtaim_nproc,
                         "wall_h": "", "core_h": "", "basis": "missing",
                         "note": "批处理日志缺失或跨零点，成本低估"})
        if ref is not None:
            rows.append({"mol_id": m, "step": "ref_sp", "nproc": ref_np,
                         "wall_h": ref_wall, "core_h": round(ref, 2),
                         "basis": "measured", "note": "A 场景不付，B 场景要付"})

        a = (mlip or 0) + (qtaim or 0)
        b = a + (ref or 0)
        summ.append({
            "mol_id": m,
            "mlip_sp": mlip, "qtaim": qtaim, "ref_sp": ref,
            "cost_A": round(a, 2), "cost_B": round(b, 2),
            "complete": "0" if (mlip is None or qtaim is None or ref is None) else "1",
            "note": "" if (mlip is not None and qtaim is not None) else "缺步骤，A 成本低估",
        })

    p1 = os.path.join(args.outdir, "cost_ledger.csv")
    with open(p1, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mol_id", "step", "nproc", "wall_h",
                                          "core_h", "basis", "note"])
        w.writeheader()
        w.writerows(rows)
    p2 = os.path.join(args.outdir, "cost_summary.csv")
    with open(p2, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mol_id", "mlip_sp", "qtaim", "ref_sp",
                                          "cost_A", "cost_B", "complete", "note"])
        w.writeheader()
        w.writerows(summ)
    print(f"写出 {p1}（{len(rows)} 行）、{p2}（{len(summ)} 行）")

    A = np.array([s["cost_A"] for s in summ])
    B = np.array([s["cost_B"] for s in summ])
    print(f"\nA 场景（参考已存在）：中位 {np.median(A):.1f}｜均值 {A.mean():.1f}"
          f"｜范围 {A.min():.1f}–{A.max():.1f}｜合计 {A.sum():.1f}")
    print(f"B 场景（需建参考）  ：中位 {np.median(B):.1f}｜均值 {B.mean():.1f}"
          f"｜范围 {B.min():.1f}–{B.max():.1f}｜合计 {B.sum():.1f}")
    print(f"参考侧占比：{100 * (B.sum() - A.sum()) / B.sum():.1f}%"
          f"（即旧结论只覆盖了 {100 * A.sum() / B.sum():.1f}% 的真实场景 B 成本）")

    print("\n预算档能装几个（按成本升序取最便宜）：")
    print("| 预算 | A 场景 | B 场景 |")
    print("|---:|---:|---:|")
    for b in (10, 20, 30, 40, 60, 80, 100):
        print(f"| {b} | {int((A <= b).sum())} | {int((B <= b).sum())} |")

    over = [(s["mol_id"], s["cost_A"]) for s in summ if s["cost_A"] > 40]
    if over:
        print(f"\n超过 40 核时、任何 ≤40 档都装不进的分子：{over}")
    # 审计 3：账本里没有失败单
    print("\n[审计3] 账本只含 `Normal termination` 的作业；失败/超时/被杀的不在表里，"
          "因此失败重试成本无法从现账本统计，需另建失败单。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
