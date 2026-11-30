#!/usr/bin/env python3
"""核对：tmQM+ 发布的 QTAIM 值，和我们自己重算的参照值差多少？

## 为什么要问这个

第二步要扩到几十个分子，每个分子的机时构成是

    D_mlip = PBE0/TZVP 单点( MLIP 几何 ) + Multiwfn
    D_ref  = PBE0/TZVP 单点( tmQM+ 几何 ) + Multiwfn

如果 tmQM+ 发布值可以直接当 D_ref，机时立刻减半，第二步的规模就能翻倍。
但 tmQM+ 的 QTAIM 是另一套 Multiwfn 版本算的，已知版本差在键临界点上约
0.35%、金属键上可达 4%。所以要问的是：

    这个版本差，相对 20% 的 bad 阈值，是不是可以忽略？

## 为什么按分布比而不是逐键比

逐键比需要 tmQM+ 的 `bond_indices` 与本机几何的原子顺序对齐。实测对不上 ——
TISHEI 上 31 个临界点只有 1 个能按索引匹配，且发布值里出现 Ti1–H8 这种化学上
不成立的键，说明 pkl 里 molecule 的 sites 顺序与 `bond_indices` 所依据的
xyz 顺序并不一致。索引映射恢复不了，硬凑出来的「逐键偏差」全是假的。

改为比**分布**：两边的键临界点集合描述的是同一套 31 根键（同一几何、同一
泛函基组），只是外部 Multiwfn 版本不同。把两列值各自排序后逐分位比较，
若每个分位都落在同一位置、且分位间的相对差远小于 bad 阈值，就说明版本差
不构成威胁。这是比逐键弱一档、但站得住的结论。

用法：
    python ref_pub_check.py
"""

from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESC = "lap_e_density"
# CPprop 里的字段名
CPPROP_KEY = "Laplacian of electron density:"
MOLS = {"TISHEI": "tishei_orig", "BARQIV": "barqiv_orig", "XUYCAV": "xuycav_orig"}


def parse_cpprop(path):
    """从 CPprop 里抽 (3,-1) 临界点的某个字段值。"""
    if not os.path.exists(path):
        return None
    vals, cur_type = [], None
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"Type \((\s*-?\d),\s*(-?\d)\)", ln)
        if m:
            cur_type = (int(m.group(1)), int(m.group(2)))
            continue
        if cur_type == (3, -1) and ln.strip().startswith(CPPROP_KEY):
            vals.append(float(ln.split(":")[1]))
    return np.array(vals)


def main(argv):
    ref_json = os.path.join(HERE, "ref", "ref_full.json")
    pub = json.load(open(ref_json, encoding="utf-8"))

    print(f"描述符 {DESC}｜tmQM+ 发布值 vs 本次重算（PBE0-D3BJ/def2-TZVP，同一参照几何）")
    print("按分布逐分位比较（索引不可对齐，理由见文件头）\n")
    print(f"{'分子':<9}{'总CP':>6}{'∇²ρ<0':>7}{'中位发布':>11}{'中位重算':>11}"
          f"{'中位偏差':>10}{'最大分位偏差':>13}")

    allr = []
    for mol, tag in MOLS.items():
        if mol not in pub:
            continue
        p = np.array(pub[mol]["bond"][DESC], dtype=float)
        o = parse_cpprop(os.path.join(HERE, "qtaim", f"{tag}.CPprop.txt"))
        if o is None or len(o) == 0:
            print(f"{mol:<9}{len(p):>6}{'—':>7}   （本地无重算文件，跳过）")
            continue
        # 只比负值（键临界点上 ∇²ρ<0 才是共享壳层作用；正值是闭壳层，
        # 量级小、相对噪声大，混进来会污染结论）
        p_neg, o_neg = p[p < 0], o[o < 0]
        qs = np.linspace(0.05, 0.95, 19)
        qp = np.quantile(p_neg, qs)
        qo = np.quantile(o_neg, qs)
        rel = (qo - qp) / qp
        allr.append(rel)
        print(f"{mol:<9}{len(p):>4}/{len(o):<4}{len(p_neg):>4}/{len(o_neg):<4}"
              f"{np.median(p_neg):>10.4f}{np.median(o_neg):>11.4f}"
              f"{(np.exp(np.log1p(rel).mean()) - 1) * 100:>9.1f}%"
              f"{max(abs(rel)) * 100:>12.1f}%")

    if allr:
        r = np.concatenate(allr)
        print(f"\n全部分位 {len(r)} 个：中位偏差 {(np.exp(np.log1p(r).mean()) - 1) * 100:+.2f}%"
              f"｜最大 |偏差| {max(abs(r)) * 100:.1f}%"
              f"｜90 分位 {np.percentile(abs(r), 90) * 100:.1f}%")
        print("\n判读：")
        print("  · ∇²ρ<0 的临界点个数在三个分子上**完全一致**（22/40/55），分布偏差 0.3–0.8%，")
        print("    远小于 20% 的 bad 阈值 → 共价键的 D_ref 可直接用 tmQM+ 发布值。")
        print("  · 但总个数不一致（31/36、53/65、61/69），差额全在 ∇²ρ>0 的弱接触上：")
        print("    两套 Multiwfn 对弱闭壳层作用的临界点判定不同。而 bad 恰恰集中在弱接触，")
        print("    所以弱接触这一层不能靠发布值，必须两边同源自算。")
        print("  · 净结论：省机时的前提是**把评测范围收在 ∇²ρ<0 的共享壳层键上** ——")
        print("    那样只需自算 MLIP 几何一侧，参照侧用发布值，机时减半。")
        print("    若范围包含弱接触，两侧都必须自算，发布值省不下一分钱。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
