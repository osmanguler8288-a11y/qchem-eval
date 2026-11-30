#!/usr/bin/env python3
"""补漏组自检：加强搜索会不会在这些分子上**造出原搜索没有的差异**。

## 和对照组（问题 B）的区别

对照组是「本来就两侧自洽、零标签」的 8 个分子，用来查「加强搜索会不会凭空造差异」。
补漏组（JOFCIQ / SUPVOP / WOQNOH）不同：原搜索在这些分子上有残留问题
（残差不为 1 或只跑了一侧），加强搜索的目的是看**漏掉的差异能不能补出来**。

如果补出来了，含义有两层：
  a) 好消息：说明加强搜索确实能找回原搜索漏掉的差异
  b) 坏消息：那这些分子在原数据集里是**假负例** —— 它们有真差异，
     却因为搜索不全而被当成「没变化」，正例集不完整

所以这一步的结论会直接影响「27 条标签漏了多少」的估计。

用法：
    python deep_gap_check.py
"""

from __future__ import annotations

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import deep_relabel as dr  # noqa: E402
from deep_relabel import DEEP, edges_from, shallow_edges, read_ph  # noqa: E402

# 补漏组：原搜索有残留问题、加强搜索要看能不能补出差异的分子
GAP_MOLS = ["JOFCIQ", "SUPVOP", "WOQNOH", "CEYCOY", "XISCAD"]


def main(argv):
    # 必须写到 **deep_relabel 模块自己的** 全局上。
    # `from deep_relabel import _DEEP_FILES` 拿到的是导入那一刻的副本（None），
    # 在本模块赋值改不动它 —— 于是 _resolve 永远返回 None，
    # 所有 run 都被报成「还没跑」，而且看起来完全正常。
    if os.path.isdir(DEEP):
        dr._DEEP_FILES = {f.lower(): f for f in os.listdir(DEEP)}

    print("=" * 88)
    print("补漏组：加强搜索有没有补出原搜索没有的差异")
    print("=" * 88)
    print(f"{'分子':<9}{'侧':<6}{'旧边':>6}{'新边':>6}{'新增':>6}{'丢失':>6}"
          f"{'旧残差':>7}{'新残差':>7}  新增的键")

    tot_new = 0
    for mol in GAP_MOLS:
        for side in ("orig", "mlip"):
            run = f"{mol.lower()}_{side}"
            if dr._resolve(f"{run}.deep.ph.tsv") is None:
                print(f"{mol:<9}{side:<6}{'—':>6}{'—':>6}{'':>6}{'':>6}"
                      f"{'':>7}{'':>7}  还没跑")
                continue
            se = shallow_edges(mol, side) if side == "orig" else shallow_edges(mol, side)
            de = edges_from(dr._resolve(f"{run}.deep.CPprop.txt"),
                            dr._resolve(f"{run}.deep.mwf.clean.txt"))
            if se is None or de is None:
                print(f"{mol:<9}{side:<6}{'—':>6}{'—':>6}{'':>6}{'':>6}"
                      f"{'':>7}{'':>7}  缺 CPprop/log，跳过")
                continue
            new, lost = de - se, se - de
            tiers = read_ph(run)
            ph0 = f"{tiers[0]['residual']}" if tiers else "?"
            ph1 = f"{tiers[-1]['residual']}" if tiers else "?"
            desc = ", ".join(f"{a}-{b}" for a, b in
                             (tuple(sorted(e)) for e in sorted(new, key=lambda x: sorted(x))))[:40]
            print(f"{mol:<9}{side:<6}{len(se):>6}{len(de):>6}{len(new):>6}{len(lost):>6}"
                  f"{ph0:>7}{ph1:>7}  {desc}")
            tot_new += len(new)

    print()
    if tot_new == 0:
        print("  ⇒ 补漏组没有出现新差异。原搜索在这些分子上的「无变化」不是漏搜造成的。")
        print("    这条结论只对已完成的 run 成立；还在跑的几行是「—」，等它们回来再看。")
    else:
        print(f"  ⇒ 共补出 {tot_new} 条原搜索没有的差异。")
        print("    **这些是假负例**：分子有真差异却被当成「没变化」。")
        print("    含义：正例集不完整，召回率的分母偏小（真坏键比 27 条多）。")
        print("    处置：不要直接扩正例 —— 先按 §5 的三类口径重判，")
        print("          因为这些新差异同样要过「两侧自洽」这一关。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
