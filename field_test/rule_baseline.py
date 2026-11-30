#!/usr/bin/env python3
"""【已弃用】规则在「自然工作点」下的表现 —— 保留仅为对照旧记录。

为什么弃用：这个脚本自己判了一次 bad（`status == "lost"` 或 `|rel_dev| >= 0.20`），
并且把 new 静默当成 ok。标签现在只在 `units.classify()` 里算一次，任何脚本再判
一遍都会让口径分叉。

它过去回答的问题是「这条规则选出的集合抓到了多少 bad」，毛病在于每条规则的复核量
由它自己决定，规则之间比不干净。现在统一改用固定预算口径：

    python budget_eval.py --level bond      # 固定预算曲线
    python thr_sweep.py                     # 阈值灵敏度

这里只保留「规则不加预算约束时的默认操作点」这一个仍然有用的视角，用来对照
「钉死预算后同一规则落到哪」。
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main(argv):
    import numpy as np

    import budget_eval as be

    units = be.load_units(os.path.join(HERE, "eval_out", "units.csv"))
    n_bad = sum(1 for u in units if u["bad"])
    print(f"【已弃用】自然工作点视角｜单元 {len(units)}｜bad {n_bad}"
          f"（{n_bad / len(units):.1%}）")
    print(f"\n{'规则':<24}{'复核':>6}{'复核率':>8}{'召回':>7}{'漏放':>6}{'效率':>7}")
    for name, fn in be.scorers_bond():
        sc = np.array([fn(u) for u in units])
        # 「自然工作点」= 各规则自己的默认切分：U1 是元素对命中，
        # 其余用中位数切一半。这不是同一个预算，所以横比无效。
        thr = 0.0 if name.startswith("rule:U1") else float(np.median(sc))
        sel = [i for i, s in enumerate(sc) if s > thr]
        caught = sum(1 for i in sel if units[i]["bad"])
        print(f"{name:<24}{len(sel):>6}{len(sel) / len(units):>8.0%}"
              f"{(caught / n_bad if n_bad else 0):>7.0%}{n_bad - caught:>6}"
              f"{(caught / len(sel) if sel else 0):>7.0%}")
    print("\n复核量是各规则自己的，不是同一预算，横比无效。"
          "\n正式比较请用 budget_eval.py。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
