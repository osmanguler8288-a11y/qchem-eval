#!/usr/bin/env python3
"""把「数值偏移」和「临界点变化」两类异常分开统计。

## 为什么必须分开

48 个 bad 不是一类东西：

  · **临界点变化 31 个**（lost 18 + new 13）：MLIP 几何上这根键的临界点要么消失、
    要么冒出来。这是**离散事件**，与任何阈值无关，判对与否非黑即白。
  · **数值偏移 17 个**（paired 但 rel_dev 超阈值）：临界点还在，只是 ρ/lap 的数值
    偏了。这是**连续量截断**，而且有 11 个的偏差落在 0.20–0.26，离阈值只差 0.06 ——
    换个阈值这批正例就会大幅减少。

把两者合在一起算召回，等于把「抓到一个明显断掉的键」和「抓到一个偏了 5% 的键」
记成同样的分。而这两件事对使用者意义完全不同：前者是结构崩了，后者是精度不够。
更要紧的是**特征的可达性不同** —— 键被拉长能预测拓扑断掉，但未必能预测 5% 的数值偏移。

所以这里用 `budget_eval.py --label-col` 跑两遍，护住同样的分子划分、同样的
排序分数、同样的成本口径，只有分母里的正例集合不同。

用法：
    python strat_report.py
"""

from __future__ import annotations

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

ORDER = [
    "oracle 每核时（真上界）",
    "rule:U1 按元素对",
    "rule:U3 长键 r_mlip",
    "ext:r_mlip",
    "ext:r+f0max",
    "ext:r+f0mean",
    "ext:r+f0max+f0mean",
    "ext:r-f0str",
    "ext:r+f0shr",
    "ext:r+rel+pair",
    "ext:r+rel+pair+f0max",
    "ext:geo+force13",
    "ext:r+all5",
]


def load(path):
    d, rand = {}, {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            b = float(r["budget"])
            d.setdefault(r["method"], {})[b] = float(r["recall"])
            rand[b] = (float(r["rand_recall_mean"]), float(r["rand_recall_p95"]))
    return d, rand


def main() -> int:
    nd, rnd_n = load(os.path.join(OUT, "budget_strat_numeric.csv"))
    tp, rnd_t = load(os.path.join(OUT, "budget_strat_topo.csv"))
    budgets = (40.0, 100.0, 200.0)

    def cells(d, m):
        return [d.get(m, {}).get(b, float("nan")) * 100 for b in budgets]

    print(f"{'':28s}{'数值偏移 17 个':^26s}{'临界点变化 31 个':^26s}")
    print(f"{'方法':28s}" + "".join(f"{h:>9}" for h in
                                    ("40h", "100h", "200h")) * 2)
    print("-" * 80)
    for m in order_or_rest(nd, tp):
        a, b = cells(nd, m), cells(tp, m)
        name = m.replace("ext:", "")
        print(f"{name:28s}" + "".join(f"{v:8.0f}%" for v in a)
              + " " + "".join(f"{v:8.0f}%" for v in b))

    print(f"\n{'随机基线':28s}" + "".join(f"{h:>9}" for h in
                                    ("40h", "100h", "200h")) * 2)
    print(f"{'  均值':28s}" + "".join(f"{rnd_n[b][0] * 100:8.1f}%" for b in budgets)
          + " " + "".join(f"{rnd_t[b][0] * 100:8.1f}%" for b in budgets))
    print(f"{'  p95':28s}" + "".join(f"{rnd_n[b][1] * 100:8.1f}%" for b in budgets)
          + " " + "".join(f"{rnd_t[b][1] * 100:8.1f}%" for b in budgets))
    return 0


def order_or_rest(nd, tp):
    seen = {m for m in list(nd) + list(tp)}
    head = [m for m in ORDER if m in seen]
    return head + sorted(seen - set(head))


if __name__ == "__main__":
    raise SystemExit(main())
