#!/usr/bin/env python3
"""画「模型 vs 同预算随机」的逐档对照图（输出 docs/budget_vs_random.svg，无 matplotlib）。

## 为什么需要这张图

v0.8 只报了点估计（100 核时 62%、200 核时 88%），读者无法判断高低——
因为**随机的期望值本身随预算剧烈变化**（预算越松，随机也越高）。
不把随机带画出来，「62%」这个数字既可能很好也可能很差。

这条带子是 2000 次随机打乱得到的 p05–p95 区间。

两个面板：
  左：异常召回率（越高越好）
  右：放行后异常比例（越低越好）—— 这个指标比召回率更贴近实际承受的风险

用法: python fig_budget.py
"""
from __future__ import annotations

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "eval_out_v2")

W, H = 820, 400
PAD_L, PAD_R, PAD_T, PAD_B = 62, 24, 76, 62
GAP = 74
PW = (W - PAD_L - PAD_R - GAP) / 2          # 单面板宽度
PH = H - PAD_T - PAD_B

# 中国习惯：模型是「我们的方案」，用蓝；随机基线用灰。右图越低越好，不涉及红绿。
C_MODEL = "#2563eb"
C_RAND = "#9ca3af"
C_BAND = "#e5e7eb"


def load(path):
    """budget -> {metric -> row}"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d.setdefault(float(r["budget_h"]), {})[r["metric"]] = r
    return d


def panel(o, x0, title, sub, ylab, metric, budgets, data, ymin, ymax, pct=True,
          lower_better=False):
    """画一个面板。x 用预算的序号均匀排布（预算间距不等，用真值会把 40 挤到左边）。"""
    l, t, b, rr = x0, PAD_T, PAD_T + PH, x0 + PW

    def px(i):
        n = len(budgets)
        return l + (i + 0.5) / n * (rr - l)

    def py(v):
        v = max(min(v, ymax), ymin)
        return b - (v - ymin) / (ymax - ymin) * (b - t)

    o.append(f'<text x="{l}" y="{PAD_T-42}" font-size="13" font-weight="600" '
             f'fill="#111827">{title}</text>')
    o.append(f'<text x="{l}" y="{PAD_T-26}" font-size="10.5" fill="#6b7280">{sub}</text>')

    # 网格
    n_tick = 5
    for i in range(n_tick + 1):
        v = ymin + (ymax - ymin) * i / n_tick
        y = py(v)
        o.append(f'<line x1="{l}" y1="{y:.1f}" x2="{rr}" y2="{y:.1f}" '
                 f'stroke="#f3f4f6" stroke-width="1"/>')
        lab = f"{v*100:.0f}%" if pct else f"{v:.2f}"
        o.append(f'<text x="{l-9}" y="{y+3.5:.1f}" font-size="10.5" fill="#6b7280" '
                 f'text-anchor="end">{lab}</text>')
    o.append(f'<line x1="{l}" y1="{b}" x2="{rr}" y2="{b}" stroke="#374151" stroke-width="1.2"/>')
    o.append(f'<line x1="{l}" y1="{t}" x2="{l}" y2="{b}" stroke="#374151" stroke-width="1.2"/>')
    o.append(f'<text x="{(l+rr)/2:.0f}" y="{b+34}" font-size="11" fill="#374151" '
             f'text-anchor="middle">核时预算</text>')
    o.append(f'<text x="{l-40}" y="{(t+b)/2:.0f}" font-size="11" fill="#374151" '
             f'text-anchor="middle" transform="rotate(-90 {l-40} {(t+b)/2:.0f})">{ylab}</text>')

    # 随机带（先画，压在最底层）
    for i, bud in enumerate(budgets):
        row = data.get(bud, {}).get(metric)
        if not row:
            continue
        lo, hi = float(row["rand_p05"]), float(row["rand_p95"])
        cx = px(i)
        half = (rr - l) / len(budgets) * 0.30
        o.append(f'<rect x="{cx-half:.1f}" y="{py(hi):.1f}" width="{2*half:.1f}" '
                 f'height="{max(py(lo)-py(hi),1):.1f}" fill="{C_BAND}" rx="2"/>')

    # 随机均值折线
    pts = [(px(i), py(float(data[b][metric]["rand_mean"])))
           for i, b in enumerate(budgets) if metric in data.get(b, {})]
    if len(pts) > 1:
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        o.append(f'<polyline points="{path}" fill="none" stroke="{C_RAND}" '
                 f'stroke-width="2" stroke-dasharray="5 4"/>')

    # 模型折线
    pts = [(px(i), py(float(data[b][metric]["model"])))
           for i, b in enumerate(budgets) if metric in data.get(b, {})]
    if len(pts) > 1:
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        o.append(f'<polyline points="{path}" fill="none" stroke="{C_MODEL}" stroke-width="2.4"/>')

    # 点 + 数值标注
    for i, bud in enumerate(budgets):
        row = data.get(bud, {}).get(metric)
        if not row:
            continue
        mv = float(row["model"])
        cx, cy = px(i), py(mv)
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.6" fill="{C_MODEL}" '
                 f'stroke="#ffffff" stroke-width="1.4"/>')
        rmv = float(row["rand_mean"])
        o.append(f'<circle cx="{cx:.1f}" cy="{py(rmv):.1f}" r="3.4" fill="#ffffff" '
                 f'stroke="{C_RAND}" stroke-width="1.6"/>')
        lab = f"{mv*100:.0f}%" if pct else f"{mv:.2f}"
        dy = 16 if (lower_better and mv < rmv) else -10
        o.append(f'<text x="{cx:.1f}" y="{cy+dy:.1f}" font-size="10.5" font-weight="600" '
                 f'fill="{C_MODEL}" text-anchor="middle" paint-order="stroke" '
                 f'stroke="#ffffff" stroke-width="3">{lab}</text>')
        # 预算标签
        o.append(f'<text x="{cx:.1f}" y="{b+17}" font-size="11" fill="#374151" '
                 f'text-anchor="middle">{bud:.0f}</text>')

    # 抖动区间外标记
    for i, bud in enumerate(budgets):
        row = data.get(bud, {}).get(metric)
        if not row:
            continue
        mv, hi, lo = float(row["model"]), float(row["rand_p95"]), float(row["rand_p05"])
        outside = (mv < lo) if lower_better else (mv > hi)
        if outside:
            cx = px(i)
            o.append(f'<text x="{cx:.1f}" y="{PAD_T+10}" font-size="10" fill="#059669" '
                     f'text-anchor="middle">区间外</text>')


def main(argv):
    data = load(os.path.join(OUT, "budget_vs_random.csv"))
    budgets = sorted(b for b in data if b <= 200.0)     # 260 是买断全套，无信息

    o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">')
    o.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    o.append(f'<text x="20" y="26" font-size="15" font-weight="600" fill="#111827">'
             f'模型复核排序 vs 同预算随机抽取：随机基线随预算剧烈变化，不画出来就没法解读</text>')
    o.append(f'<text x="20" y="44" font-size="11" fill="#6b7280">'
             f'灰虚线 = 2000 次随机打乱的均值，灰带 = p05–p95。固定标签集：41 根坏键 / 356 个单元。</text>')

    panel(o, PAD_L, "异常召回率", "越高越好；100 核时差 27 个百分点",
          "召回率", "异常召回率", budgets, data, 0.0, 1.0, True, False)
    panel(o, PAD_L + PW + GAP, "放行后仍藏着的异常比例", "越低越好；这才是验收环节实际承受的风险",
          "放行后异常比例", "放行后异常比例 ↓", budgets, data, 0.0, 0.35, True, True)

    # 图例
    lx, ly = PAD_L + PW + GAP, H - 26
    o.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+26}" y2="{ly}" stroke="{C_MODEL}" stroke-width="2.4"/>')
    o.append(f'<circle cx="{lx+13}" cy="{ly}" r="4.6" fill="{C_MODEL}" stroke="#ffffff" stroke-width="1.4"/>')
    o.append(f'<text x="{lx+34}" y="{ly+4}" font-size="11" fill="#374151">模型排序</text>')
    o.append(f'<line x1="{lx+108}" y1="{ly}" x2="{lx+134}" y2="{ly}" stroke="{C_RAND}" '
             f'stroke-width="2" stroke-dasharray="5 4"/>')
    o.append(f'<rect x="{lx+146}" y="{ly-5}" width="24" height="10" fill="{C_BAND}" rx="2"/>')
    o.append(f'<text x="{lx+178}" y="{ly+4}" font-size="11" fill="#374151">随机 均值 / p05–p95</text>')
    o.append("</svg>")

    out = os.path.join(HERE, "..", "docs", "budget_vs_random.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print(f"wrote {os.path.relpath(out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
