#!/usr/bin/env python
"""把「模型 vs 简单规则」的四档召回画成图 —— 输出 docs/budget_tracks.svg。

为什么值得单独画一张：本文最核心的一句话是「LR 没有任何一档超过最强免费规则」，
而这在表格里是 40 个数字，读者要逐行对齐才能看出来。画成四条线之后，
只要看「蓝线有没有高过绿/紫线」就够了。

## 设计取舍（都是踩过的坑）

1. **不画 260 核时那一档。** 全套才 257.6 核时，260 档等于全部买下，所有策略
   都是 100%，画出来是七条线叠在顶边，没有决策意义。表里留着是为了说明
   「到这一档就没有差异了」，图里不占地方。

2. **图内不放任何数字标注。** 第一版在 100 核时的两条线之间画了一根竖线标
   「−2.4 pt」，又在 200 核时的点上标「= oracle」，两处都出问题：
   · 「−2.4 pt」放在 x=308 处距蓝线只有 5.3 px，字号 9.5 的文字上沿正好切到；
   · 「= oracle」放在 py(100)−9 = 45，而副标题在 y=44，直接重叠。
   所以该说的三句话全部放进标题区（留出三行），图本体只留线、网格、图例。

3. **X 轴用等距分档而不是按数值定位。** 200 与 260 只差 60 核时，按数值排
   会挤在一起；「预算翻倍」这件事也是在对数意义下才线性。

配色沿用 fig_ladder.py 的语义（免费=绿 / 泄漏=琥珀 / 中性=灰），但这里线的
身份是「策略」而不是「可得性」，所以每条线固定颜色，可得性写在图例文字里。

无 matplotlib 依赖，手写 SVG。写完做几何自检：Y 越界、图例溢出、标题压顶。
"""

from __future__ import annotations

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(os.path.dirname(HERE), "docs")

W, H = 700, 452
ML, MR, MT, MB = 62, 186, 76, 56     # 右边界留宽给图例；顶部留三行标题

BUDGETS = ["40", "100", "200"]

# 策略 -> (显示名, 颜色, 线宽, 虚线?, 是否画数据点, 是否加粗突出)
SERIES = [
    ("LR(A2)",          "LR(A2) 免费",           "#2563eb", 2.4, None,  True,  False),
    ("LR(B1)",          "LR(B1) 泄漏",           "#d97706", 1.7, "5 4", False, False),
    ("rule:len",        "rule:len 免费",         "#0e9f6e", 1.7, None,  False, False),
    ("rule:len+relabs", "rule:len+relabs 免费",  "#7c3aed", 3.0, None,  True,  True),
    ("随机（2000 次均值）", "随机均值",              "#94a3b8", 1.3, "3 3", False, False),
    ("oracle（上界）",    "oracle 上界",           "#334155", 1.2, "2 3", False, False),
]

FRAC = {"40": 0.155, "100": 0.388, "200": 0.776}


def load():
    path = os.path.join(HERE, "eval_out_v2", "budget_tracks.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows = [r for r in rows if r["strict"] == "0"]
    d = {}
    for r in rows:
        d.setdefault(r["strategy"], {})[r["budget_h"]] = float(r["recall_all"]) * 100
    return d


def main():
    d = load()

    def px(i):
        return ML + i * (W - ML - MR) / (len(BUDGETS) - 1)

    def py(v):
        return MT + (100.0 - v) * (H - MT - MB) / 100.0

    out = []
    A = out.append
    A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
      f'viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,Helvetica,Arial,'
      f'Microsoft YaHei,sans-serif">')
    A(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

    # ---- 三行标题：该说的话都在这里，图内不再放标注
    A(f'<text x="{ML}" y="26" font-size="15" font-weight="600" fill="#0f172a">'
      f'三档预算下：模型与简单规则的异常召回</text>')
    A(f'<text x="{ML}" y="45" font-size="11" fill="#64748b">'
      f'41 根坏键 / 26 个分子 / 全套 257.6 核时　·　'
      f'<tspan fill="#2563eb">蓝线（LR 模型）没有任何一档越过绿线或紫线</tspan></text>')
    A(f'<text x="{ML}" y="62" font-size="11" fill="#64748b">'
      f'100 核时 LR 63.4% vs rule:len 65.8%；200 核时 '
      f'<tspan fill="#7c3aed">rule:len+relabs 覆盖全部坏键 = oracle</tspan></text>')

    # ---- 网格与 Y 轴
    for v in (0, 20, 40, 60, 80, 100):
        y = py(v)
        A(f'<line x1="{ML}" y1="{y:.1f}" x2="{W - MR}" y2="{y:.1f}" '
          f'stroke="{"#cbd5e1" if v in (0, 100) else "#eef2f6"}" stroke-width="1"/>')
        A(f'<text x="{ML - 10}" y="{y + 3.5:.1f}" font-size="10.5" fill="#64748b" '
          f'text-anchor="end">{v}%</text>')

    # ---- X 轴：100 档是重点，参考线加重
    for i, b in enumerate(BUDGETS):
        x = px(i)
        A(f'<line x1="{x:.1f}" y1="{MT}" x2="{x:.1f}" y2="{H - MB}" '
          f'stroke="{"#cbd5e1" if b == "100" else "#f1f5f9"}" stroke-width="1"/>')
        A(f'<text x="{x:.1f}" y="{H - MB + 20}" font-size="11.5" fill="#334155" '
          f'text-anchor="middle">{b}</text>')
        A(f'<text x="{x:.1f}" y="{H - MB + 35}" font-size="9.5" fill="#94a3b8" '
          f'text-anchor="middle">{FRAC[b]:.0%} 全套</text>')
    A(f'<text x="{(ML + W - MR) / 2:.0f}" y="{H - 8}" font-size="11" fill="#64748b" '
      f'text-anchor="middle">预算（核时）</text>')

    # ---- 曲线
    for key, label, color, lw, dash, dots, bold in SERIES:
        pts = [(px(i), py(d[key][b])) for i, b in enumerate(BUDGETS)]
        dstr = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        # 加粗那条先画一层半透明白底，让它在交叉处仍然可辨
        if bold:
            A(f'<polyline points="{p}" fill="none" stroke="#ffffff" '
              f'stroke-width="{lw + 3.2}" stroke-linejoin="round" '
              f'stroke-linecap="round" opacity="0.85"/>')
        A(f'<polyline points="{p}" fill="none" stroke="{color}" '
          f'stroke-width="{lw}" stroke-linejoin="round" stroke-linecap="round"{dstr}/>')
        if dots:
            for x, y in pts:
                A(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{color}" '
                  f'stroke="#ffffff" stroke-width="1.3"/>')

    # ---- 图例
    lx = W - MR + 14
    ly = MT + 12
    A(f'<text x="{lx}" y="{ly - 5}" font-size="10" font-weight="600" fill="#64748b">策略</text>')
    for k, (key, label, color, lw, dash, dots, bold) in enumerate(SERIES):
        yy = ly + 15 + k * 23
        dstr = f' stroke-dasharray="{dash}"' if dash else ""
        A(f'<line x1="{lx}" y1="{yy}" x2="{lx + 22}" y2="{yy}" stroke="{color}" '
          f'stroke-width="{max(lw, 1.6)}"{dstr}/>')
        if dots:
            A(f'<circle cx="{lx + 11}" cy="{yy}" r="3.2" fill="{color}"/>')
        A(f'<text x="{lx + 29}" y="{yy + 3.5}" font-size="10" fill="#334155">{label}</text>')

    A('</svg>')

    svg = "\n".join(out)
    dst = os.path.join(DOCS, "budget_tracks.svg")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(svg)

    # ------------------------------------------------------------------
    # 几何自检：把这类图最容易犯的三种错都查一遍
    # ------------------------------------------------------------------
    problems = []
    # (1) 数据点越出绘图区
    for key, *_ in SERIES:
        for b in BUDGETS:
            y = py(d[key][b])
            if not (MT <= y <= H - MB):
                problems.append(f"{key}@{b} 越界 y={y:.1f}")
    # (2) 图例文字宽度是否冲出画布（CJK 按全宽、ASCII 按半宽粗估）
    for key, label, *_ in SERIES:
        wpx = sum(11.0 if ord(ch) > 0x2E80 else 5.6 for ch in label)
        if lx + 29 + wpx > W - 2:
            problems.append(f"图例 «{label}» 溢出右边界（{lx + 29 + wpx:.0f} > {W - 2}）")
    # (3) 标题最后一行与绘图区顶边是否相撞
    if 62 + 4 > MT:
        problems.append(f"第三行标题(y=62)压到绘图区顶边(MT={MT})")

    print(f"→ {os.path.relpath(dst, os.path.dirname(HERE))}（{len(svg)} 字节）")
    print("几何自检：" + ("全部通过" if not problems else "；".join(problems)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
