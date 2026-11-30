#!/usr/bin/env python3
"""画「部署阶梯」：同一个标签集上，从全免费到全泄漏，AP 怎么走。

## 为什么需要这张图

v0.11 的核心不是某个数字，而是**只有一处增益是真的**：

    A1 r                0.444
    A2 + rel_len        0.461   (+0.017 噪声)
    A3 + |dev_mlip|     0.411   (−0.050 有害)
    B1 + f0shear        0.486   (+0.042 噪声) ← 也要 DFT 起点，但不给增益
    B2 + |dr|           0.646   (+0.160)      ← 唯一实质增益
    C1 |dr| 单变量      0.634   (−0.012，说明单变量就够)
    C2 dr + |dr|        0.622

文字表述容易让人把 +0.16 归给「有 DFT 起点」。图要挡住这个误读：
**B1 也有起点，却不涨。**

## 不用 matplotlib 的原因

项目里其它图（budget_vs_random.svg、sens_k.svg）都是手写 SVG，
不引入依赖，文件几 KB，能直接进 git。

用法: python fig_ladder.py   ->  docs/deploy_ladder.svg
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "docs")

# 数据来自 feature_leak_audit.py 第 4b 节，356 单元 / 41 坏键 / 随机基线 0.115
BASE = 0.115
FREE, HALF, LEAK = "free", "half", "leak"
ITEMS = [
    # (标签, AP, 类别)
    ("A1  r_mlip", 0.444, FREE),
    ("A2  r + rel_len", 0.461, FREE),
    ("A3  r + rel_len + |dev_mlip|", 0.411, FREE),
    ("B1  r + f0shear（现用）", 0.486, HALF),
    ("B2  r + f0shear + |dr|", 0.646, LEAK),
    ("C1  |dr|（单变量）", 0.634, LEAK),
    ("C2  dr + |dr|", 0.622, LEAK),
]

W, H = 880, 460
PAD_L, PAD_R, PAD_T, PAD_B = 252, 132, 104, 62
PW = W - PAD_L - PAD_R
PH = H - PAD_T - PAD_B

C = {FREE: "#0e9f6e", HALF: "#64748b", LEAK: "#d97706"}
C_GRID = "#e5e7eb"
C_TXT = "#1f2937"
C_DIM = "#6b7280"

XMAX = 0.78


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main(argv):
    rows = len(ITEMS)
    step = PH / rows
    bh = min(24.0, step * 0.54)

    def px(v):
        return PAD_L + v / XMAX * PW

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,'
        f'Helvetica Neue,Microsoft YaHei,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="24" y="34" font-size="17" font-weight="600" fill="{C_TXT}">'
        f'部署阶梯：几何变化信息能拿到多少</text>',
        f'<text x="24" y="56" font-size="12" fill="{C_DIM}">'
        f'356 单元 / 41 根坏键 / LOGO+LR，随机基线 AP = {BASE:.3f}。</text>',
        f'<text x="24" y="74" font-size="12" fill="{C_DIM}">'
        f'诚实口径：同一批特征，只改「预测时拿不拿得到」。</text>',
    ]

    # 空档：没有任何一组的 AP 落在 0.49–0.62
    gx1, gx2 = px(0.492), px(0.616)
    parts.append(f'<rect x="{gx1:.1f}" y="{PAD_T}" width="{gx2 - gx1:.1f}" '
                 f'height="{PH}" fill="#f3f4f6"/>')
    parts.append(f'<line x1="{(gx1+gx2)/2:.1f}" y1="{PAD_T + 4}" '
                 f'x2="{(gx1+gx2)/2:.1f}" y2="{PAD_T + PH - 4}" '
                 f'stroke="#d1d5db" stroke-width="1" stroke-dasharray="4 4"/>')

    # 网格
    for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        x = px(v)
        parts.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" '
                     f'y2="{PAD_T + PH}" stroke="{C_GRID}" stroke-width="1"/>')
    xb = px(BASE)
    parts.append(f'<line x1="{xb:.1f}" y1="{PAD_T}" x2="{xb:.1f}" '
                 f'y2="{PAD_T + PH}" stroke="#ef4444" stroke-width="1.4" '
                 f'stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{xb:.1f}" y="{PAD_T + PH + 17}" font-size="11" '
                 f'fill="#ef4444" text-anchor="middle">随机 {BASE:.3f}</text>')
    # x 轴刻度
    for v in (0.2, 0.4, 0.6):
        parts.append(f'<text x="{px(v):.1f}" y="{PAD_T + PH + 17}" font-size="11" '
                     f'fill="{C_DIM}" text-anchor="middle">{v:.1f}</text>')

    for i, (label, ap, kind) in enumerate(ITEMS):
        yc = PAD_T + step * (i + 0.5)
        y = yc - bh / 2
        c = C[kind]
        w = px(ap) - PAD_L
        parts.append(f'<rect x="{PAD_L}" y="{y:.1f}" width="{w:.1f}" '
                     f'height="{bh:.1f}" rx="3" fill="{c}" opacity="0.9"/>')
        parts.append(f'<text x="{PAD_L - 12}" y="{yc + 4:.1f}" font-size="12.5" '
                     f'fill="{C_TXT}" text-anchor="end">{esc(label)}</text>')
        parts.append(f'<text x="{PAD_L + w + 10:.1f}" y="{yc + 4:.1f}" '
                     f'font-size="12.5" font-weight="600" fill="{c}">{ap:.3f}</text>')

    # 唯一实质增益的标注：B1 -> B2
    y1 = PAD_T + step * 3.5
    y2 = PAD_T + step * 4.5
    ax = px(0.725)
    parts.append(f'<line x1="{ax:.1f}" y1="{y1:.1f}" x2="{ax:.1f}" y2="{y2:.1f}" '
                 f'stroke="{C[LEAK]}" stroke-width="1.6"/>')
    parts.append(f'<path d="M{ax-4:.1f},{y2-6:.1f} L{ax:.1f},{y2:.1f} '
                 f'L{ax+4:.1f},{y2-6:.1f}" fill="none" stroke="{C[LEAK]}" '
                 f'stroke-width="1.6"/>')
    parts.append(f'<text x="{ax + 9:.1f}" y="{(y1+y2)/2 + 4:.1f}" font-size="11.5" '
                 f'fill="{C[LEAK]}">+0.160</text>')
    parts.append(f'<text x="{ax + 9:.1f}" y="{(y1+y2)/2 + 18:.1f}" font-size="10.5" '
                 f'fill="{C[LEAK]}">唯一实质增益</text>')

    # 两层分界：B1 与 A 组同水平，B1 与 C 组之间才是空档
    parts.append(f'<line x1="{PAD_L - 6}" y1="{PAD_T + step*4:.1f}" '
                 f'x2="{PAD_L + PW + 6}" y2="{PAD_T + step*4:.1f}" '
                 f'stroke="#d1d5db" stroke-width="1.2"/>')

    parts.append(f'<text x="{PAD_L + PW + 6}" y="{PAD_T + step*1.5:.1f}" '
                 f'font-size="11.5" fill="{C[FREE]}">可部署</text>')
    parts.append(f'<text x="{PAD_L + PW + 6}" y="{PAD_T + step*5.5:.1f}" '
                 f'font-size="11.5" fill="{C[LEAK]}">不可部署</text>')

    # 顶部提示：B1 有起点但不涨
    parts.append(f'<text x="{PAD_L}" y="{PAD_T - 12}" font-size="11.5" '
                 f'fill="{C_DIM}">B1 也要 DFT 起点，却和免费组同水平 —— 增益不能归给「有起点」</text>')

    # 图例
    ly = H - 26
    x = 24
    for kind, txt in [(FREE, "预测时拿得到（只用 MLIP 几何 + 组成）"),
                      (HALF, "要 DFT 起点，但无增益（现状）"),
                      (LEAK, "要 DFT 起点，且是唯一实质增益来源")]:
        parts.append(f'<rect x="{x}" y="{ly-9}" width="12" height="12" rx="2" fill="{C[kind]}"/>')
        parts.append(f'<text x="{x+18}" y="{ly+1}" font-size="11.5" fill="{C_TXT}">{esc(txt)}</text>')
        x += 18 + int(sum(11.5 * (1.0 if ord(ch) > 0x2e80 else 0.52) for ch in txt)) + 26

    parts.append('</svg>')
    out = os.path.join(DOCS, "deploy_ladder.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"-> {out}（{os.path.getsize(out)} 字节）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
