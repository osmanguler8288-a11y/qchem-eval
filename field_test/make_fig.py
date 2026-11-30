#!/usr/bin/env python3
"""画 ∇²ρ 对键长变化的敏感度图（输出 docs/sens_k.svg，无 matplotlib）。

横轴是 |Δr|（对数），纵轴是 |Δln∇²ρ|。若 ∇²ρ ∝ exp(-k·r)，点应落在过原点的
直线上，斜率就是 k。两条参考线对应弱接触（Cl···H, k≈1.95）与共价 C–C（k≈3.86）。

用法: python make_fig.py
"""
from __future__ import annotations

import math
import os
import sys

import qtaim_diff as qd
from sens import analyse

W, H = 760, 470
L, R, T, B = 88, 700, 56, 396      # 绘图区
XMIN, XMAX = 5e-4, 5e-1            # 横轴 |Δr| 范围（对数）
YMIN, YMAX = 0.0, 0.70

COLORS = {
    "Cl-H": ("#2563eb", "Cl···H 弱接触"),
    "H-H": ("#0891b2", "H···H 弱接触"),
    "C-C": ("#ea580c", "C–C 共价"),
    "C-Ti": ("#7c3aed", "C–Ti 配位"),
    "Cl-Ti": ("#6b7280", "Cl–Ti 配位"),
    "C-P": ("#16a34a", "C–P"),
    "N-Ti": ("#dc2626", "N–Ti 配位"),
}
ORDER = ["Cl-H", "H-H", "C-C", "C-Ti", "Cl-Ti", "C-P", "N-Ti"]

SRC = [
    ("TISHEI", "gauss/TISHEI.xyz", "geom_eqv2/TISHEI.eqv2.xyz",
     "qtaim/tishei_orig.CPprop.txt", "qtaim/tishei_mlip.CPprop.txt"),
    ("BARQIV", "gauss/BARQIV.xyz", "geom_eqv2/BARQIV.eqv2.xyz",
     "qtaim/barqiv_orig.CPprop.txt", "qtaim/barqiv_mlip.CPprop.txt"),
]


def px(dr: float) -> float:
    lo, hi = math.log10(XMIN), math.log10(XMAX)
    return L + (math.log10(max(dr, XMIN)) - lo) / (hi - lo) * (R - L)


def py(v: float) -> float:
    return B - (v - YMIN) / (YMAX - YMIN) * (B - T)


def main() -> int:
    pts = []
    for code, gr, gm, cr, cm in SRC:
        s, xr = qd.read_xyz(gr)
        sm, xm = qd.read_xyz(gm)
        xm = qd.kabsch_align(xr, xm)
        for ep, dr, dln, _k in analyse(s, xr, sm, xm, cr, cm):
            pts.append((ep, abs(dr), abs(dln), code))

    o = []
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="system-ui,-apple-system,Segoe UI,sans-serif">')
    o.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    o.append(f'<text x="{L}" y="30" font-size="15" font-weight="600" fill="#111827">'
             f'键长变化 δ 与电子密度变化的关系：所有键都落在 ∇²ρ ∝ exp(−k·δ) 上</text>')
    o.append(f'<text x="{L}" y="48" font-size="11.5" fill="#6b7280">'
             f'纵轴 |Δln∇²ρ|，横轴 |Δr|（对数）。两种元素对斜率差一倍，说明 k 是键型的本征量，不是分子属性。</text>')

    # 网格与刻度
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        y = py(v)
        o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" '
                 f'stroke="#e5e7eb" stroke-width="1"/>')
        o.append(f'<text x="{L-10}" y="{y+4:.1f}" font-size="11" fill="#6b7280" '
                 f'text-anchor="end">{v:.1f}</text>')
    for dr in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        x = px(dr)
        o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{B}" '
                 f'stroke="#f3f4f6" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{B+18}" font-size="11" fill="#6b7280" '
                 f'text-anchor="middle">{dr}</text>')
    o.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="#374151" stroke-width="1.2"/>')
    o.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#374151" stroke-width="1.2"/>')
    o.append(f'<text x="{(L+R)/2:.0f}" y="{B+40}" font-size="12" fill="#374151" '
             f'text-anchor="middle">|Δr|  (Å)</text>')
    o.append(f'<text x="26" y="{(T+B)/2:.0f}" font-size="12" fill="#374151" '
             f'text-anchor="middle" transform="rotate(-90 26 {(T+B)/2:.0f})">|Δln ∇²ρ|</text>')

    # 参考斜线（灰色，避免与数据点颜色混淆；超出上边界即截断）
    # 标签位置各异：两条线的末端都落在右上角，会互相压住，所以 k=3.86 的标签
    # 挂在线的中段，k=1.95 的挂在末端。
    for k, frac in ((1.95, 0.97), (3.86, 0.46)):
        dr_a = 0.002
        dr_b = min(0.34, (YMAX * 0.96) / k)
        o.append(f'<line x1="{px(dr_a):.1f}" y1="{py(k*dr_a):.1f}" '
                 f'x2="{px(dr_b):.1f}" y2="{py(k*dr_b):.1f}" '
                 f'stroke="#9ca3af" stroke-width="1.4" stroke-dasharray="6 4"/>')
        dr_l = dr_a + (dr_b - dr_a) * frac
        o.append(f'<text x="{px(dr_l)+7:.1f}" y="{py(k*dr_l)+4:.1f}" font-size="11" '
                 f'fill="#4b5563" paint-order="stroke" stroke="#ffffff" stroke-width="3">'
                 f'k={k:.2f}</text>')

    # 数据点
    for ep in ORDER:
        sel = [p for p in pts if p[0] == ep]
        if not sel:
            continue
        color = COLORS[ep][0]
        for _ep, dr, dln, _c in sel:
            o.append(f'<circle cx="{px(dr):.1f}" cy="{py(min(dln, YMAX)):.1f}" r="4.4" '
                     f'fill="{color}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1"/>')

    # 图例：左上空白区（该区域没有数据点）
    ly = T + 18
    for ep in ORDER:
        sel = [p for p in pts if p[0] == ep]
        if not sel:
            continue
        color, name = COLORS[ep]
        o.append(f'<circle cx="{L+26}" cy="{ly+4}" r="4.4" fill="{color}"/>')
        o.append(f'<text x="{L+38}" y="{ly+8}" font-size="11.5" fill="#374151">'
                 f'{name}  n={len(sel)}</text>')
        ly += 19

    # 两条注释：说明"误差大小主要由位移量决定"
    o.append(f'<text x="{px(0.075):.0f}" y="{py(0.585):.0f}" font-size="11.5" fill="#6b7280" '
             f'text-anchor="middle" paint-order="stroke" stroke="#ffffff" stroke-width="3">'
             f'位移大 → 误差大</text>')
    o.append(f'<text x="{px(0.0062):.0f}" y="{py(0.17):.0f}" font-size="11.5" fill="#6b7280" '
             f'text-anchor="middle" paint-order="stroke" stroke="#ffffff" stroke-width="3">'
             f'位移小 → 斜率再大也无妨</text>')
    o.append("</svg>")

    out = os.path.join("..", "docs", "sens_k.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print(f"wrote {out}  ({len(pts)} points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
