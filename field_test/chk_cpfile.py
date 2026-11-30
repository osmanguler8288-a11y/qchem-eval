#!/usr/bin/env python3
"""CPprop 文件完整性核查 —— 全 29 个 run 一次性过一遍。

## 为什么单独立这一步

复核 31 个拓扑标签时发现 HIXYES 两侧的 CPprop **临界点坐标只差 1e-10 Å**，
但两个几何的键长差到 0.047 Å。物理上不可能：几何不同，密度场就不同，临界点
必然移动（0.05 Å 的键长变化会把 BCP 挪 0.02 Å 量级，不是 1e-10）。

这类错误不会让任何程序报错：数字齐全、格式正确、配对成功、偏差算得出来。
它只会安静地把一批「偏差≈0」的假好样本塞进分母，或者把同一批数换个键名
塞进去得到假的大偏差。所以要有一条独立的最小核查。

## 三条判据，都只用 CPprop 自带的数

1. **临界点集合是否逐位相同**：把两侧 CP 按核临界点质心对齐后取对称 Hausdorff
   距离。≈0 意味着两边是同一份波函数跑了两遍。
2. **从核临界点重建的几何更像哪一侧**：CPprop 里每个 (3,-3) 带
   `Corresponding nucleus: k(E)`，等于自带一份几何。与 `atomforce.json` 的
   pos_start / pos_end 比逐原子最大偏差。
3. **重建几何本身是否可用**：核 CP 数与原子数一致、元素序列与 xyz 一致。

## 两个坑，都是自己踩出来的

· **不能比「标签里的 lost/new 数」与「全分子 ΔBCP」**。标签只覆盖 scope 内的
  Ti 配位键，ΔBCP 是全分子的（含 C-H、氢键、长程接触）。两者本来就不该相等。
  第一版拿它当判据，29 个 run 里报了 8 个假警。真正的逐键核对在 `audit_topo.py`。

· **几何太接近时不能说「像哪一侧」**。XUYCAV 的弛豫 RMSD 只有 0.008 Å、
  HIXYES 0.023 Å，而核临界点与原子核本身就有 ~0.02 Å 的数值偏移 ——
  两个几何的差别比测量误差还小，此时任何 start/end 判定都是噪声。
  所以先算 Δgeom，小于 0.06 Å 一律标「不可分辨」。

用法：
    python chk_cpfile.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_topo as A

HERE = os.path.dirname(os.path.abspath(__file__))
SAME_TOL = 1e-6        # Hausdorff 小于此值 = 同一份波函数
NEAR_TOL = 5e-3        # 小于此值 = 基本同一份（只差收敛噪声）
GEOM_TOL = 0.30        # 重建几何对不上任何一侧的上限
DISTINGUISH_A = 0.06   # 两个几何的 RMSD 小于此值时不判 start/end
MARGIN_A = 0.05        # |d_end - d_start| 小于此值视为判不出来


def hausdorff(pa, pb):
    """对称 Hausdorff 距离（质心对齐后）。两侧数量不同也能算。"""
    if len(pa) == 0 or len(pb) == 0:
        return float("nan")
    a = pa - pa.mean(0)
    b = pb - pb.mean(0)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(max(d.min(1).max(), d.min(0).max()))


def which_geom(x_cp, p_start, p_end, delta):
    """重建几何更像 start 还是 end。

    不能只看 d0 < d1 就下结论：核临界点相对原子核本身有 ~0.02 Å 的数值偏移，
    两条几何又可能只差 0.02 Å。所以要求 **|d1-d0| 明显大于噪声** ——
    取 0.05 Å 作裕度；小于裕度就老实说「不可分辨」，不硬判。
    """
    if delta < DISTINGUISH_A:
        return "不可分辨"
    x = x_cp - x_cp.mean(0)
    d0 = float(np.linalg.norm(x - (p_start - p_start.mean(0)), axis=1).max())
    d1 = float(np.linalg.norm(x - (p_end - p_end.mean(0)), axis=1).max())
    if min(d0, d1) > GEOM_TOL:
        return "?"
    if abs(d1 - d0) < MARGIN_A:
        return "不可分辨"
    return "start" if d0 < d1 else "end"


def main() -> int:
    af = {k: v for k, v in json.load(open("eqv2_stats/atomforce.json", encoding="utf-8")).items()
          if "error" not in v}
    runs = json.load(open("eval_config_v2.json", encoding="utf-8"))["runs"]

    hdr = (f"{'run':14s}{'nCP_r':>6}{'nCP_m':>6}{'BCP_r':>6}{'BCP_m':>6}"
           f"{'CP-Hausdorff':>14}{'Δgeom':>8}{'ref像':>9}{'mlip像':>9}  判定")
    print("CPprop 完整性核查\n")
    print(hdr)
    print("-" * (len(hdr) + 4))

    bad = []
    for run in runs:
        rid = run["run_id"]
        if rid not in af:
            print(f"{rid:14s} 缺 atomforce 数据，跳过")
            continue
        sym = af[rid]["symbols"]
        p0 = np.asarray(af[rid]["pos_start"], float)
        p1 = np.asarray(af[rid]["pos_end"], float)
        delta = float(np.sqrt((((p1 - p1.mean(0)) - (p0 - p0.mean(0))) ** 2).sum(1).mean()))

        res = {}
        for side in ("ref", "mlip"):
            cps = A.parse_cp(os.path.join(HERE, run[side]["cpprop"]))
            g, err = A.geometry_from_cp(cps, sym)
            res[side] = {"cps": cps, "bcp": [c for c in cps if c["type"] == "3,-1"],
                         "geom": g, "err": err}
        r, m = res["ref"], res["mlip"]

        hd = hausdorff(np.array([c["pos"] for c in r["cps"]]),
                       np.array([c["pos"] for c in m["cps"]]))
        wr = which_geom(r["geom"], p0, p1, delta) if r["geom"] is not None else "?"
        wm = which_geom(m["geom"], p0, p1, delta) if m["geom"] is not None else "?"

        verdict = []
        if hd == hd and hd < NEAR_TOL:
            verdict.append("两侧CP相同" if hd < SAME_TOL else f"两侧CP近乎相同({hd:.1e})")
        if wr not in ("start", "不可分辨"):
            verdict.append(f"ref实为{wr}")
        if wm not in ("end", "不可分辨"):
            verdict.append(f"mlip实为{wm}")
        if r["err"] or m["err"]:
            verdict.append("几何重建失败:" + (r["err"] or m["err"]))

        tag = "正常" if not verdict else "/".join(verdict)
        if verdict:
            bad.append((rid, verdict))
        print(f"{rid:14s}{len(r['cps']):>6}{len(m['cps']):>6}"
              f"{len(r['bcp']):>6}{len(m['bcp']):>6}"
              f"{hd:>14.2e}{delta:>8.3f}{wr:>9}{wm:>9}  {tag}")

    print(f"\n汇总：{len(runs)} 个 run，异常 {len(bad)} 个")
    for rid, v in bad:
        print(f"  {rid:14s}{'/'.join(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
