#!/usr/bin/env python3
"""P0-A 的决定性实验：把起点打乱一点，再弛豫一次，看 dr 还在不在。

## 要回答的问题

`dr = r_mlip − r_ref`，而 `r_ref` 是 **DFT 几何**。部署时你拿不到它。
但部署时你**确实会有一个起点** —— 就是你自己搭出来、喂给 MLIP 的那份结构。
所以部署时能白拿的是：

    dr_deploy = r_mlip − r_start_自己的

问题变成一句话：**`|dr_deploy|` 还是不是 `|dr|`？**

  · 是 → `|dr|` 可部署，v0.10 §4.7 的结论成立，P2 该改特征。
  · 不是 → `|dr|` 只是「拿 DFT 当起点」才有的诊断量，P2 不能把它算进收益。

## 为什么用「扰动起点」而不是「搭模板」

搭模板（SMILES→三维→对接 TiCl4）最接近真实部署，但那需要重建 18 个配合物的
配位几何，本身是个大工程，而且模板质量会混进来当噪声。
「给 DFT 几何加高斯噪声再弛豫」只改一个变量（起点偏离多远），
能把「起点偏离 → 信号衰减」画成一条曲线。曲线平，说明信号稳；曲线陡，
说明 `dr` 就是起点专属的。

## 怎么用（在 cu07 的 /localdata/mqh/desc-bench 下）

    .../conda-env/bin/python scripts/perturb_start.py \
        TISHEI.xyz BARQIV.xyz XUYCAV.xyz --sigma 0.03 0.10 --outdir geom_pert

每个 sigma 单独跑一次弛豫，seed 固定所以可复现。
产出：
    geom_pert/{MOL}.p030.eqv2.xyz    弛豫末态
    geom_pert/{MOL}.p030.start.xyz   打乱后的起点（部署口径的「你手上那份」）
    geom_pert/perturb.json           记录

## 一个坑

`eqv2_relax.relax_one` 内部会 `in_box()` 把分子平移居中，所以末态坐标和起点
**不在同一个参考系**。算键长不受影响（键长是相对的），所以这里不做对齐；
但如果你想算「单原子位移」，必须先 Kabsch 对齐，别直接减。

用法（本地对比，拿到 geom_pert 之后）：
    python perturb_cmp.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eqv2_relax import make_calc, relax_one  # noqa: E402


def perturb(path: str, sigma: float, seed: int, outdir: str) -> str:
    """给每个原子加独立高斯位移，写出新起点。原子顺序与元素不变。"""
    atoms = read(path)
    rng = np.random.default_rng(seed)
    d = rng.normal(0.0, sigma, size=(len(atoms), 3))
    atoms.set_positions(atoms.get_positions() + d)
    stem = Path(path).stem
    tag = f"{int(round(sigma * 1000)):03d}"
    out = os.path.join(outdir, f"{stem}.p{tag}.start.xyz")
    write(out, atoms, format="xyz")
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", nargs="+", help="tmQM+ 的 DFT 几何（弛豫起点）")
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.03, 0.10],
                    help="高斯扰动标准差（Å）。0.03 约等于化学上「同一个结构」，"
                         "0.10 已经接近换一个构象")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--outdir", default="geom_pert")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--vacuum", type=float, default=12.0)
    ap.add_argument("--opt", default="bfgs", choices=["bfgs", "fire"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-neighbors", type=int, default=None,
                    help="默认沿用 checkpoint 的 20。别乱改，改了能量差 2.3 eV")
    args = ap.parse_args(argv[1:])

    os.makedirs(args.outdir, exist_ok=True)
    calc = make_calc(args.device, args.max_neighbors)

    recs = []
    for xyz in args.xyz:
        for s in args.sigma:
            tag = f"{int(round(s * 1000)):03d}"
            start = perturb(xyz, s, args.seed, args.outdir)
            print(f"[{Path(xyz).stem} σ={s}] 起点已写出 {start}", flush=True)
            rec = relax_one(start, args.outdir, args.fmax, args.steps,
                            args.vacuum, args.opt, calc, args.device,
                            tag="")
            rec["sigma_A"] = s
            rec["seed"] = args.seed
            rec["start_xyz"] = start
            rec["src_xyz"] = xyz
            print(f"  {rec['n_steps']} 步｜收敛={rec['converged']}｜"
                  f"fmax_end={rec['fmax_end_eV_per_A']:.3f}｜"
                  f"RMSD={rec['displacement_rmsd_A']:.3f} Å｜"
                  f"{rec['wall_seconds']:.0f}s", flush=True)
            recs.append(rec)

    # relax_one 会把输出写成 {start的stem}.eqv2.xyz，即 {MOL}.p030.start.eqv2.xyz，
    # 名字难看但不会撞车。整理一下方便后续按 MOL + sigma 找。
    for rec in recs:
        src = rec["output"]
        dst = src.replace(".start.eqv2.xyz", f".eqv2.xyz")
        if os.path.exists(src) and not os.path.exists(dst):
            os.replace(src, dst)
            rec["output"] = dst

    jf = os.path.join(args.outdir, "perturb.json")
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=2, ensure_ascii=False)
    print(f"\n记录 -> {jf}（{len(recs)} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
