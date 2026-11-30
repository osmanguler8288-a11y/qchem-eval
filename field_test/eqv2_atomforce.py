#!/usr/bin/env python3
"""逐原子力：EqV2 在「起始几何」和「弛豫末几何」上对每个原子各施加多少力。

## 为什么需要这个脚本

`relax_pool.json` 只留了 `fmax_start` / `fmax_end` 两个标量 —— 逐原子力在
`relax_one()` 里算出来就被丢掉了。要做 instance-level（每根键）的判据，就
必须知道**是哪几个原子**在受力，而不是整分子最大受力是多少。

这里**不重做弛豫**，只对两个既定几何各做一次单点：成本约 1 s/分子，与弛豫
的几十步无关。所以它不会改变任何已有结果，只是把当初被丢掉的那部分输出补回来。

## 两个力各是什么，哪个能用

- `f_start`：把 **DFT 几何**喂给 EqV2，模型认为每个原子该往哪边推、推多大。
  这是「模型对这个环境的判断」，**不需要参照几何就能算**（起始几何就是你输进
  去的那份），所以部署时白拿。语义上它是「模型将要把这个原子搬多远」的先兆。
- `f_end`：**弛豫末几何**上的残余力。28 个分子全部收敛，fmax_end 落在
  0.028–0.050 eV/Å，这个量程基本就是收敛判据本身，**信息量接近于零**。
  留着是为了让「残余力没有信号」这个结论可复现，不是为了当特征。

## 几何必须与 relax_pool 完全一致

盒子是固定边长 30 Å、分子先平移再居中（`eqv2_relax.in_box`）。如果这里换了
盒子，力就不是当初那批力，逐分子与 `fmax_start` 对不上。所以直接调 `in_box`，
不自己写。

用法：
    python eqv2_atomforce.py jobs.txt -o atomforce.json
    # jobs.txt 每行：run_id<TAB>mol_id<TAB>起始xyz<TAB>末态xyz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from ase.io import read

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eqv2_relax as er   # noqa: E402


def one(job: dict, calc) -> dict:
    src = read(job["start"])
    src.pbc = False
    src.cell = np.zeros((3, 3))
    atoms = er.in_box(src, 12.0, 30.0)          # 与 relax_pool 同参数
    atoms.calc = calc
    e0 = float(atoms.get_potential_energy())
    f0 = atoms.get_forces()

    end = read(job["end"])
    end.pbc = False
    end.cell = np.zeros((3, 3))
    atoms2 = er.in_box(end, 12.0, 30.0)
    # 末态文件已是弛豫结果，但 in_box 会重新平移；平移不影响力
    atoms2.calc = calc
    e1 = float(atoms2.get_potential_energy())
    f1 = atoms2.get_forces()

    sym = list(atoms.get_chemical_symbols())
    if sym != list(atoms2.get_chemical_symbols()):
        # 原子顺序错位的话，逐原子力对比全是垃圾，宁可报错
        raise RuntimeError(f"{job['run_id']}: 起始/末态元素序列不一致")

    return {
        "run_id": job["run_id"],
        "mol_id": job["mol_id"],
        "n_atoms": len(sym),
        "symbols": sym,
        # 坐标一起存：算「拉伸力」（两个原子受力差在键轴上的投影）必须有键轴，
        # 而键轴只能从几何来。盒子是 30 Å，坐标是 in_box 之后的，与弛豫一致。
        "pos_start": np.round(atoms.get_positions(), 6).tolist(),
        "pos_end": np.round(atoms2.get_positions(), 6).tolist(),
        "f_start": np.round(f0, 6).tolist(),
        "f_end": np.round(f1, 6).tolist(),
        "fmax_start": float(np.linalg.norm(f0, axis=1).max()),
        "fmax_end": float(np.linalg.norm(f1, axis=1).max()),
        "energy_start_eV": e0,
        "energy_end_eV": e1,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("-o", "--output", default="atomforce.json")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    a = ap.parse_args(argv[1:])

    jobs = []
    with open(a.jobs, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln.strip() or ln.startswith("#"):
                continue
            p = ln.split("\t")
            if len(p) != 4:
                raise SystemExit(f"jobs 格式错（要 4 列 tab 分隔）：{ln!r}")
            jobs.append(dict(zip(("run_id", "mol_id", "start", "end"), p)))
    print(f"{len(jobs)} 个 run", flush=True)

    calc = er.make_calc(a.device, None)
    out, t0 = {}, time.time()
    for i, j in enumerate(jobs, 1):
        try:
            rec = one(j, calc)
        except Exception as exc:
            print(f"[{i}/{len(jobs)}] FAIL {j['run_id']}: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            out[j["run_id"]] = {"run_id": j["run_id"], "mol_id": j["mol_id"],
                                "error": f"{type(exc).__name__}: {exc}"}
            continue
        out[j["run_id"]] = rec
        print(f"[{i}/{len(jobs)}] {j['run_id']:<14s} n={rec['n_atoms']:>3d} "
              f"fmax0={rec['fmax_start']:.3f} fmax1={rec['fmax_end']:.3f} "
              f"t={time.time() - t0:.0f}s", flush=True)

    with open(a.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    ok = sum(1 for v in out.values() if "error" not in v)
    print(f"\n{ok}/{len(jobs)} 成功 -> {a.output}  "
          f"用时 {(time.time() - t0) / 60:.1f} min", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
