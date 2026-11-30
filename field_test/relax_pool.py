#!/usr/bin/env python3
"""批量弛豫候选池：多进程 + 每个分子一份结果。

为什么单写一个驱动而不是循环调 eqv2_relax.py：
  1) `eqv2_relax.py` 每次运行都会重写 `relax_summary.json`，
     并行跑就互相覆盖；
  2) 每次运行都要重新加载 checkpoint（约 10 s），130 个分子白扔 20 分钟；
  3) 每个进程的 `calc` 应该复用，否则 graph 构建的开销也重复付。

线程数：OMP_NUM_THREADS 必须显式压到 8 左右。实测 27 原子分子在
128 线程下 6 次力调用要 15 s，压到 8 线程只要 4 s —— 小体系上
全核并行的调度开销远大于收益。真正该并的是**分子**，不是核。

用法：
    python relax_pool.py --pool pool_ti --out geom_pool --jobs 8 --fmax 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eqv2_relax as er   # noqa: E402


_G: dict = {}


def _init(device: str) -> None:
    _G["calc"] = er.make_calc(device, None)
    _G["device"] = device


def _one(job: tuple[str, str, float, int, str]) -> dict:
    path, outdir, fmax, steps, tag = job
    try:
        rec = er.relax_one(path, outdir, fmax, steps, 12.0, "bfgs",
                           _G["calc"], _G["device"], 30.0, tag)
    except Exception as exc:                     # 单个失败不该拖垮整批
        rec = {"name": Path(path).stem + tag, "source": path,
               "error": f"{type(exc).__name__}: {exc}"}
    return rec


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="pool_ti")
    ap.add_argument("--out", default="geom_pool")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="逗号分隔的分子名，只跑这些")
    a = ap.parse_args(argv[1:])

    os.makedirs(a.out, exist_ok=True)
    paths = sorted(str(p) for p in Path(a.pool).glob("*.xyz"))
    if a.only:
        want = {s.strip() for s in a.only.split(",") if s.strip()}
        paths = [p for p in paths if Path(p).stem in want]
    if not paths:
        print("没有输入")
        return 2
    print(f"{len(paths)} 个分子，{a.jobs} 进程，{os.environ.get('OMP_NUM_THREADS')} 线程/进程",
          flush=True)

    done = set()
    state = os.path.join(a.out, "_done.json")
    if os.path.exists(state):
        done = set(json.load(open(state)))
        print(f"已完成 {len(done)} 个，跳过", flush=True)
    todo = [p for p in paths if Path(p).stem + a.tag not in done]
    print(f"待跑 {len(todo)} 个", flush=True)

    import multiprocessing as mp
    ctx = mp.get_context("fork")
    t0 = time.time()
    results: list[dict] = []
    with ctx.Pool(a.jobs, initializer=_init, initargs=(a.device,)) as pool:
        jobs = [(p, a.out, a.fmax, a.steps, a.tag) for p in todo]
        for i, rec in enumerate(pool.imap_unordered(_one, jobs), 1):
            results.append(rec)
            if "error" in rec:
                print(f"[{i}/{len(todo)}] FAIL {rec['name']}: {rec['error']}", flush=True)
            else:
                print(f"[{i}/{len(todo)}] {rec['name']:<10s} "
                      f"n={rec['n_atoms']:>3d} steps={rec['n_steps']:>3d} "
                      f"conv={int(rec['converged'])} "
                      f"f0={rec['fmax_start_eV_per_A']:.2f} "
                      f"rmsd={rec['displacement_rmsd_A']:.3f} "
                      f"t={rec['wall_seconds']:.0f}s", flush=True)
                done.add(rec["name"])
                if i % 10 == 0:
                    json.dump(sorted(done), open(state, "w"))
    json.dump(sorted(done), open(state, "w"))

    summ = os.path.join(a.out, "relax_pool.json")
    old = []
    if os.path.exists(summ):
        old = json.load(open(summ))
    by = {r["name"]: r for r in old if "name" in r}
    for r in results:
        by[r["name"]] = r
    json.dump(list(by.values()), open(summ, "w"), indent=1, ensure_ascii=False)
    print(f"\n{len(results)} 个完成，用时 {(time.time() - t0) / 60:.1f} min -> {summ}",
          file=sys.stderr)
    ok = [r for r in results if "error" not in r]
    if ok:
        conv = sum(1 for r in ok if r["converged"])
        print(f"收敛 {conv}/{len(ok)}；RMSD 中位 "
              f"{np.median([r['displacement_rmsd_A'] for r in ok]):.3f} Å", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
