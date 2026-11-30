#!/usr/bin/env python3
"""把扩出来的样本并进 eval_config.json，生成新的配置。

单一入口原则：评测的所有输出都必须由「config + 脚本」重建，不能手改 CSV。
扩到 25 个分子后手写 config 不现实（50 条路径），所以这里做一层生成。
生成的 config 仍然是人可读的 JSON，diff 得出来。

为什么不用 pandas：本机（Windows，study 目录下的整套脚本）没有装 pandas，
而远端 conda-env 里的 pandas 只能在 cu07 上用。原来这脚本 import pandas 就
直接 ModuleNotFoundError，在多机之间搬脚本时这是第二个踩到的坑
（第一个是 build_gjf_batch.py 同样的原因）。这里只用 csv 模块，
两行代码的差别，换来在任意一台机器上都能跑。

用法：
    python make_eval_config.py --base eval_config.json \
        --samples sample/sample_A.csv sample/sample_B.csv \
        --xyzdir sample/xyz --qtaimdir qtaim \
        --energies sample/energies.json --out eval_config_v2.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys


def read_samples(paths):
    """按 mol_id 去重，保留第一次出现的行。列名不要求完全一致。

    sample_A.csv 列序是 idx,...,stratum,set；sample_B.csv 是 mol_id,dTiC,...
    label 用 DictReader 取，这两个文件的列集合不同但交集足够。
    """
    tab = {}
    for p in paths:
        with open(p, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mid = (row.get("mol_id") or "").strip()
                if mid and mid not in tab:
                    tab[mid] = row
    return tab


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="eval_config.json")
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--xyzdir", default="sample/xyz")
    ap.add_argument("--qtaimdir", default="qtaim")
    ap.add_argument("--energies", default="")
    ap.add_argument("--out", default="eval_config_v2.json")
    # mn100 那一档是 TISHEI 专属的分布外实验（EqV2 全边图），
    # 新样本一律用训练同分布的 mn20，避免把两件事混在一起报。
    ap.add_argument("--max-neighbors", type=int, default=20)
    a = ap.parse_args(argv[1:])

    cfg = json.load(open(a.base, encoding="utf-8"))
    pilot = {r["mol_id"] for r in cfg["runs"]}
    en = {}
    if a.energies and os.path.exists(a.energies):
        en = json.load(open(a.energies, encoding="utf-8"))

    tab = read_samples(a.samples)
    added, skipped = [], []
    for mid, r in tab.items():
        if mid in pilot:
            skipped.append((mid, "已在先导集"))
            continue
        ref_cp = os.path.join(a.qtaimdir, f"{mid}_orig.CPprop.txt")
        mlp_cp = os.path.join(a.qtaimdir, f"{mid}_mlip.CPprop.txt")
        ref_xyz = os.path.join(a.xyzdir, f"{mid}.xyz")
        mlp_xyz = os.path.join(a.xyzdir, f"{mid}.eqv2.xyz")
        miss = [p for p in (ref_cp, mlp_cp, ref_xyz, mlp_xyz)
                if not os.path.exists(p)]
        if miss:
            skipped.append((mid, "缺 " + ",".join(os.path.basename(m) for m in miss)))
            continue
        e = en.get(mid, {})
        tag = " ".join(x for x in ("MLIP relax (training setting)",
                                   f"set {r.get('set') or '?'}",
                                   (r.get("stratum") or "").strip()) if x)
        cfg["runs"].append({
            "run_id": f"{mid}/mn{a.max_neighbors}",
            "mol_id": mid,
            "max_neighbors": a.max_neighbors,
            "geom_tag": tag,
            "ref": {"cpprop": ref_cp, "xyz": ref_xyz,
                    "energy_ha": e.get("orig")},
            "mlip": {"cpprop": mlp_cp, "xyz": mlp_xyz,
                     "energy_ha": e.get("mlip")},
        })
        added.append(mid)

    cfg["schema_version"] = "0.2"
    cfg["note"] = (cfg.get("note", "") +
                   f"  扩样本 {len(added)} 个（第三步），阈值仍未标定。")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)

    print(f"并入 {len(added)} 个 run，跳过 {len(skipped)} 个")
    for mid, why in skipped:
        print(f"  SKIP {mid:<8s} {why}")
    print(f"共 {len(cfg['runs'])} 个 run -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
