#!/usr/bin/env python3
"""从 Gaussian 日志收集能量、耗时、<S**2> 与终止状态，输出一份 json。

放在 cu04 上跑（日志在那儿）。这份 json 之后被 `make_eval_config.py` 吃进去
补 `energy_ha` 字段。

为什么顺手要收 <S**2>：`build_gjf_batch.py` 按「总电子数偶数 ⇒ 单重态」
定了多重度，这是个可复现的默认规则但不是化学判断。若某分子其实是三重态，
PBE0 单点会收敛到一个「单重态解」，QTAIM 会跟着全错，而这种错不会报错。
<S**2> 是唯一廉价的自查手段：单重态应严格为 0。

用法：
    python collect_energies.py /tmp/qce/gjf [-o energies.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

SCF = re.compile(r"SCF Done:\s+E\(\S+\)\s*=\s*(-?\d+\.\d+)")
S2 = re.compile(r"<S\*\*2>\s*=\s*(\d+\.\d+)")
# 注意：**闭壳层限制性计算（E(RPBE1PBE)）根本不打印 <S**2>**，因为自旋被
# 约束为 0。原注释写「用 <S**2> 复核单重态假定」是错的——那条路走不通。
# 现能做的只是：若日志里出现 <S**2> 且不为 0，说明跑成了开壳层，必须查；
# 若压根没出现，只能说明走的是限制性路径，**不能证明基态是单重态**。
ELAPSED = re.compile(r"Elapsed time:\s+(\d+) days\s+(\d+) hours\s+(\d+) minutes\s+([\d.]+) seconds")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="/tmp/qce/gjf")
    ap.add_argument("-o", "--out", default="energies.json")
    a = ap.parse_args(argv[1:])

    rec: dict[str, dict] = {}
    rows = []
    for p in sorted(Path(a.dir).glob("*.log")):
        name = p.stem
        if name.endswith(".mwf"):
            continue
        # 批处理日志（batch45 / retry1 / hx / monitor…）也在这个目录里，
        # 它们没有 SCF Done、也没有 Elapsed time，混进来会直接崩。
        if not (name.endswith("_orig") or name.endswith("_mlip")):
            continue
        txt = p.read_text(errors="replace")
        e = SCF.findall(txt)
        s2 = S2.findall(txt)
        m = ELAPSED.search(txt)
        secs = (int(m.group(1)) * 86400 + int(m.group(2)) * 3600
                + int(m.group(3)) * 60 + float(m.group(4))) if m else None
        term = ("Normal" if "Normal termination" in txt
                else "Error" if "Error termination" in txt else "未完成")
        if "_orig" in name:
            mid, side = name[: -len("_orig")], "orig"
        elif "_mlip" in name:
            mid, side = name[: -len("_mlip")], "mlip"
        else:
            mid, side = name, "?"
        rec.setdefault(mid, {})[side] = float(e[-1]) if e else None
        rows.append({"name": name, "mol": mid, "side": side,
                     "e_ha": float(e[-1]) if e else None,
                     "n_scf": len(e),
                     "s2_last": float(s2[-1]) if s2 else None,
                     "elapsed_s": secs, "term": term})

    json.dump(rec, open(a.out, "w"), indent=1)
    print(f"{'name':<16}{'E(Ha)':>16}{'SCF':>5}{'<S2>':>8}{'min':>7}  term")
    for r in rows:
        print(f"{r['name']:<16}{('%.8f' % r['e_ha']) if r['e_ha'] else '-':>16}"
              f"{r['n_scf']:>5}{('%.3f' % r['s2_last']) if r['s2_last'] is not None else '-':>8}"
              f"{(r['elapsed_s'] / 60) if r['elapsed_s'] is not None else float('nan'):>7.1f}"
              f"  {r['term']}")
    open_shell = [r for r in rows if r["s2_last"] is not None]
    bad = [r for r in open_shell if r["s2_last"] > 1e-6]
    if bad:
        print(f"\n注意：{len(bad)} 个作业的 <S**2> 不为 0，单重态假定不成立：")
        for r in bad:
            print(f"  {r['name']} <S2>={r['s2_last']}")
    if not open_shell:
        print("\n没有一份日志打印 <S**2>：全部走的是限制性（闭壳层）路径。"
              "这**不能**证明基态是单重态，只说明自旋被约束住了。")
    print(f"\n-> {a.out}（{len(rec)} 个分子）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
