#!/usr/bin/env python3
"""从 Gaussian / Multiwfn 日志里把「复核一个分子到底花多少核时」量出来。

## 为什么不再用常数

`budget_eval.py` 原来写死 `CORE_H_PER_MOL = 32`（"40 原子量级：2 份额定单点 +
2 次 Multiwfn，8 核"）。这个数字是拍的，而且拍得偏高、偏平：

  - 偏高：真实复核只需要**一次** PBE0 单点（在待评的那份几何上）+ **一次**
    Multiwfn。参照侧的单点是本研究为了拿真值才付的钱，日常复核不付。
  - 偏平：30 原子的 MAPHAN 和 50 原子的 COKGIS 实测差 3 倍以上，用同一个常数
    会让"该先复核谁"这个问题在成本维度上退化成一个假的均匀分布。

成本一旦是常数，"用更低成本减少漏放"就只能靠召回率单独说话，等于把第 4 步
要回答的问题抽掉一半。所以这里逐分子实测。

## 口径

    核时 = 墙钟小时 × 实际用到的线程数

线程数从 Gaussian 日志里的 `Will use up to N processors via shared memory.`
读，不从 .gjf 读 —— %nprocshared 写的是想要的核数，日志里那句才是真拿到的
（被别的作业挤掉时两者不一样，而这台机器上经常不一样）。

Multiwfn 没有自报时间，用批处理日志里 `SP DONE|SP REUSE <name>` 到
`QTAIM OK <name>` 两条带时间戳的行相减得到墙钟，线程数取 OMP_NUM_THREADS。

用法：
    python core_h.py --logdir /tmp/qce/gjf --batch /tmp/qce/gjf/batch45.log \
        --out core_h.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime

ELAPSED_RE = re.compile(
    r"Elapsed time:\s+(\d+) days\s+(\d+) hours\s+(\d+) minutes\s+([\d.]+) seconds")
PROC_RE = re.compile(r"Will use up to\s+(\d+) processors")
MWF_RE = re.compile(r"^\[(\d\d:\d\d:\d\d)\]\s+(SP DONE|SP REUSE|QTAIM OK)\s+(\S+)")


def sp_hours(logpath):
    """返回 (核时, 墙钟小时, 线程数)；读不到就 (None, None, None)。"""
    try:
        txt = open(logpath, encoding="utf-8", errors="replace").read()
    except OSError:
        return None, None, None
    if "Normal termination" not in txt:
        return None, None, None
    m = None
    for m in ELAPSED_RE.finditer(txt):
        pass                       # 取最后一条：多步作业里它才是总时间
    if not m:
        return None, None, None
    h = int(m.group(1)) * 24 + int(m.group(2)) + int(m.group(3)) / 60 \
        + float(m.group(4)) / 3600
    p = PROC_RE.search(txt)
    nproc = int(p.group(1)) if p else 8
    return h * nproc, h, nproc


def mwf_hours(batch_logs, nproc):
    """从批处理日志里算每个分子 Multiwfn 那段的墙钟。

    同一天内跑完的假设：日志只有 HH:MM:SS，跨零点的作业时间会算成负数。
    遇到负值就丢掉这一条，宁可少一个数也不用错的数。
    """
    out = {}
    for p in batch_logs:
        if not os.path.exists(p):
            continue
        start = {}
        for ln in open(p, encoding="utf-8", errors="replace"):
            m = MWF_RE.match(ln.strip())
            if not m:
                continue
            # QTAIM 那行的名字后面跟一个冒号（"QTAIM OK HIXYES_orig: 87 CPs"），
            # 而 SP DONE 那行后面直接是空格。第一版没剥冒号，两边 key 对不上，
            # 结果 qtaim_h 全是 "-"——静默丢失，不报错。
            t, kind, name = m.group(1), m.group(2), m.group(3).rstrip(":")
            if kind in ("SP DONE", "SP REUSE"):
                start[name] = t
            elif name in start:
                a = datetime.strptime(start.pop(name), "%H:%M:%S")
                b = datetime.strptime(t, "%H:%M:%S")
                dt = (b - a).total_seconds()
                if dt >= 0:
                    out[name] = dt / 3600 * nproc
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="/tmp/qce/gjf")
    ap.add_argument("--batch", nargs="*", default=[],
                    help="批处理日志（含 [HH:MM:SS] SP DONE / QTAIM OK 行）")
    ap.add_argument("--mwf-nproc", type=int, default=8)
    ap.add_argument("--out", default="core_h.json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv[1:])

    mwf = mwf_hours(a.batch, a.mwf_nproc)

    res = {}
    for fn in sorted(os.listdir(a.logdir)):
        if not fn.endswith(".log") or ".mwf." in fn:
            continue
        base = fn[:-4]
        if not (base.endswith("_orig") or base.endswith("_mlip")):
            continue
        mid = base.rsplit("_", 1)[0]
        side = base.rsplit("_", 1)[1]
        ch, wh, np_ = sp_hours(os.path.join(a.logdir, fn))
        if ch is None:
            continue
        rec = res.setdefault(mid, {})
        rec[side] = round(ch, 2)
        rec[f"{side}_wall_h"] = round(wh, 3)
        rec[f"{side}_nproc"] = np_
        if side == "mlip":
            q = mwf.get(base)
            if q is not None:
                rec["qtaim_h"] = round(q, 2)

    for mid, r in res.items():
        # 复核成本 = 待评几何上一次 PBE0 单点 + 一次 Multiwfn 拓扑分析
        parts = [r.get("mlip"), r.get("qtaim_h")]
        r["total"] = round(sum(x for x in parts if x is not None), 2) \
            if any(x is not None for x in parts) else None
        # 本研究为了拿真值额外付掉的参照侧单点，单列，不进成本
        r["ref_only"] = r.get("orig")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, sort_keys=True)

    if not a.quiet:
        print(f"{'mol':<9}{'SP_mlip':>9}{'QTAIM':>8}{'total':>8}"
              f"{'nproc':>7}{'SP_orig':>9}")
        for mid in sorted(res):
            r = res[mid]
            def g(k, d="-"):
                v = r.get(k)
                return f"{v:.1f}" if isinstance(v, (int, float)) else d
            print(f"{mid:<9}{g('mlip'):>9}{g('qtaim_h'):>8}{g('total'):>8}"
                  f"{str(r.get('mlip_nproc', '-')):>7}{g('orig'):>9}")
        tot = [r["total"] for r in res.values() if r.get("total")]
        if tot:
            tot.sort()
            mid_i = tot[len(tot) // 2]
            print(f"\n{len(tot)} 个分子，复核成本中位 {mid_i:.1f} 核时，"
                  f"范围 {tot[0]:.1f}–{tot[-1]:.1f}")
            print(f"常数假设 32 核时/分子 → 实际中位差 {mid_i / 32:.2f}×")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
