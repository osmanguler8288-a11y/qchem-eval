"""体检 22 供体 + 20 双齿复合物的 .gjf 几何。

目的不是算化学，而是在决定「这批结构能不能进测评集」之前，先把三件事查清：

1. 每个复合物的 Ti 配位壳层长什么样（Ti-O 距离数、O-Ti-O 角、Ti-Cl 距离）。
   我们的评测单元是「金属-配体键」，几何不合理就谈不上给它打 QTAIM 标签。
2. 那 4 个标着 final_optimized 的芳香体系，是否真的共用同一份几何。
   round3 汇总表里它们的 Ti-O1/Ti-O2/O-Ti-O 都是 2.144 / 2.155 / 76.3，
   三位小数完全一致。若逐原子也一致，这 4 个只能算 1 个独立样本。
3. 11 个 guess 的配位壳层是否已经「像」一个双齿复合物。
   初猜的 QTAIM 标签测的是初猜的坏键，不是化学 —— 必须先优化。

用法：
    python zn_geomcheck.py zn_ext/02_双齿结构_20个
    python zn_geomcheck.py zn_ext/01_供体_22个
"""
import math
import os
import sys

import numpy as np

TI_O_CUT = 3.00      # R3a 口径：Ti-X 上界
TI_CL_CUT = 3.00
O_TI_O_MAX = 110.0   # 超过这个角就不像双齿螯合


def parse_gjf(path):
    """返回 (route, charge, mult, symbols, coords)。

    .gjf 结构：%chk/%nproc/%mem 等 % 行 → route(# 行) → 空行 → 标题 →
    空行 → 「电荷 多重度」→ 原子行 → 空行（之后可能还有连接表/基组）。
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    route, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("#"):
            route.append(s)
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].strip()[0].isalpha() is False:
                # route 可能折行；遇到非 # 且像关键词的续行就继续吃
                if lines[i].strip().startswith(("opt", "freq", "scrf", "geom", "guess",
                                                "nosymm", "int", "pop", "output", "punch",
                                                "gfinput", "symm", "6-31", "6-311",
                                                "def2", "lanl", "gen", "empirical")):
                    route.append(lines[i].strip())
                    i += 1
                else:
                    break
            break
        i += 1

    # 找「电荷 多重度」行：两个整数，且后面紧跟原子行
    chg = mult = None
    start = None
    for j in range(i, len(lines) - 2):
        parts = lines[j].split()
        if len(parts) == 2:
            try:
                c, m = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            nxt = lines[j + 1].split()
            if len(nxt) >= 4 and nxt[0].isalpha():
                chg, mult, start = c, m, j + 1
                break
    if start is None:
        raise ValueError(f"{path}: 找不到「电荷 多重度」行")

    symbols, coords = [], []
    for k in range(start, len(lines)):
        parts = lines[k].split()
        if len(parts) < 4:
            break
        try:
            xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError:
            break
        symbols.append(parts[0].capitalize())
        coords.append(xyz)

    return " ".join(route), chg, mult, symbols, np.array(coords, float)


def kabsch_rmsd(A, B):
    """对齐后逐原子 RMSD。不做这一步会得到整分子平移的假 RMSD。"""
    if A.shape != B.shape:
        return float("nan")
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    H = Ac.T @ Bc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return float(np.sqrt((((Ac @ R.T) - Bc) ** 2).sum(1).mean()))


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def analyse(path):
    route, chg, mult, sym, xyz = parse_gjf(path)
    has_ti = "Ti" in sym
    r = {"name": os.path.basename(path)[:-4], "n_atoms": len(sym),
         "charge": chg, "mult": mult, "route": route}

    if not has_ti:
        r["kind"] = "供体"
        return r

    r["kind"] = "复合物"
    it = sym.index("Ti")
    ti = xyz[it]

    # 所有 O 按到 Ti 的距离排序
    o_list = sorted(
        ((float(np.linalg.norm(xyz[i] - ti)), i) for i, s in enumerate(sym) if s == "O"))
    r["ti_o_all"] = [round(d, 3) for d, _ in o_list]
    near_o = [(d, i) for d, i in o_list if d <= TI_O_CUT]
    r["n_ti_o"] = len(near_o)
    if len(near_o) >= 2:
        (d1, i1), (d2, i2) = near_o[0], near_o[1]
        r["ti_o1"], r["ti_o2"] = round(d1, 3), round(d2, 3)
        r["o_ti_o"] = round(angle(xyz[i1], ti, xyz[i2]), 1)
    cl = sorted(float(np.linalg.norm(xyz[i] - ti))
                for i, s in enumerate(sym) if s == "Cl")
    r["ti_cl"] = [round(d, 3) for d in cl]
    r["n_ti_cl"] = sum(1 for d in cl if d <= TI_CL_CUT)

    flags = []
    if r["n_ti_o"] != 2:
        flags.append(f"Ti-O 配位数={r['n_ti_o']}（期望 2）")
    if r.get("o_ti_o", 180) > O_TI_O_MAX:
        flags.append(f"O-Ti-O={r['o_ti_o']}° 不像双齿")
    if r["n_ti_cl"] != 4:
        flags.append(f"Ti-Cl 配位数={r['n_ti_cl']}（期望 4）")
    r["flags"] = flags
    return r


def ti_pocket(sym, xyz):
    """取 Ti 的配位壳层（Ti + 3 Å 内的 O/Cl）坐标，用于跨分子比较。"""
    it = sym.index("Ti")
    ti = xyz[it]
    idx = [it] + [i for i, s in enumerate(sym)
                  if s in ("O", "Cl") and np.linalg.norm(xyz[i] - ti) <= TI_O_CUT]
    return xyz[idx]


def main(argv):
    d = argv[1] if len(argv) > 1 else "zn_ext/02_双齿结构_20个"
    files = sorted(f for f in os.listdir(d) if f.endswith(".gjf"))
    rows = [analyse(os.path.join(d, f)) for f in files]

    comp = [r for r in rows if r["kind"] == "复合物"]
    don = [r for r in rows if r["kind"] == "供体"]

    if comp:
        print(f"{'复合物':<14}{'原子':>5}{'电荷':>5}{'Ti-O':>6}{'Ti-O1':>7}"
              f"{'Ti-O2':>7}{'O-Ti-O':>8}{'Ti-Cl数':>7}  备注")
        for r in comp:
            print(f"{r['name']:<14}{r['n_atoms']:>5}{r['charge']:>5}"
                  f"{r['n_ti_o']:>6}{r.get('ti_o1', float('nan')):>7.3f}"
                  f"{r.get('ti_o2', float('nan')):>7.3f}{r.get('o_ti_o', float('nan')):>8.1f}"
                  f"{r['n_ti_cl']:>7}  {'; '.join(r['flags']) or 'ok'}")

        print("\n=== 4 个标称 final_optimized 的配位壳层两两 RMSD (/Å) ===")
        arom = [r for r in comp if r["name"].startswith(("Ar-DE", "AR-DE"))]
        pk = {}
        for r in arom:
            route, chg, mult, sym, xyz = parse_gjf(os.path.join(d, r["name"] + ".gjf"))
            pk[r["name"]] = (ti_pocket(sym, xyz), sym, xyz, route)
        names = sorted(pk)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                A, B = pk[a][0], pk[b][0]
                if A.shape == B.shape:
                    print(f"  {a:<10} vs {b:<10} {kabsch_rmsd(A, B):.4f}"
                          f"   (壳层 {len(A)} 原子)")
                else:
                    print(f"  {a:<10} vs {b:<10} 壳层原子数不同 {len(A)} vs {len(B)}")
        print("\n  4 个体系的 route：")
        for a in names:
            print(f"    {a:<10} {pk[a][3][:70]}")

    if don:
        print(f"\n=== 供体 {len(don)} 个 ===")
        ns = [r["n_atoms"] for r in don]
        print(f"  原子数 {min(ns)}–{max(ns)}，中位 {sorted(ns)[len(ns) // 2]}")
        bad = [r["name"] for r in don if r["charge"] != 0]
        print(f"  非中性：{bad or '无'}")
        print("  " + ", ".join(r["name"] for r in don))

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
