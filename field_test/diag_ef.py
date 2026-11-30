#!/usr/bin/env python3
"""诊断 EqV2 的力与能量是否自洽，并判定力的来源。

背景：TISHEI 用 BFGS 收敛（fmax 0.470→0.049）后能量反而升高 0.067 eV。
数学上不可能。已排除：float32 噪声（重复计算极差 0）、自适应盒子（固定 30 Å
后依旧）、对称性/平滑性（平移 2e-6、旋转 1.4e-4，均远小于信号）。

现在的做法不再纠缠「FD 力大小对不对」，而是直接检验**力场是不是梯度场**：

  若 F = -∇E，则 Hessian H_ij = ∂²E/∂x_i∂x_j 必须对称。
  H 可以从力的有限差分直接算出来，**完全不经过能量**。
  所以这是独立于能量读数的判据：H 不对称 ⟹ F 不是任何标量场的梯度。

同时把能量有限差分得到的力向量与模型力向量做整体比较（最小二乘比例 +
余弦角），可以区分三种失效模式：
  - 比例 ≈ 1、余弦 ≈ 1  → 自洽，之前是噪声/协议问题
  - 比例 ≠ 1、余弦 ≈ 1  → 存在统一的缩放（单位/归一化问题）
  - 余弦明显 < 1        → 方向就不一致（非保守力或缓存错位）

另外附三项便宜但信息量大的检查：
  - ΣF 与 Στ（孤立分子应为 0）
  - 理想几何水（r=0.9578, θ=104.5）的残余力。水在 allmd 数据集内，
    若这里力就大得离谱，说明是输入约定问题而不是分布外
  - 能量闭环：A 移 +h → B 移 +h → A 移 -h → B 移 -h，保守场总 ΔE 应为 0

用法（在 /localdata/mqh/desc-bench 下）：
    /localdata/mqh/eqv3-omat24-direct/conda-env/bin/python scripts/diag_ef.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.io import read

sys.path.insert(0, "/localdata/mqh/desc-bench/scripts")
from eqv2_relax import in_box, make_calc   # noqa: E402


# ---------------------------------------------------------------- 基础封装

def ef(atoms: Atoms, calc):
    """一次返回 (能量, 力, 实际送进模型的 atoms)。

    特意把第三个返回值带出来：可以当场核对「模型看到的坐标」是不是我以为的
    坐标。如果 calculator 内部做了 wrap/center，这里就会露出来。
    """
    a = atoms.copy()
    a.calc = calc
    e = float(a.get_potential_energy())
    f = np.asarray(a.get_forces(), dtype=float)
    return e, f, a


# ---------------------------------------------------------------- 内省

def introspect(calc) -> None:
    print("\n=== A. 模型自省 ===")
    for attr in ("predictor", "model", "trainer", "config", "normalizer",
                 "a2g", "task", "only_output"):
        v = getattr(calc, attr, None)
        if v is None:
            print(f"  {attr:12s} = None")
        else:
            print(f"  {attr:12s} : {type(v).__name__}")

    # 找 direct_forces 之类的开关：它决定力是 autograd 还是独立头
    hits: list[str] = []

    def walk(obj, prefix: str, depth: int) -> None:
        if depth > 4:
            return
        keys = []
        if isinstance(obj, dict):
            keys = list(obj.keys())
        else:
            for k in ("direct_forces", "use_direct_forces", "regress_forces",
                      "direct_force", "force_head", "forces_as_head"):
                if hasattr(obj, k):
                    hits.append(f"{prefix}.{k} = {getattr(obj, k)!r}")
        for k in keys:
            kk = str(k)
            if "force" in kk.lower() or "direct" in kk.lower():
                try:
                    hits.append(f"{prefix}.{kk} = {obj[k]!r}")
                except Exception:
                    pass
            if kk in ("model", "model_attributes", "heads", "tasks"):
                walk(obj[k], f"{prefix}.{kk}", depth + 1)

    cfg = getattr(calc, "config", None)
    if cfg is not None:
        walk(cfg, "config", 0)
    for h in dict.fromkeys(hits):
        if len(h) < 200:
            print("   ", h)
    if not hits:
        print("    (没找到 force 相关开关，需要直接看 checkpoint 的 config)")


# ---------------------------------------------------------------- 逐项检查

def check_sum_forces(atoms, calc, label: str):
    print(f"\n=== B. ΣF / Στ（{label}）===")
    e, f, a = ef(atoms, calc)
    pos = a.get_positions()
    com = pos.mean(axis=0)
    r = pos - com
    tau = np.cross(r, f).sum(axis=0)
    print(f"  E = {e: .6f} eV   |ΣF| = {np.linalg.norm(f.sum(axis=0)):.3e} eV/Å"
          f"   |Στ| = {np.linalg.norm(tau):.3e} eV")
    print(f"  max|F| = {np.linalg.norm(f, axis=1).max():.4f} eV/Å")

    # 模型看到的坐标 vs 我给的坐标（杀缓存错位/自动 wrap）
    d = np.abs(a.get_positions() - atoms.get_positions()).max()
    print(f"  |模型坐标 - 输入坐标|max = {d:.3e} Å")
    if d > 1e-6:
        print("  !! calculator 改动了坐标，后续所有差分都不可信")
    return e, f


def hessian_from_forces(atoms, calc, h: float):
    """不经过能量，纯粹用力的中心差分构造 Hessian，并顺带收集能量差分得到的力。

    返回 (H, f_fd_energy)：
      H[k, m]      = -dF_m/dx_k  （模型力的差分，n_dof × n_dof）
      f_fd_energy  = 由能量差得到的基准构型力向量（n_dof）
    """
    n = len(atoms)
    nd = 3 * n
    base = atoms.get_positions()
    H = np.zeros((nd, nd))
    f_fd = np.zeros(nd)
    for k in range(nd):
        i, alpha = divmod(k, 3)
        for s in (+1.0, -1.0):
            p = base.copy()
            p[i, alpha] += s * h
            a = atoms.copy()
            a.set_positions(p)
            e, f, _ = ef(a, calc)
            H[k] += -s * f.reshape(-1) / (2.0 * h)
            # 能量对 x_k 的中心差分 → 基准构型的第 k 个力分量
            f_fd[k] += -s * e / (2.0 * h)
    return H, f_fd


def check_conservative(atoms, calc, h: float, label: str):
    print(f"\n=== C. 力场是否为梯度场（{label}, h={h} Å）===")
    e0, f0, _ = ef(atoms, calc)
    H, f_fd = hessian_from_forces(atoms, calc, h)

    scale = np.abs(H).max()
    asym = np.abs(H - H.T).max()
    print(f"  |H|max = {scale:.4f} eV/Å²   |H - Hᵀ|max = {asym:.4f} eV/Å²"
          f"   相对不对称度 = {asym / scale:.3%}")

    # 已知的合理量级：水分子的 Hessian 对角元在几十 eV/Å² 量级
    print(f"  H 对角元范围: {np.diag(H).min():.2f} .. {np.diag(H).max():.2f} eV/Å²")

    # 能量差分力 vs 模型力
    m = f0.reshape(-1)
    s = float(m @ f_fd / (m @ m))
    cos = float(m @ f_fd / (np.linalg.norm(m) * np.linalg.norm(f_fd) + 1e-30))
    print(f"  能量差分力 vs 模型力：最小二乘比例 = {s:.4f}   余弦 = {cos:.4f}")
    print(f"    |F_model| = {np.linalg.norm(m):.4f}   |F_fd| = {np.linalg.norm(f_fd):.4f}")

    # 逐分量看前几个
    print("   分量对比（前 6 个，能量差分 / 模型 / 比值）:")
    for k in range(min(6, len(m))):
        r = f_fd[k] / m[k] if abs(m[k]) > 1e-6 else float("nan")
        print(f"     {k:2d}  {f_fd[k]: 9.4f}  {m[k]: 9.4f}  {r: 7.3f}")
    return e0, f0, H, f_fd, asym / scale


def check_loop(atoms, calc, h: float, label: str):
    """闭环测试：A 移 +h → B 移 +h → A 移 -h → B 移 -h。"""
    print(f"\n=== D. 能量闭环（{label}, h={h} Å）===")
    pos = atoms.get_positions()
    f0 = np.asarray(ef(atoms, calc)[1])
    mag = np.linalg.norm(f0, axis=1)
    order = np.argsort(mag)[::-1]
    if len(order) < 2:
        print("  原子数不足，跳过")
        return
    i, j = int(order[0]), int(order[1])
    dirs = f0 / (mag[:, None] + 1e-30)

    def at(pi, pj):
        p = pos.copy()
        p[i] += pi * h * dirs[i]
        p[j] += pj * h * dirs[j]
        a = atoms.copy()
        a.set_positions(p)
        return ef(a, calc)[0]

    e00 = at(0, 0)
    e10 = at(1, 0)
    e11 = at(1, 1)
    e01 = at(0, 1)
    loop = (e10 - e00) + (e11 - e10) + (e01 - e11) + (e00 - e01)
    print(f"  四个角的能量: {e00: .6f} {e10: .6f} {e11: .6f} {e01: .6f}")
    print(f"  闭环总 ΔE = {loop: .3e} eV  （保守场应为 0）")
    print(f"  参考：单步能量变化 |ΔE| ≈ {abs(e10 - e00):.3e} eV")
    return loop


def ideal_water() -> Atoms:
    r, ang = 0.9578, np.deg2rad(104.5)
    return Atoms("OH2", positions=[
        (0.0, 0.0, 0.0),
        (r * np.sin(ang / 2), r * np.cos(ang / 2), 0.0),
        (-r * np.sin(ang / 2), r * np.cos(ang / 2), 0.0),
    ])


def main() -> int:
    calc = make_calc("cpu")
    introspect(calc)

    # ---- 水：最便宜、且在 allmd 训练分布内，用来判断模型本身的性质
    w = ideal_water()
    w = in_box(w, 12.0, box=30.0)
    print("\n" + "=" * 70)
    print("WATER（理想几何 r=0.9578 Å, θ=104.5°，在 30 Å 盒中）")
    print("=" * 70)
    check_sum_forces(w, calc, "ideal water")
    check_conservative(w, calc, 0.01, "ideal water")
    check_loop(w, calc, 0.01, "ideal water")

    # ---- TISHEI：真实目标体系
    print("\n" + "=" * 70)
    print("TISHEI（26 原子 Ti 配合物，tmQM+ 的 DFT 几何）")
    print("=" * 70)
    t = read("/localdata/mqh/desc-bench/mols/TISHEI.xyz")
    t.pbc = False
    t.cell = np.zeros((3, 3))
    t = in_box(t, 12.0, box=30.0)
    check_sum_forces(t, calc, "TISHEI")
    # 26 原子全 Hessian 要 156 次前向，CPU 上不划算；只查力场不对称性的
    # 局部代理：取力最大的 3 个原子做 9×9 子块对称性
    mag = np.linalg.norm(np.asarray(ef(t, calc)[1]), axis=1)
    top = np.argsort(mag)[::-1][:3]
    print(f"  力最大的三个原子: {top + 1}")
    check_partial_hessian(t, calc, top, 0.01)
    return 0


def check_partial_hessian(atoms, calc, idx, h):
    """只对指定原子做 Hessian 子块，检验 H 的对称性（局部保守性）。

    对称性只在「同一对原子之间」有意义，所以子块取 idx × idx 是合法的：
    H[3i+a, 3j+b] 与 H[3j+b, 3i+a] 都由同一对原子决定。
    """
    n = len(atoms)
    nd = 3 * len(idx)
    base = atoms.get_positions()

    def force_at(p):
        a = atoms.copy()
        a.set_positions(p)
        return np.asarray(ef(a, calc)[1])

    # 需要每个 idx 原子位移后、全部原子的力 —— 但只取 idx 原子上的力分量
    H = np.zeros((nd, nd))
    f_fd = np.zeros(nd)
    for kk, i in enumerate(idx):
        for alpha in range(3):
            for s in (+1.0, -1.0):
                p = base.copy()
                p[i, alpha] += s * h
                a = atoms.copy()
                a.set_positions(p)
                e, f, _ = ef(a, calc)
                row = 3 * kk + alpha
                for ll, j in enumerate(idx):
                    H[row, 3 * ll:3 * ll + 3] += -s * f[j] / (2.0 * h)
                f_fd[row] += -s * e / (2.0 * h)

    scale = np.abs(H).max()
    asym = np.abs(H - H.T).max()
    print(f"\n=== C'. TISHEI 局部 Hessian（{len(idx)} 原子子块, h={h} Å）===")
    print(f"  |H|max = {scale:.4f} eV/Å²  |H-Hᵀ|max = {asym:.4f}"
          f"  相对不对称度 = {asym / scale:.3%}")
    f0 = np.asarray(ef(atoms, calc)[1])[idx].reshape(-1)
    s = float(f0 @ f_fd / (f0 @ f0))
    cos = float(f0 @ f_fd / (np.linalg.norm(f0) * np.linalg.norm(f_fd) + 1e-30))
    print(f"  能量差分力 vs 模型力：比例 = {s:.4f}  余弦 = {cos:.4f}")
    print(f"    |F_model| = {np.linalg.norm(f0):.4f}  |F_fd| = {np.linalg.norm(f_fd):.4f}")
    return asym / scale


if __name__ == "__main__":
    sys.exit(main())
