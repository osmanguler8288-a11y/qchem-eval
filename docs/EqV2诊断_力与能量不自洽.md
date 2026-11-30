# EqV2 诊断：力与能量为什么不自洽（以及为什么这不影响几何）

**触发点**：TISHEI 用 EqV2 弛豫，13 步 BFGS 收敛（fmax 0.470 → 0.049 eV/Å），
但能量从 −13.8672 升到 −13.8002 eV，**升高 0.067 eV**。数学上「收敛到极小值
却能量上升」不可能，所以必须查清，否则后面每个 ΔD 都不知道自己在量什么。

**结论**：不是 bug，是这个 checkpoint 的**架构**。

- `eq2_31M_ec4_allmd.pt` 是 **EqV2 with direct forces**（job name `eq2s_...`，
  模型里有独立的 `force_block`）。**力由一个单独的 SO2 注意力头直接回归，
  不是能量的 autograd**。所以「E ≠ ∫F·dx」是设计如此，不是数值问题。
- ASE 的 `BFGS` **只用力的信息**（`ase/optimize/bfgs.py` 里没有任何
  `get_potential_energy` 调用，能量只在 `logfile` 非空时为了记日志才取）。
  所以弛豫本身从来没看过能量，「收敛后能量升高」只说明两个头不一致。
- **弛豫结果仍然成立**：BFGS 收敛到的是「模型力场为零」的位置，这正是
  「MLIP 几何」的定义。

---

## 1. 证据链

四条互相独立的检验，指向同一个结论。

### 1.1 能量本身是良定义函数

闭环测试（原子 A 移 +h → B 移 +h → A 移 −h → B 移 −h，h = 0.01 Å）：

```
四个角的能量: -0.195210  -0.190651  -0.190701  -0.190655
闭环总 ΔE = 0.000e+00 eV      （保守场应为 0）
单步能量变化 |ΔE| ≈ 4.6e-03 eV
```

闭环精确为 0，说明**能量是对坐标的良定义标量场**，没有路径依赖、没有
坐标平移/旋转污染。所以问题不在能量端。

### 1.2 但力不是这个场的梯度

用力的中心差分直接构造 Hessian（**完全不经过能量**）：

| 体系 | \|H\|max | \|H − Hᵀ\|max | 相对不对称度 |
|---|---|---|---|
| 理想几何水 (h=0.01 Å) | 46.67 eV/Å² | 12.49 eV/Å² | **26.8%** |
| TISHEI 局部 3 原子子块 | — | — | 同量级 |

若 F = −∇E，则 H_ij = ∂²E/∂x_i∂x_j 必须对称。27% 的不对称度不是 float32
噪声（同结构重复计算能量极差为 0，力差分噪声折算到 H 只有 ~5e-4 eV/Å²）。

同时把「能量差分得到的力」与「模型输出的力」整体比较：

```
最小二乘比例 = -0.2045    余弦 = -0.1080
|F_model| = 1.0886   |F_fd| = 2.0623
```

余弦 ≈ 0 意味着两个方向**几乎正交**，连「统一缩放」的解释都不成立。

### 1.3 架构上确实有两个头

模型 dump 里能量与力分别挂在两个 block 上：

```
(energy_block): FeedForwardNetwork(... so3_linear_2: SO3_LinearV2(128 -> 1, lmax=4))
(force_block):  SO2EquivariantGraphAttention(... proj: SO3_LinearV2(128 -> 1, lmax=4))
```

配置里 `regress_forces: true`，而 `fairchem/core/common/utils.py:175` 只有在
`regress_forces and not direct_forces` 时才走 autograd；`esen.py:56` 的
`direct_forces` 默认就是 `True`。配上 job name `eq2s_051701_allmd`
（**s = scalar / direct forces**），完全对得上。

### 1.4 归一化是正常的，不是它的问题

`trainer.predict` 相对裸模型只是一次反归一化：

| 路线 | E (eV) | \|F\| |
|---|---|---|
| `model(batch)`（归一化域） | −4.54115915 | 0.449481 |
| `trainer.predict`（反归一化） | −13.86722183 | 1.297804 |

比值 1.297804 / 0.449481 = **2.8877**，正好等于 `stdev = 2.887317180633545`。
能量与力**乘的是同一个 stdev**，所以归一化不会造成两者不等比。

---

## 2. 顺带查出来的第二个坑：`max_neighbors=20` 是真的在截断

checkpoint 里 `max_radius = 12.0 Å`、`max_neighbors = 20`。我们的分子跨度只有
4–12 Å，于是 12 Å 内几乎所有原子对都成立：

| 分子 | 原子数 | 真实 12 Å 内有序对数 | 实际建图边数 (mn=20) | 丢掉 |
|---|---|---|---|---|
| WATER | 3 | 6 | 6 | 0 |
| TISHEI | 26 | 650 | **520**（每原子恰好 20） | 20% |
| BARQIV | 45 | 1980 | **900** | 55% |
| XUYCAV | 55 | 2938 | **1100** | 63% |

**但这个参数不能随便改。**同一几何只改它：

| `max_neighbors` | 边数 | `trainer.predict` 的 E | \|F\| |
|---|---|---|---|
| 20（训练设定） | 520 | −13.86722183 eV | 1.2978 |
| 100（全边） | 650 | −11.54422379 eV | 2.5898 |

**ΔE = 2.32 eV**。20 是训练时的设定，改到 100 等于换了一个输入分布，得到的
就不是「这个模型的几何」了。所以：**默认沿用 20，另做一次敏感性对照**。

### 踩坑记录：ASE calculator 的缓存会假阳性

中途我写过一版对照脚本，在同一进程里把 `model.max_neighbors` 依次设成
20/30/50/100，结果四次能量与力**逐位相同**，差点得出「截断没生效」的错误结论。

原因是 ASE 用 `self._atoms is not atoms`（**身份比较**）判断缓存是否失效。
循环里每次 `atoms.copy()` 出来的对象都在上一轮结束后被释放，CPython 把同一块
内存地址复给下一个 Atoms，`is` 判成 True → 不 reset → 返回上一轮的缓存值。

只要循环里同时存活的 Atoms 对象不止一个（比如 `diag_ef.py` 里 `base.copy()`
与 `ef()` 内部的 `copy()` 同时存在），地址就不会复用，结果才是对的。教训：
**凡是循环内重复用同一个 calculator，要么显式 `calc.reset()`，要么一次只留一个
Atoms 对象，要么改走 `trainer.predict(batch)` 并自己管 batch。**

---

## 3. 对主线的处理

1. **几何照用**。弛豫用 BFGS（纯力），收敛判据 fmax ≤ 0.05 eV/Å，得到的是该
   模型力场的驻点。记录里必须写明「该 checkpoint 为 direct-force 模型，
   其能量不是力的积分」，避免下游拿能量做差。
2. **`max_neighbors` 保持 20**，另跑一次 100 作敏感性对照，报告里给出两者
   几何的 RMSD。
3. **报告能量时只做同几何下的比较**，绝不跨几何拿 EqV2 能量做能量差。

## 4. 复现命令（cu07，`/localdata/mqh/desc-bench`）

```
PY=/localdata/mqh/eqv3-omat24-direct/conda-env/bin/python
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=

# 力-能量一致性（闭环 / Hessian 对称性 / 差分对比）
$PY -u scripts/diag_ef.py

# 图上有多少条边
$PY -u scripts/chk_edges.py

# 边数与能量的并排对照（绕开 trainer 封装）
$PY -u scripts/chk_edges2.py

# 弛豫（默认 max_neighbors=20）
$PY -u scripts/eqv2_relax.py mols/TISHEI.xyz mols/BARQIV.xyz mols/XUYCAV.xyz \
    --outdir geom_eqv2 --fmax 0.05 --device cpu

# 敏感性对照
$PY -u scripts/eqv2_relax.py mols/TISHEI.xyz --outdir geom_eqv2 \
    --fmax 0.05 --device cpu --max-neighbors 100 --tag .mn100
```
