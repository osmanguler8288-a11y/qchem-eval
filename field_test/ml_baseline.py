#!/usr/bin/env python3
"""规则 vs XGBoost vs MLP —— 按分子划分的诚实比较。

## 三个设计决定，都为了「不骗自己」

### 一、按分子划分，不按键随机划分

同一分子的键高度相关：共享同一套几何、同一个基组误差、同一个泛函误差。若随机
按键划分，训练集里几乎每个分子的其它键都在测试集，模型只要认分子就够了 ——
AUC 会漂亮，但换到新分子上一个都不灵。

所以用 `LeaveOneGroupOut`，**group = mol_id**。注意 TISHEI 的 mn20 与 mn100 是
同一个分子的两个口径，必须落进同一组，否则等于同一个分子跨了训练/测试。

### 二、交叉验证只产出「折外分数」，不产出指标

样本 41 条、bad 5 条、分组 3 个，任何折内指标都是噪声。所以这里**不报准确率、
不报 AUC**，只把折外分数拼起来写成 `scores.csv`，交给 `budget_eval.py` 统一算
预算曲线。这样模型和规则走的是同一把尺子、同一个分母、同一套随机基线。

### 三、特征白名单：只准用「花钱之前」手上的东西

2026-11-29 更正。之前这里写的是「MLIP 几何、MLIP 侧 QTAIM 都算复核前可得」，
理由是「QTAIM 是你自己跑的」。**这个理由是错的**：

  MLIP 侧 QTAIM 要先对 MLIP 几何做一次 PBE0/def2-TZVP 单点，再做 Multiwfn。
  而这一次单点 + 一次 Multiwfn **就是预算里那个「复核一个分子」的成本本身**
  （见 budget_eval.py 的成本口径）。所以 MLIP 侧 QTAIM 不是「复核前可得」，
  是「复核完才有」。拿它当特征，等于先花掉全部的钱、拿到答案，再回头给候选
  排序 —— 省机时这件事根本还没发生。

  而且它和标签是同源的：`no_bcp` 就是标签四态里的 `lost`，`log|rho_mlip|`
  就是标签 rel_dev 的分子。这不是弱相关，是同一批数。

所以现在分两档（`--features`）：

  eqv2（默认，诚实口径）  只用 EqV2 弛豫出来的几何 + 元素对 + 单元类型。
                          `r_mlip`、`rel_len`（同分子同元素对的中位归一化）、
                          `is_R3b`、5 个元素对 one-hot。
  old（2026-11 之前）      含 `log10|rho_mlip|`、`no_bcp`。**会泄漏**，
                          仅用于复现旧表、量化泄漏值多少 pp。

`dr_A` 在两种口径里都不进：不是泄漏，而是**部署时拿不到** —— 新分子没有参照
几何，算不出 dr_A。同理 `value_ref`、`rel_dev`。

## 关于样本量的实话

41 条 / 5 个 bad / 3 组，训不出能用的模型。这一步的产出是**管线与判据**，不是
结论：等第二步把样本扩到 25 个分子（约 257 单元），同一条命令重跑即可出数。

用法：
    python ml_baseline.py                   # 出 eval_out/scores_*.csv
    python ml_baseline.py --desc density_alpha
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
DESCS = ("lap_e_density", "density_alpha", "e_loc_func")
PAIRS = ("C-Ti", "Cl-Ti", "N-Ti", "S-Ti", "C-C")


# ---------------------------------------------------------------- 特征

def _rel_len(units):
    """每根键的长度 ÷ 同一分子、同一元素对的中位键长。

    这是「部署时真拿得到」的强信号：Ti 周围四根 Ti-Cl，哪根被拉长了。
    不需要参照几何，不需要 DFT —— 只从 EqV2 那一份几何读出来。
    同一 (run, 元素对) 只有一根键时退回 1.0（没有兄弟可比的键没有这个信息）。
    """
    bucket = {}
    for u in units:
        bucket.setdefault((u["run_id"], u["elem_pair"]), []).append(u["r_mlip"])
    med = {k: float(np.nanmedian(v)) for k, v in bucket.items()}
    out = []
    for u in units:
        m = med[(u["run_id"], u["elem_pair"])]
        r = u["r_mlip"]
        out.append(r / m if (m == m and m > 0 and r == r) else 1.0)
    return out


def load_dft_damage(path):
    """【泄漏，禁止用于评测】读 `sample/energies.json`，返回 {mol_id_lower: ΔE kcal/mol}。

    ⚠️ 2026-11-29 更正。这个函数原来叫 `load_eqv2_energy`，docstring 里写着
    「EqV2 自己的两组能量，免费」。**那是错的，而且错得很典型。**

    事实核对（可复现）：
      · `energies.json` 里 `orig` 与 `molecules.csv` 的 `e_ref_ha` 逐位相同；
      · `(mlip - orig) × 627.509` 与 `molecules.csv` 的 `de_kcal` 完全吻合。

    所以这个文件存的是 **Gaussian 的 Hartree 能量**，单位是 Hartree，不是 eV。
    原来按 23.0605（eV→kcal/mol）换算，等于把数值缩小了 27.2 倍
    （627.509 / 23.0605 = 27.21），于是得到一个「25 个分子都≈0、只有 3 个大」的
    假象分布，被我当成了「EqV2 自我评估的量级不对但排序对」。

    真实含义：这就是 **DFT 在两条几何上的能量差**，也就是 `de_kcal` 本身。
    它有两个致命属性，和 v0.4 那个 `no_bcp` 一模一样：

      1. 贵：要把两条几何的 DFT 单点都跑完 —— 那就是「复核一个分子」的全部成本；
      2. 同源：标签（QTAIM 描述符偏移）就是这次几何改动造成的，它相当于标签的因。

    所以「加上它 AP 从 0.36 涨到 0.46」不是找到新信号，是**又泄漏了一次**。
    结论作废，见 docs/评测表_v0.5 §9 的撤回记录。

    保留这个函数只为两件事：复现我的错误、以及给「泄漏能刷多少分」留一个参照。
    """
    import json
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        if not isinstance(v, dict) or "mlip" not in v or "orig" not in v:
            continue
        # Hartree -> kcal/mol。不是 eV！
        out[k.lower()] = (v["mlip"] - v["orig"]) * 627.5095
    return out


def load_atomforce(path):
    """读 `eqv2_stats/atomforce.json`（server: /localdata/mqh/desc-bench/atomforce.json）。

    ## 这批数是什么、为什么算「花钱之前可得」

    EqV2 弛豫一个分子时，第一步就要在**起始几何**上算一次力。这次力是模型对
    「这个原子在这个环境里该往哪走」的判断，**只需要起始几何，不需要 DFT 参照**，
    所以它在部署时是白拿的 —— 和 `r_mlip` 一样，属于「弛豫跑完就有的副产物」。

    原始 `relax_pool.json` 只留了 `fmax_start` 一个标量（整分子最大受力），逐原子
    的向量在 `relax_one()` 里算完就丢了。这里是把丢掉的部分补回来：对两个既定
    几何各做一次单点，29 个 run 共 13 秒。复现性已验证：本文件算出的 `fmax_start`
    与 `relax_pool.json` 的记录逐位吻合（BARQIV 1.799、MAPHAN 10.512、YUPCIV 1.638）。

    ## 两个力，只有一个能用

    · `f_start`（起始几何上的力）：变化范围 0.29–10.51 eV/Å，**有信息**。
    · `f_end`（弛豫末几何的残余力）：28 个分子全部收敛，落在 0.028–0.050 eV/Å。
      fmax 目标就是 0.05，所以这个量程**几乎只是收敛判据本身**。留作对照，
      用于证伪「残余力是好信号」这个直觉（见 docs 评测表 v0.6）。

    唯一例外：TISHEI/mn100 的 `f_end` = 2.29 eV/Å，因为它是在 max_neighbors=100
    下弛豫出来的几何，却被 mn=20 的模型重新打分。那是模型配置不一致，不是物理信号。
    """
    import json
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for run_id, v in raw.items():
        if "error" in v or "f_start" not in v:
            continue
        out[run_id] = {
            "sym": v["symbols"],
            "f0": np.asarray(v["f_start"], float),
            "f1": np.asarray(v["f_end"], float),
            "pos_start": np.asarray(v["pos_start"], float),
        }
    return out


def _bond_index(bond):
    """把 `Ti1-Cl2` 拆成 0-based 原子下标 (0, 1)。

    索引是 **1-based**，已用 BARQIV 核对：Ti1-Cl2 的 r_ref=2.2920 对应 0-based
    的 (0,1) 距离 2.292；Ti1-Cl3 的 2.2860 对应 (0,2) 距离 2.286。
    """
    a, b = bond.split("-")
    ia = int("".join(c for c in a if c.isdigit())) - 1
    ib = int("".join(c for c in b if c.isdigit())) - 1
    return ia, ib


def _bond_forces(units, af):
    """每根键的力聚合。返回 (每行特征 list, 特征名)。

    为什么用「同分子中位数归一化」：整分子的力有一个共同尺度（这个分子离
    MLIP 极小点有多远），我们要的是**同一分子内部哪根键更可疑**。直接喂绝对值，
    模型学到的会是「分子级别难易」，而预算分配是按键做决定的。
    这和 `rel_len` 用同分子同元素对中位键长归一化是同一个道理。

    五个量：

      f0_max_rel     键两端较大的那个 |f| ÷ 同分子 |f| 中位
      f0_mean_rel    两端的平均 |f| ÷ 中位（比 max 抗单个原子的偶然性）
      f0_stretch_rel 两个原子受力之差在键轴上的投影 ÷ 中位。
                     正 = 模型想把这根键拉长。注意要用 f_j - f_i 而不是反过来：
                     键长变化率 = (v_j - v_i)·û，力与速度同向。
      f0_shear_rel   受力差的**垂直**分量 ÷ 中位。整体平移不产生这个量，
                     所以它抓的是「这根键被扭了/折了」而不是「这个分子被挪了」。
      f1_max_rel     弛豫末残余力。预期无效，留作对照。
    """
    med0, med1 = {}, {}
    for run_id, v in af.items():
        m0 = np.linalg.norm(v["f0"], axis=1)
        m1 = np.linalg.norm(v["f1"], axis=1)
        med0[run_id] = float(np.median(m0)) if len(m0) else 1.0
        med1[run_id] = float(np.median(m1)) if len(m1) else 1.0

    rows = []
    for u in units:
        v = af.get(u["run_id"])
        if v is None:
            rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        i, j = _bond_index(u["bond"])
        f0, f1, p0 = v["f0"], v["f1"], v["pos_start"]
        if max(i, j) >= len(f0):
            rows.append([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        b0 = med0.get(u["run_id"], 1.0) or 1.0
        b1 = med1.get(u["run_id"], 1.0) or 1.0

        mi, mj = float(np.linalg.norm(f0[i])), float(np.linalg.norm(f0[j]))
        n_i, n_j = float(np.linalg.norm(f1[i])), float(np.linalg.norm(f1[j]))

        d = p0[j] - p0[i]
        L = float(np.linalg.norm(d))
        if L > 1e-9:
            u_hat = d / L
            rel = f0[j] - f0[i]
            stretch = float(rel @ u_hat)
            shear = float(np.linalg.norm(rel - stretch * u_hat))
        else:
            stretch = shear = 0.0

        rows.append([max(mi, mj) / b0, (mi + mj) / 2.0 / b0,
                     stretch / b0, shear / b0, max(n_i, n_j) / b1])
    names = ["f0_max/同分子中位", "f0_mean/同分子中位", "f0_stretch/中位",
             "f0_shear/中位", "f1_max/同分子中位"]
    return rows, names


def featurize(units, mode="eqv2", energy=None, atomforce=None):
    """返回 (X, 特征名, y, groups, keys)。

    mode="eqv2"：只用花钱之前手上的量（EqV2 几何 + 组成）。这是诚实口径。
    mode="old" ：含 MLIP 侧 QTAIM，会泄漏，只用于复现旧数。

    特征数一律压低：377 条单元、48 个正例，特征超过 8 个就是把噪声拟合进去。
    全部是单变量变换或 one-hot，没有交互项 —— 交互留给样本量够的时候。
    """
    names, X, y, groups, keys = [], [], [], [], []
    rel = _rel_len(units) if mode == "eqv2" else None

    for j, u in enumerate(units):
        r = u["r_mlip"]
        row = [r if r == r else 3.0]
        if mode == "eqv2":
            row.append(rel[j])
        else:
            # 旧口径：这两列要 MLIP 侧 QTAIM，等于要先把 DFT 单点做完
            rho = u["rho_mlip"]
            miss = 1.0 if np.isnan(rho) else 0.0        # MLIP 侧无临界点 = 标签的 lost
            logrho = np.log10(abs(rho) + 1e-6) if not np.isnan(rho) else -6.0
            row += [miss, logrho]
        row.append(1.0 if u["group"] == "R3b" else 0.0)
        row += [1.0 if u["elem_pair"] == p else 0.0 for p in PAIRS]
        if energy is not None:
            row.append(energy.get(u["mol_id"].lower(), 0.0))
        X.append(row)
        y.append(1 if u["bad"] else 0)
        groups.append(u["mol_id"])
        keys.append((u["run_id"], u["bond"]))

    base = ["r_mlip"] + (["rel_len(同分子同元素对)"] if mode == "eqv2"
                         else ["no_bcp", "log10|rho_mlip|"])
    names = base + ["is_R3b"] + [f"pair={p}" for p in PAIRS]
    if energy is not None:
        names = names + ["dE_dft(kcal/mol)【泄漏】"]

    if atomforce is not None:
        frows, fnames = _bond_forces(units, atomforce)
        X = [list(a) + list(b) for a, b in zip(X, frows)]
        names = names + fnames

    return np.array(X, float), names, np.array(y), np.array(groups), keys


def build_rule_matrix(units, legal=False):
    """候选规则的原始打分矩阵 (n × n_rules)。

    这些规则里的常数（0.05 的 |∇²ρ| 门限、3.0 Å 的长度门限）都是**在这批数据上
    看着结果调出来的**。直接拿它和折外预测的模型比，等于让规则开卷、模型闭卷。
    所以下面提供一个 TunedRule：在每一折的训练集里重新挑规则和门限，
    训练集没见过的键才拿去打分。这样两边才是同一条起跑线。

    legal=True 时丢掉所有读 `value_mlip`（MLIP 侧 QTAIM）的候选 —— 那些列要先把
    DFT 单点做完才有，和模型那边的 `--features old` 是同一个错误。剩下的合法
    候选只有 `r_mlip`、`r>阈值`、`pair=元素对` 三族，实际能赢的只有 `r_mlip`，
    所以合法口径下 TunedRule 应当≈`rule:U3`。若它明显高于 U3，说明还有泄漏列漏掉了。
    """
    cand = []

    def add(name, fn):
        cand.append((name, np.array([fn(u) for u in units], float)))

    if not legal:
        add("1/|rho|", lambda u: np.inf if np.isnan(u["rho_mlip"]) else 1.0 / (abs(u["rho_mlip"]) + 1e-3))
        add("r/|rho|", lambda u: np.inf if np.isnan(u["rho_mlip"]) else u["r_mlip"] / (abs(u["rho_mlip"]) + 1e-3))
        add("no_bcp", lambda u: 1.0 if np.isnan(u["rho_mlip"]) else 0.0)
        for thr in (0.02, 0.05, 0.10, 0.20):
            add(f"|rho|<{thr}", lambda u, t=thr: 1.0 if (not np.isnan(u["rho_mlip"])
                                                         and abs(u["rho_mlip"]) < t) else 0.0)
    add("r_mlip", lambda u: 0.0 if np.isnan(u["r_mlip"]) else u["r_mlip"])
    for thr in (2.3, 2.5, 2.8, 3.0):
        add(f"r>{thr}", lambda u, t=thr: 1.0 if (not np.isnan(u["r_mlip"])
                                                and u["r_mlip"] > t) else 0.0)
    for ep in ("C-Ti", "Cl-Ti", "N-Ti", "S-Ti"):
        add(f"pair={ep}", lambda u, e=ep: 2.0 if u["elem_pair"] == e else 0.0)

    names = [n for n, _ in cand]
    M = np.column_stack([np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6) for _, v in cand])
    return M, names


class TunedRule:
    """把规则当成一个「折内选超参」的分类器。

    fit：在训练折上扫所有候选规则，取 AP 最高的那一列。
    predict_proba：把选中的列按秩压到 (0,1)，当作置信度返回。

    用秩而不是原值：不同候选规则的量纲差几个数量级（1/|rho| 到 1e6，
    r_mlip 到 3），不归一化的话下一层没法混用。
    """

    def __init__(self, M=None, names=None):
        self.M = M
        self.names = names
        self.pick_ = None

    def get_params(self, deep=True):
        return {"M": self.M, "names": self.names}

    def set_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def fit(self, idx_tr, y_tr):
        sys.path.insert(0, HERE)
        import budget_eval as be
        best, best_ap = 0, -1.0
        for j in range(self.M.shape[1]):
            ap = be.ap_score(self.M[idx_tr, j], y_tr)
            if ap == ap and ap > best_ap:
                best, best_ap = j, ap
        self.pick_ = best
        return self

    def predict_proba_all(self, idx):
        col = self.M[idx, self.pick_]
        order = np.argsort(np.argsort(col))
        return (order + 1) / (len(col) + 1)


# ---------------------------------------------------------------- 模型

def models(n_pos, seed=20261127):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = [
        ("LR 逻辑回归", make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))),
        ("RF 随机森林", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, max_depth=3,
            class_weight="balanced", random_state=seed)),
        ("GBDT（XGBoost 同类）", GradientBoostingClassifier(
            n_estimators=120, max_depth=2, learning_rate=0.05,
            subsample=0.9, random_state=seed)),
        # MLP 在 41 条样本上必然过拟合，参数刻意压到最小，且只作对照
        ("MLP 2×8", make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000,
                          random_state=seed))),
    ]
    return out


def try_xgboost(seed=20261127):
    try:
        from xgboost import XGBClassifier
    except Exception:
        return []
    return [("XGBoost", XGBClassifier(
        n_estimators=150, max_depth=2, learning_rate=0.08, subsample=0.9,
        colsample_bytree=0.8, reg_lambda=2.0, random_state=seed,
        eval_metric="logloss", n_jobs=2))]


# ---------------------------------------------------------------- 主流程

def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(HERE, "eval_out", "units.csv"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "eval_out"))
    ap.add_argument("--seeds", default="20261127,7,13,29,41",
                    help="多随机种子，用来暴露小样本下的方差")
    ap.add_argument("--features", choices=("eqv2", "old"), default="eqv2",
                    help="eqv2 = 只用 EqV2 几何与组成（诚实口径）；"
                         "old = 含 MLIP 侧 QTAIM（泄漏，仅复现旧表）")
    ap.add_argument("--leaky-energy", default="",
                    help="【泄漏】sample/energies.json 是 DFT 的 Hartree 能量差，"
                         "不是 EqV2 能量；加一列 dE_dft 会刷高分数但结论无效。"
                         "只用于复现 2026-11-29 那次错误，见 load_dft_damage")
    ap.add_argument("--forces", default="",
                    help="eqv2_stats/atomforce.json（逐原子力）。力是弛豫第一步的"
                         "副产物，起始几何上就算得出来，不需要 DFT 参照，属合法特征")
    ap.add_argument("--tag", default="",
                    help="附加到输出文件名后缀，避免与不带力的基线互相覆盖")
    args = ap.parse_args(argv[1:])

    # 带力 / 不带力两套分数要能并存对比，所以 tag 直接变成子目录
    if args.tag:
        args.outdir = os.path.join(args.outdir, args.tag)
    os.makedirs(args.outdir, exist_ok=True)

    units = []
    with open(args.units, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"] == "undefined":
                continue
            units.append({
                "run_id": r["run_id"], "mol_id": r["mol_id"], "bond": r["bond"],
                "group": r["group"], "elem_pair": r["elem_pair"],
                "status": r["status"],
                "r_mlip": float(r["r_mlip_A"]) if r["r_mlip_A"] else float("nan"),
                "rho_mlip": float(r["value_mlip"]) if r["value_mlip"] else float("nan"),
                "bad": r["label"] == "bad",
            })

    energy = load_dft_damage(args.leaky_energy) if args.leaky_energy else None
    if energy:
        print("!! 警告：--leaky-energy 用的是 DFT 能量差（de_kcal 本身）。"
              "它同时「贵」且「与标签同源」，加上它得到的任何提升都不成立。")
    af = load_atomforce(args.forces) if args.forces else None
    if af:
        miss_run = sorted({u["run_id"] for u in units} - set(af))
        print(f"逐原子力：{len(af)} 个 run 有数据"
              + (f"；缺 {', '.join(miss_run)}" if miss_run else "，全覆盖"))
    X, names, y, groups, keys = featurize(units, args.features, energy, af)
    uniq = sorted(set(groups))
    print(f"特征口径 {args.features}"
          + ("（只用 EqV2 几何+组成，不含任何 DFT 波函数）" if args.features == "eqv2"
             else "（含 MLIP 侧 QTAIM —— 会泄漏，仅用于对照）"))
    print(f"样本 {len(y)} 条｜bad {int(y.sum())}｜分子组 {len(uniq)}：{', '.join(uniq)}")
    print(f"特征 {len(names)} 个：{', '.join(names)}")
    print("划分：LeaveOneGroupOut，group = mol_id（TISHEI 的 mn20/mn100 同组）\n")

    from sklearn.model_selection import LeaveOneGroupOut
    logo = LeaveOneGroupOut()
    seeds = [int(s) for s in args.seeds.split(",")]

    # 规则分数也一并写出来，方便和模型放在同一张表里
    import budget_eval as be
    M_rule, rule_names = build_rule_matrix(units, legal=(args.features == "eqv2"))

    all_rows, summary = [], []
    pool = models(int(y.sum())) + try_xgboost()

    # 先做一次结构诊断：这些折里，训练集到底有没有正例。
    # 这是本轮最要紧的输出 —— 如果某个分子独占全部 bad，留一分子交叉验证时
    # 它就永远落在「训练集零正例」的折里，模型只能瞎猜，任何 AP 都是假的。
    blind = []
    for tr, te in logo.split(X, y, groups):
        held = tuple(sorted(np.unique(groups[te])))
        blind.append({"held_out": "+".join(held),
                      "n_test": len(te), "n_pos_test": int(y[te].sum()),
                      "n_pos_train": int(y[tr].sum())})
    print(f"{'留出分子':<22}{'测试单元':>8}{'测试坏键':>8}{'训练坏键':>8}   可用？")
    for f in blind:
        ok = "是" if f["n_pos_train"] > 0 else "否 —— 训练集无正例，模型只能给中性分"
        print(f"{f['held_out']:<22}{f['n_test']:>8}{f['n_pos_test']:>8}"
              f"{f['n_pos_train']:>8}   {ok}")
    n_blind = sum(1 for f in blind if f["n_pos_train"] == 0)
    if n_blind:
        print(f"\n警告：{n_blind}/{len(blind)} 折的训练集没有正例。"
              "这批样本上任何模型指标都不成立，见文件头的「关于样本量的实话」。\n")

    for name, est in pool:
        oof = np.zeros((len(seeds), len(y)))
        for si, seed in enumerate(seeds):
            for tr, te in logo.split(X, y, groups):
                if y[tr].sum() == 0:
                    oof[si, te] = 0.5     # 该折训练集没有正例，只能给中性分
                    continue
                est_clone = _clone(est, seed)
                est_clone.fit(X[tr], y[tr])
                p = est_clone.predict_proba(X[te])[:, 1] if hasattr(est_clone, "predict_proba") \
                    else est_clone.decision_function(X[te])
                oof[si, te] = p
        score = oof.mean(axis=0)
        spread = oof.std(axis=0).mean()
        # AP 只作排序质量的单一摘要，真正的判据是预算曲线
        ap = be.ap_score(score, y)
        summary.append({"method": name, "ap": round(float(ap), 4),
                        "score_sd_across_seeds": round(float(spread), 4),
                        "blind_folds": n_blind})
        for (run_id, bond), s in zip(keys, score):
            all_rows.append({"method": name, "run_id": run_id, "bond": bond,
                             "score": round(float(s), 6)})
        path = os.path.join(args.outdir, f"scores_{_slug(name)}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run_id", "bond", "score"])
            w.writeheader()
            w.writerows([{"run_id": r["run_id"], "bond": r["bond"], "score": r["score"]}
                         for r in all_rows if r["method"] == name])
        print(f"{name:<22} AP={ap:.3f}  跨种子分数 sd={spread:.3f}  -> {os.path.basename(path)}")

    # 折内调参的规则：和模型用同一套折，但每折只在训练集里挑规则与门限。
    # 这一步是必须的 —— 内置的 U2/U3 那几条规则的常数是在**全部**数据上
    # 看着结果调的，拿它们和折外预测的模型比，等于规则开卷、模型闭卷。
    oof_rule = np.full(len(y), 0.5)
    picks = []
    for tr, te in logo.split(X, y, groups):
        if y[tr].sum() == 0:
            continue
        tr_model = TunedRule(M_rule, rule_names).fit(tr, y[tr])
        oof_rule[te] = tr_model.predict_proba_all(te)
        picks.append(("+".join(sorted(np.unique(groups[te]))), rule_names[tr_model.pick_]))
    ap_r = be.ap_score(oof_rule, y)
    summary.append({"method": "rule:tuned（折内调参）", "ap": round(float(ap_r), 4),
                    "score_sd_across_seeds": 0.0, "blind_folds": n_blind})
    path = os.path.join(args.outdir, "scores_rule_tuned.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "bond", "score"])
        w.writeheader()
        w.writerows([{"run_id": r[0], "bond": r[1], "score": round(float(v), 6)}
                     for r, v in zip(keys, oof_rule)])
    print(f"{'rule:tuned（折内调参）':<22} AP={ap_r:.3f}  每折选中："
          + ", ".join(f"{h}→{q}" for h, q in picks))

    print(f"\n{'方法':<24}{'AP':>7}{'跨种子 sd':>11}{'盲折':>6}")
    for s in sorted(summary, key=lambda x: -x["ap"]):
        print(f"{s['method']:<24}{s['ap']:>7.3f}{s['score_sd_across_seeds']:>11.3f}"
              f"{s['blind_folds']:>6}")

    man = os.path.join(args.outdir, "ml_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "ap", "score_sd_across_seeds",
                                          "blind_folds"])
        w.writeheader()
        w.writerows(summary)
    print(f"\n-> {man}")
    print("注意：AP 只是排序质量摘要。方法与规则的正式比较请把 scores_*.csv 喂给\n"
          "      budget_eval.py --scores，按统一预算看 miss@k。")
    return 0


def _slug(name):
    keep = []
    for ch in name:
        if ch.isalnum():
            keep.append(ch)
        elif ch in "-_":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")


def _clone(est, seed):
    """复制一个未训练的估计器并换随机种子。

    不用 deepcopy：sklearn 估计器带大量内部状态，deepcopy 慢且偶发问题；
    直接 new 一个同类实例、只搬运构造参数更稳。
    """
    from sklearn.base import clone
    e = clone(est)
    params = e.get_params()
    if "random_state" in params:
        e.set_params(random_state=seed)
    for k in list(params):
        if k.endswith("__random_state"):
            e.set_params(**{k: seed})
    return e


if __name__ == "__main__":
    sys.exit(main(sys.argv))
