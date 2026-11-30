#!/usr/bin/env python
"""第 1 步交付：加强搜索后的标签复核（三类分级重算 + 对照组自检）。

## 这个脚本回答两个问题，第二个比第一个重要

**问题 A（标签级）**：27 条拓扑候选，加强搜索之后还剩几条？

    缺失侧现在有这条边了   -> 原来是搜索漏点，标签撤回（retracted）
    缺失侧仍然没有，两侧都自洽 -> 确认变化（confirmed）
    仍然有一侧不自洽        -> 仍不可判定（undetermined）

**问题 B（分子级，更要命）**：加强搜索会不会**凭空造出拓扑差异**？

组 1 的 8 个分子原本两侧 Poincaré–Hopf 残差都等于 1、一条拓扑标签都没有，
是天然的负例。如果加强搜索之后它们冒出差异，说明：

  · 之前的漏搜是**不对称的**（MLIP 侧几何更弥散、更容易漏），
  · 那 27 条标签里「lost 多于 new」这个方向性本身就不可信，
  · 不管问题 A 的答案是什么，整套拓扑标签都得重做。

所以这个脚本把问题 B 印在最前面，而不是附在末尾。

## 为什么不直接信 depth CPprop 的 CP 个数

CPprop 只列找到的 CP。找到多少是搜索质量的函数，不是分子的性质。
唯一的客观判据是 Poincaré–Hopf 残差（孤立有限分子恒等于 1）加上
n(3,-3) 是否等于原子数 —— 后者单独拎出来看，因为「缺核临界点」
会让残差为正而掩盖真正缺的 (3,-1)。

用法：
    python deep_relabel.py                 # 需要先跑 deep_fetch.py
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from audit_graph import cp_index, paths   # noqa: E402  复用 CPprop/日志解析

OUT = os.path.join(HERE, "eval_out_v2")
DEEP = os.path.join(HERE, "qtaim_deep")
SHALLOW_CP = os.path.join(HERE, "qtaim50")
SHALLOW_LOG = os.path.join(HERE, "logs50")

DATA_BUG_MOL = {"HIXYES", "XUYCAV"}

# DEEP 目录的 {小写文件名: 真实文件名} 索引，由 main 填。
# 存在的理由见 deep_edges 的 docstring。
_DEEP_FILES = None

# 组 1：8 个两侧都自洽的分子 —— 负例集，问题 B 的检验对象
CONTROLS = ["FEVWEL", "GUKSEM", "MOGHIA", "NEQYOA",
            "QAGRUM", "QOLPEM", "RUGMUB", "VAQXAN"]


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------
def read_ph(run):
    """deep.ph.tsv -> [{'tier','nNCP','nBCP','nRCP','nCCP','residual'}]"""
    p = os.path.join(DEEP, f"{run}.deep.ph.tsv")
    if not os.path.exists(p):
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                rows.append({k: int(v) for k, v in r.items()})
            except (TypeError, ValueError):
                continue
    return rows


def read_natom(run):
    """从 deep 日志头取 'Total atoms: 42'。取不到返回 None。"""
    p = os.path.join(DEEP, f"{run}.deep.mwf.clean.txt")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if "Total atoms:" in ln:
                return int(ln.split("Total atoms:")[1].split()[0])
    return None


def edges_from(cpfile, logfile):
    """(CPprop, mwf 日志) -> 边集合（frozenset of 1-based 核序号）。"""
    if not (os.path.exists(cpfile) and os.path.exists(logfile)):
        return None
    cps = cp_index(cpfile)
    ps = paths(logfile)
    if not ps:
        return None
    by_bcp = defaultdict(set)
    for bcp, nuc in ps:
        k = cps.get(nuc, {}).get("nuc")
        if k is not None:
            by_bcp[bcp].add(k)
    edges = set()
    for ns in by_bcp.values():
        if len(ns) == 2:
            edges.add(frozenset(ns))
    return edges


def deep_edges(run):
    """按**小写**解析真实文件名。

    试跑的 4 个体系落盘时用的是小写 mol 名（`tishei_orig`、`barqiv_mlip`），
    而标签表里是大写（`TISHEI`）。Windows 的 NTFS 大小写不敏感，
    `os.path.exists("TISHEI_orig...")` 会返回 True，于是文件照样读得到 ——
    在 Windows 上这个 bug 只在 `info` 字典那一层露头（键是字符串，敏感），
    表现为「两侧都不自洽」，而不是「缺产物」。换到 Linux 就变成缺产物。
    两种表现都是错的，所以这里统一走一次真实文件名索引。
    """
    a, b = _resolve(f"{run}.deep.CPprop.txt"), _resolve(f"{run}.deep.mwf.clean.txt")
    return edges_from(a, b) if (a and b) else None


def _resolve(name):
    """在 DEEP 里按小写找真实文件名。找不到返回 None（不要返回拼出来的路径）。"""
    if _DEEP_FILES is None:
        return None
    real = _DEEP_FILES.get(name.lower())
    return os.path.join(DEEP, real) if real else None


def shallow_edges(mol, side):
    low = mol.lower()
    return edges_from(os.path.join(SHALLOW_CP, f"{low}_{side}.CPprop.txt"),
                      os.path.join(SHALLOW_LOG, f"{low}_{side}.mwf.log"))


def name2idx(bond):
    a, b = bond.split("-")
    return (int("".join(c for c in a if c.isdigit())),
            int("".join(c for c in b if c.isdigit())))


def side_run(run_id, side):
    """标签表的 run_id（`TISHEI/mn20`）+ side -> 审计/深搜里的 run 名。

    标签表的 run_id 是 `{MOL}/{超参变体}`，审计表是 `{mol小写}_{side}[_{变体}]`。
    两套命名必须显式换算，别用 `f"{mol}_{side}"` 糊过去 —— 那个写法对
    `TISHEI/mn100` 会得到 `TISHEI_mlip`，指向 mn20 的产物，把两个模型混成一个。
    """
    mol, _, var = run_id.partition("/")
    base = mol.lower()
    if side == "orig":
        return f"{base}_orig"
    # mn20 是默认变体，落盘时不带后缀；其余变体（目前只有 mn100）带。
    return f"{base}_mlip" if var in ("", "mn20") else f"{base}_mlip_{var}"


# ---------------------------------------------------------------------------
# 自洽判据
# ---------------------------------------------------------------------------
def consistent(residual, n_ncp, natom):
    """清单自洽 = 残差 == 1 且核临界点数 == 原子数。

    第二个条件单独列，是因为缺 (3,-3) 会让残差偏正、恰好抵消缺掉的
    (3,-1)，残差仍可能等于 1 —— 那是最坏的一种「假自洽」。
    """
    if residual is None:
        return False
    if n_ncp is None or natom is None:
        return residual == 1
    return residual == 1 and n_ncp == natom


def load_shallow_audit():
    """cpsearch_audit.csv -> run_id -> dict"""
    d = {}
    p = os.path.join(OUT, "cpsearch_audit.csv")
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r["run_id"]] = r
    return d


def main(argv):
    global _DEEP_FILES
    if os.path.isdir(DEEP):
        _DEEP_FILES = {f.lower(): f for f in os.listdir(DEEP)}
    shallow = load_shallow_audit()
    runs = sorted({f[: -len(".deep.ph.tsv")] for f in os.listdir(DEEP)
                   if f.endswith(".deep.ph.tsv")}) if os.path.isdir(DEEP) else []
    if not runs:
        raise SystemExit(f"{DEEP} 里没有 deep.ph.tsv —— 先跑 deep_fetch.py")

    # =======================================================================
    # 一、逐 run：加强之后到底干不干净
    # =======================================================================
    print("=" * 92)
    print("一、逐 run：加强搜索之后 PH 是否收敛到 1（残差为原始和，不是偏差）")
    print("  档位顺序：1=基线(2,3) 2=撒点第1轮 3=撒点第2/3轮 4=步长0.5 5=Hessian收紧；"
          "\n  末尾多出的一档是写 CPprop 前那次『打印全部 CP』，与第 5 档应完全相同 ——"
          "\n  不同就说明选项 8/7 改动了 CP 集合，那是个必须回头查的异常。")
    print("=" * 92)
    print(f"{'run':<18}{'原子':>5}{'旧残差':>7}  {'各档残差（按执行顺序）':<30}"
          f"{'末档NCP':>8}{'判定':>10}")

    info = {}
    shallow_lc = {k.lower(): v for k, v in shallow.items()}
    for run in runs:
        tiers = read_ph(run)
        nat = read_natom(run)
        old = shallow_lc.get(run.lower(), {})
        ph_old = int(old["ph_residual"]) if old.get("ph_residual") not in (None, "") else None
        seq = " -> ".join(str(t["residual"]) for t in tiers) if tiers else "（无）"
        last = tiers[-1] if tiers else None
        ok = consistent(last["residual"] if last else None,
                        last["nNCP"] if last else None, nat)
        info[run] = {"tiers": tiers, "natom": nat, "ph_old": ph_old,
                     "final": last, "consistent": ok,
                     "warn_old": old.get("missing_warn") == "1"}
        print(f"{run:<18}{nat if nat else '?':>5}{ph_old if ph_old is not None else '?':>7}"
              f"  {seq:<30}{(last['nNCP'] if last else 0):>8}"
              f"{'✓ 自洽' if ok else '✗ 不自洽':>10}")

    n_ok = sum(1 for v in info.values() if v["consistent"])
    n_ok_old = sum(1 for k, v in info.items()
                   if v["ph_old"] == 1 and not v["warn_old"])
    print(f"\n  旧搜索自洽 {n_ok_old}/{len(runs)}  ->  加强后自洽 {n_ok}/{len(runs)}")

    # =======================================================================
    # 二、对照组：加强搜索会不会凭空造出拓扑差异（问题 B）
    # =======================================================================
    print()
    print("=" * 92)
    print("二、对照组自检：加强搜索会不会凭空造出拓扑差异（问题 B，优先级最高）")
    print("=" * 92)
    print("  这 8 个分子旧搜索两侧残差都为 1、零拓扑标签。若加强后冒出差异，")
    print("  说明漏搜是不对称的，全部拓扑标签作废。")

    diffs = {}
    for mol in CONTROLS:
        eo_d = deep_edges(f"{mol}_orig")
        em_d = deep_edges(f"{mol}_mlip")
        eo_s = shallow_edges(mol, "orig")
        em_s = shallow_edges(mol, "mlip")
        if eo_d is None or em_d is None:
            diffs[mol] = None
            continue
        d_deep = eo_d ^ em_d
        d_shallow = (eo_s ^ em_s) if (eo_s is not None and em_s is not None) else set()
        diffs[mol] = {"deep": d_deep, "shallow": d_shallow,
                      "n_orig": len(eo_d), "n_mlip": len(em_d)}

    print(f"\n  {'分子':<10}{'旧差异':>7}{'新差异':>7}   新出现的差异（deep 有、shallow 无）")
    new_total = 0
    for mol in CONTROLS:
        d = diffs[mol]
        if d is None:
            print(f"  {mol:<10}{'?':>7}{'?':>7}   缺 deep 产物")
            continue
        fresh = d["deep"] - d["shallow"]
        new_total += len(fresh)
        txt = "、".join("-".join(str(x) for x in sorted(e)) for e in sorted(
            fresh, key=lambda e: sorted(e))) or "—"
        print(f"  {mol:<10}{len(d['shallow']):>7}{len(d['deep']):>7}   {txt}")

    n_have = sum(1 for mol in CONTROLS if diffs[mol] is not None)
    print(f"\n  对照组新造出差异：{new_total} 条（{n_have}/{len(CONTROLS)} 个分子有 deep 产物）")
    if n_have == 0:
        print("  ⇒ 还没有对照组数据，问题 B 未作答。这一问不答，标签级结论不能采信。")
    elif new_total == 0:
        print("  ⇒ 加强搜索没有在负例上造出差异。漏搜在这 8 个分子上是对称的，"
              "27 条标签的方向性暂可沿用。")
    else:
        print("  ⇒ 【警告】加强搜索在负例上造出了差异。这说明漏搜不对称，"
              "『lost 远多于 new』这个方向性不能沿用，须重估全部拓扑标签。")
    if 0 < n_have < len(CONTROLS):
        print(f"  （另有 {len(CONTROLS) - n_have} 个对照分子还没跑完，结论是部分的）")

    # =======================================================================
    # 三、标签级：27 条拓扑候选重分级
    # =======================================================================
    print()
    print("=" * 92)
    print("三、标签级：拓扑候选重分级")
    print("=" * 92)
    src = os.path.join(OUT, "label_review_table.csv")
    rows = [r for r in csv.DictReader(open(src, encoding="utf-8"))
            if r["status"] in ("lost", "new")]

    # 同一 (run_id, bond) 若重复出现，按 run 去重。
    # 注意 **不要按 mol 去重**：TISHEI 的 Ti1-C9 在复核表里出现两次，是
    # `TISHEI/mn20` 与 `TISHEI/mn100` 两个**不同的 mlip 变体**，不是重复行。
    # 按 mol 折叠会把没做深搜的 mn100 也判成 confirmed —— 假信心。
    _rank = {"data_bug": 0, "undetermined": 1, "missed_candidate": 2}
    uniq = {}
    for r in rows:
        k = (r["run_id"], r["bond"])
        if k not in uniq or _rank.get(r["label_class"], 9) < _rank.get(uniq[k]["label_class"], 9):
            uniq[k] = r
    n_dup = len(rows) - len(uniq)
    rows = list(uniq.values())
    if n_dup:
        print(f"  （复核表里有 {n_dup} 条重复的 (run, 键)，已按 run 去重）")

    # info 的键来自文件名（小写），标签表用大写。见 deep_edges 的 docstring。
    info_lc = {k.lower(): v for k, v in info.items()}

    out_rows = []
    for r in rows:
        mol = r["mol_id"]
        st = r["status"]
        absent = r["absent_side"]           # 'mlip' 或 'orig'
        other = "orig" if absent == "mlip" else "mlip"
        i, j = name2idx(r["bond"])
        e = frozenset((i, j))

        ra, ro = side_run(r["run_id"], absent), side_run(r["run_id"], other)
        ea, eo = deep_edges(ra), deep_edges(ro)
        na, no = info_lc.get(ra.lower(), {}), info_lc.get(ro.lower(), {})
        ca, co = na.get("consistent"), no.get("consistent")

        if r["label_class"] == "data_bug" or mol in DATA_BUG_MOL:
            # 两侧喂了同一份波函数 / 算在起始几何上，不是标签问题。
            # 加强搜索只会把「同一份波函数」再搜一遍，不改变这个结论。
            cls, why = "data_bug", "两侧同一份波函数/算在起始几何，与搜索深浅无关"
        elif eo is None or ea is None:
            cls, why = "undetermined", "缺 deep 产物，无法复核"
        elif not na or not no:
            # 边读得到但 info 里没有 —— 正常不该发生，出现就是名字没对上。
            cls, why = "undetermined", (
                f"名字未匹配到加强结果（{absent}侧{'有' if na else '无'}、"
                f"{other}侧{'有' if no else '无'}）—— 查大小写")
        elif e in ea:
            cls, why = "retracted", (
                f"加强搜索在{absent}侧补出了这条边"
                f"（该侧残差 {na.get('ph_old')}->{_res(na)}）→ 原标签是搜索漏点")
        elif ca and co:
            cls, why = "confirmed", "加强后两侧均自洽，缺失侧仍无此边"
        else:
            cls, why = "undetermined", (
                f"加强后仍不自洽：{absent}侧{_res(na)}、{other}侧{_res(no)}")

        out_rows.append({
            "run_id": r["run_id"], "mol_id": mol, "bond": r["bond"],
            "status": st, "absent_side": absent,
            "old_class": r["label_class"],
            "new_class": cls, "reason": why,
        })

    cnt = Counter(x["new_class"] for x in out_rows)
    print(f"  {'新分类':<14}{'条数':>5}  含义")
    print(f"  {'confirmed':<14}{cnt['confirmed']:>5}  确认变化（两侧自洽且缺失侧仍无此边）")
    print(f"  {'retracted':<14}{cnt['retracted']:>5}  标签撤回（加强搜索补出了这条边 → 原来是漏搜）")
    print(f"  {'undetermined':<14}{cnt['undetermined']:>5}  仍不可判定（加强后仍有一侧不自洽）")
    print(f"  {'data_bug':<14}{cnt['data_bug']:>5}  数据错误（不是标签问题，不计入三类）")
    print(f"  {'三类合计':<14}{sum(cnt[k] for k in ('confirmed', 'retracted', 'undetermined')):>5}")

    moved = Counter()
    for x in out_rows:
        if x["old_class"] != x["new_class"]:
            moved[(x["old_class"], x["new_class"])] += 1
    if moved:
        print("\n  与复核表（重搜前）的迁移：")
        for (a, b), n in sorted(moved.items(), key=lambda kv: -kv[1]):
            print(f"    {a:<18} -> {b:<14}{n:>4}")

    print("\n  逐条：")
    for x in sorted(out_rows, key=lambda y: (y["new_class"], y["mol_id"], y["bond"])):
        print(f"    {x['mol_id']:<9}{x['bond']:<10}{x['status']:<5}"
              f"{x['old_class']:<18}-> {x['new_class']:<14}{x['reason']}")

    # =======================================================================
    # 四、落盘
    # =======================================================================
    dst = os.path.join(OUT, "label_relabel_deep.csv")
    cols = ["run_id", "mol_id", "bond", "status", "absent_side",
            "old_class", "new_class", "reason"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)

    dst2 = os.path.join(OUT, "deep_ph_vs_shallow.csv")
    with open(dst2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "natom", "ph_shallow", "ph_deep_final",
                    "nNCP_final", "nBCP_final", "tiers", "consistent_deep"])
        for run in runs:
            v = info[run]
            w.writerow([run, v["natom"], v["ph_old"],
                        v["final"]["residual"] if v["final"] else "",
                        v["final"]["nNCP"] if v["final"] else "",
                        v["final"]["nBCP"] if v["final"] else "",
                        "|".join(str(t["residual"]) for t in v["tiers"]),
                        int(v["consistent"])])

    print(f"\n-> {os.path.relpath(dst, HERE)}")
    print(f"-> {os.path.relpath(dst2, HERE)}")
    print("\n注意：retracted 是「原来那条标签不成立」，不是「这根键没变化」——")
    print("      它说明最初那次搜索没搜到临界点，所以差异是搜索产物。")
    return 0


def _res(v):
    """把某 run 的末档残差格式化成字符串，取不到给 '?'。"""
    f = v.get("final")
    return f["residual"] if f else "?"


if __name__ == "__main__":
    sys.exit(main(sys.argv))
