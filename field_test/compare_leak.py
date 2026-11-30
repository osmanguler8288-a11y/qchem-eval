"""把「泄漏口径」和「诚实口径」两张核时预算表并排打出来。

为什么需要这个脚本：`budget_eval.py` 一次只吃一个 `--scores-dir`，而这次要比的
恰恰是同一批单元、同一个折划分、同一套预算，只有**特征来源**不同。并排看才
能回答那个唯一重要的问题：泄漏值多少个百分点。

用法：
    python compare_leak.py eval_out_v2/budget_coreh_leaky.csv \
                          eval_out_v2/budget_coreh_legal.csv
"""
import csv
import sys


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                b = float(r["budget"])
            except (TypeError, ValueError):
                continue
            out[(r["method"], b)] = r
    return out


def f(r, k, fmt="{:.0f}", dash="—"):
    if r is None:
        return dash
    v = r.get(k, "")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return dash
    if x != x:
        return dash
    return fmt.format(x)


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    a, b = load(argv[1]), load(argv[2])
    budgets = sorted({k[1] for k in a} | {k[1] for k in b})

    names = []
    for src in (a, b):
        for (m, _) in src:
            if m not in names:
                names.append(m)

    for bd in budgets:
        print(f"\n=== 预算 {bd:g} 核时 ===")
        print(f"{'方法':<26}{'泄漏口径':>10}{'诚实口径':>10}{'差(pp)':>9}"
              f"{'核时(泄)':>10}{'核时(诚)':>10}{'分子数(诚)':>11}")
        for m in names:
            ra, rb = a.get((m, bd)), b.get((m, bd))
            if ra is None and rb is None:
                continue
            sa, sb = f(ra, "recall", "{:.3f}"), f(rb, "recall", "{:.3f}")
            try:
                d = f"{(float(sb) - float(sa)) * 100:+.1f}"
            except ValueError:
                d = "—"
            print(f"{m:<26}{sa:>10}{sb:>10}{d:>9}"
                  f"{f(ra, 'core_h'):>10}{f(rb, 'core_h'):>10}"
                  f"{f(rb, 'cost'):>11}")

    # 真上界单独点出来：诚实口径下各方法离它还有多远
    print("\n=== 到真上界的距离（诚实口径）===")
    for bd in budgets:
        ub = b.get(("oracle 每核时（真上界）", bd))
        if ub is None:
            ub = a.get(("oracle 每核时（真上界）", bd))
        if ub is None:
            continue
        try:
            u = float(ub["recall"])
        except (TypeError, ValueError):
            continue
        print(f"  预算 {bd:g} 核时，真上界 {u:.3f}")
        for m in names:
            rb = b.get((m, bd))
            if rb is None or m.startswith("oracle"):
                continue
            try:
                s = float(rb["recall"])
            except (TypeError, ValueError):
                continue
            print(f"    {m:<26}{s:.3f}  ({s / u:.0%} of 上界)" if u else "")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
