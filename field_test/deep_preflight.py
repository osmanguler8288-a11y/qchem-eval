#!/usr/bin/env python
"""跑加强搜索之前的只读预检 —— 不提交任何作业，只回答「现在能不能开跑」。

## 为什么必须先查这一遍

`qtaim_deep_batch.sh` 是几十个 `run_qtaim_deep.sh` 串起来的，每个都要先拿到
波函数（fchk，没有就重跑 PBE0 单点）。而 `qtaim_batch.sh` 当年成功的标志之一
就是 **跑完立刻 `rm -f chk fchk`**（一个 45 原子体系的 chk 37 MB、fchk 25 MB，
50 个作业就是 3 GB，/tmp 撑不住）。

所以现在最可能的坏情况是：**fchk 全没了、gjf 也只剩一部分**。这时候直接开跑，
结果是每个体系都停在「MISSING gjf」，9 小时一个字也不出。

预检回答四件事：

  1. 每个靶子体系的四件套状态：`gjf`（能不能重算）/ `fchk`（能不能直接搜）/
     `chk`（能不能 formchk 省一次单点）/ `deep.CPprop`（是不是已跑过）
  2. 磁盘：`/tmp` 与 scratch 目录余量（重跑单点要写 .rwf，一个能到 1.5 GB）
  3. 已有产物：上次跑了一半的 `.deep.*` 文件，决定要不要续跑
  4. Multiwfn 与 g16 可用性

## 用法

    export QCE_SSH_PASSWORD='...'
    python deep_preflight.py                      # 用 gauss/deep_targets.txt
    python deep_preflight.py --list my.txt

输出是一张表 + 一句「能不能开跑」。退出码 0 = 可以开跑；1 = 缺东西，附补救命令。
"""

from __future__ import annotations

import argparse
import base64
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rsh import connect          # noqa: E402

WORK = "/tmp/qce/gjf"


def cu04(client, cmd, timeout=180.0):
    """经 mu01 跳到 cu04 执行。cu04 上 mu01 是免密的（见 remote.py 的拓扑注释）。"""
    inner = f"ssh -o BatchMode=yes cu04 {shlex.quote(cmd)}"
    _, out, err = client.exec_command(inner, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    rc = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    return rc, o, e


def run_script(client, script, timeout=180.0):
    """把脚本 base64 编码后送过去执行 —— 避免多层引号地狱。"""
    b = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return cu04(client, f"echo {b} | base64 -d | bash", timeout)


def read_targets(path):
    names = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names.append(line)
    return names


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=os.path.join(HERE, "gauss", "deep_targets.txt"))
    ap.add_argument("--work", default=WORK)
    args = ap.parse_args(argv[1:])

    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")

    names = read_targets(args.list)
    if not names:
        raise SystemExit(f"清单为空：{args.list}")

    # 一行一个体系的四件套状态，末行汇总环境
    listed = " ".join(shlex.quote(n) for n in names)
    script = f"""
cd {shlex.quote(args.work)} 2>/dev/null || {{ echo "__NODIR__"; exit 0; }}
echo "__MWF__ $( [ -x /tmp/qce/soft/multiwfn/Multiwfn_noGUI ] && echo 1 || echo 0 )"
echo "__G16__ $( [ -x /opt/soft/g16/g16 ] && echo 1 || echo 0 )"
echo "__DF1__ $(df -P -m /tmp | tail -1 | awk '{{print $4}}')"
echo "__DF2__ $(df -P -m "${{QCE_SCRDIR:-/tmp/gscr_mayj}}" 2>/dev/null | tail -1 | awk '{{print $4}}')"
echo "__RUN__ $(ls -1 *.deep.CPprop.txt 2>/dev/null | wc -l)"
for n in {listed}; do
  g=0; f=0; c=0; d=0
  [ -s "$n.gjf" ] && g=1
  [ -s "$n.fchk" ] && f=1
  [ -s "$n.chk" ] && c=1
  [ -s "$n.deep.CPprop.txt" ] && d=1
  echo "__T__ $n $g $f $c $d"
done
"""
    client = connect()
    try:
        rc, out, err = run_script(client, script)
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()

    if "__NODIR__" in out:
        raise SystemExit(f"cu04 上找不到工作目录 {args.work}")
    if rc != 0 and not out.strip():
        raise SystemExit(f"远端脚本 rc={rc}：{err[:400]}")

    env = {}
    status = []
    for line in out.splitlines():
        if line.startswith("__T__ "):
            _, n, g, f, c, d = line.split()
            status.append((n, g == "1", f == "1", c == "1", d == "1"))
        elif line.startswith("__"):
            k, _, v = line.partition(" ")
            env[k] = v.strip()

    # ---- 汇总
    n_all = len(status)
    n_done = sum(1 for s in status if s[4])
    n_ready = sum(1 for s in status if s[2])          # 有 fchk，直接能搜
    n_chk = sum(1 for s in status if not s[2] and s[3])  # 有 chk，formchk 就行
    n_resp = sum(1 for s in status if not s[2] and not s[3] and s[1])  # 要重跑单点
    n_dead = sum(1 for s in status if not any(s[1:]))  # 四件套全无

    print(f"\n预检：{os.path.basename(args.list)}｜{n_all} 个体系｜工作目录 {args.work}")
    print(f"  Multiwfn {'可用' if env.get('__MWF__') == '1' else '**缺失**'}"
          f"｜g16 {'可用' if env.get('__G16__') == '1' else '**缺失**'}")
    print(f"  /tmp 余量 {env.get('__DF1__', '?')} MB"
          f"｜scratch 余量 {env.get('__DF2__', '?')} MB"
          f"（单点 .rwf 峰值约 1.5 GB/并发）")
    print(f"  已跑过（有 deep.CPprop）{n_done} 个 —— 批量脚本会自动跳过")

    print(f"\n{'体系':<18}{'gjf':>5}{'fchk':>6}{'chk':>5}{'已完成':>7}  开跑代价")
    print("-" * 62)
    for n, g, f, c, d in status:
        if d:
            cost = "跳过"
        elif f:
            cost = "直接搜（最省）"
        elif c:
            cost = "formchk + 搜"
        elif g:
            cost = "**重跑单点 ~20 min**"
        else:
            cost = "**缺 gjf，跑不了**"
        print(f"{n:<18}{'✓' if g else '·':>5}{'✓' if f else '·':>6}"
              f"{'✓' if c else '·':>5}{'✓' if d else '·':>7}  {cost}")

    # ---- 结论
    print()
    todo = n_all - n_done
    if env.get("__MWF__") != "1" or env.get("__G16__") != "1":
        print("✗ 不能开跑：Multiwfn 或 g16 不可用。")
        return 1
    if n_dead:
        miss = [s[0] for s in status if not any(s[1:])]
        print(f"✗ 有 {n_dead} 个体系四件套全无，先补齐再跑：")
        print("    " + " ".join(miss))
        print("  补齐办法：把 field_test/sample/gjf/ 下对应的 <name>.gjf 推到 "
              f"cu04:{args.work}/")
        return 1

    remain = n_ready + n_chk + n_resp
    # 单点 20 min、Multiwfn 约 10 min；3 并行。已经能直接搜的不用付单点钱。
    est = (n_ready * 10 + n_chk * 10 + n_resp * 30) / 3.0
    print(f"✓ 可以开跑。待跑 {remain} 个："
          f"直接搜 {n_ready}｜formchk 后搜 {n_chk}｜要重跑单点 {n_resp}")
    print(f"  粗估 {est / 60:.1f} 小时（3 并行）。建议先跑 2 个试水：")
    print(f"    head -20 gauss/deep_targets.txt | grep -v '^#' | head -2 > t2.txt")
    print(f"    bash gauss/qtaim_deep_batch.sh t2.txt 1")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
