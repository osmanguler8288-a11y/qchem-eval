#!/usr/bin/env python
"""在 cu04 上执行一条命令并把输出原样带回 —— 加强搜索的远程驱动器。

    export QCE_SSH_PASSWORD='...'
    python deep_run.py "bash run_qtaim_deep.sh tishei_orig --probe-only"
    python deep_run.py --timeout 60 "ls -la /tmp/qce/gjf/*.fchk"

为什么独立成一个小工具而不是直接用 remote.py：remote.py 的 cu04() 依赖它自己
的 _CLIENT 惰性初始化和 push/fetch 流程，那些是给 Gaussian 批量作业准备的；
这里只需要"执行一条命令、拿到 stdout/stderr/rc"，越薄越好。

命令默认在 cu04:/tmp/qce/gjf（工作目录）执行，因为 Multiwfn 永远把 CPprop.txt
写到当前目录，工作目录搞错就等于结果写到别处去了。
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rsh import connect   # noqa: E402

WORK = "/tmp/qce/gjf"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="+", help="要在 cu04 上执行的命令（可带引号）")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--work", default=WORK, help="先 cd 到这里再执行")
    ap.add_argument("--no-cd", action="store_true")
    args = ap.parse_args(argv[1:])

    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")

    cmd = " ".join(args.cmd)
    if not args.no_cd:
        cmd = f"cd {shlex.quote(args.work)} && {cmd}"

    client = connect()
    try:
        inner = f"ssh -o BatchMode=yes cu04 {shlex.quote(cmd)}"
        _, out, err = client.exec_command(inner, timeout=args.timeout)
        o = out.read().decode("utf-8", "replace")
        rc = out.channel.recv_exit_status()
        e = err.read().decode("utf-8", "replace")
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()

    if o:
        sys.stdout.write(o)
    if e:
        sys.stderr.write(e)
    print(f"\n[rc={rc}]")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
