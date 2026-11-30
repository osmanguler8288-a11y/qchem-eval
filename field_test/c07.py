#!/usr/bin/env python
"""cu07 的薄驱动器：执行命令 / 上传 / 取回。

为什么不直接把 deep_run.py 加个 --host：那个脚本把工作目录钉在
`/tmp/qce/gjf`（Multiwfn 永远往当前目录写 CPprop.txt，钉死是对的），
而 cu07 上跑的是 EqV2 弛豫，工作目录是 `/localdata/mqh/desc-bench`，
两套语义混在一个工具里早晚会串味。

用法：
    export QCE_SSH_PASSWORD='...'
    python c07.py run "nvidia-smi --query-gpu=memory.used --format=csv,noheader"
    python c07.py run --work /localdata/mqh/desc-bench/scripts "ls *.py"
    python c07.py put scripts/perturb_start.py /localdata/mqh/desc-bench/scripts/perturb_start.py
    python c07.py get /localdata/mqh/desc-bench/geom_pert/perturb.json ./geom_pert/

`sftp` 在两跳链路上不可用（CMD_OPEN 恒 ENOENT，连 /tmp 都打不开），
所以上传走 `ssh cu07 'cat > 文件'`、下载走 `ssh cu07 'cat 文件'`。
down 时若目标是目录，按远端文件名落进去。
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rsh import connect, put_stream, shell_quote  # noqa: E402

HOST = "cu07"
WORK = "/localdata/mqh/desc-bench"


def _two_hop(cmd: str, timeout: float):
    """在 mu01 上执行 `ssh cu07 <cmd>`，返回 (rc, stdout, stderr)。"""
    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")
    client = connect()
    try:
        inner = f"ssh -o BatchMode=yes {HOST} {shell_quote(cmd)}"
        _, out, err = client.exec_command(inner, timeout=timeout)
        o = out.read().decode("utf-8", "replace")
        rc = out.channel.recv_exit_status()
        e = err.read().decode("utf-8", "replace")
        return rc, o, e
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()


def do_run(args):
    cmd = " ".join(args.cmd)
    if args.work:
        cmd = f"cd {shlex.quote(args.work)} && {cmd}"
    rc, o, e = _two_hop(cmd, args.timeout)
    if o:
        sys.stdout.write(o)
    if e:
        sys.stderr.write(e)
    return rc


def do_put(args):
    """上传：整条链路上只有 mu01 的 stdin 能写，所以让 cu07 那头做 `cat > 文件`。"""
    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")
    client = connect()
    try:
        # 先确保目标目录存在（put_stream 不会自动建目录）
        d = os.path.dirname(args.remote)
        if d:
            client.exec_command(f"ssh -o BatchMode=yes {HOST} "
                                f"{shell_quote('mkdir -p ' + shlex.quote(d))}")[1] \
                .channel.recv_exit_status()
        # 把远端命令换成 ssh 两跳，put_stream 的写入逻辑不用改
        orig = client.exec_command

        def exec_via_ssh(cmd, timeout=None):
            return orig(f"ssh -o BatchMode=yes {HOST} {shell_quote(cmd)}",
                        timeout=timeout or 7200)

        client.exec_command = exec_via_ssh
        n = put_stream(client, args.local, args.remote)
        print(f"uploaded {n} bytes  {args.local} -> {HOST}:{args.remote}")
        return 0
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()


def do_get(args):
    """下载：走 `ssh cu07 'cat 文件'`，读原始字节不 decode —— decode 会让
    非 UTF-8 的二进制（fchk、图片）在写回时变长，md5 就对不上了。"""
    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")
    dst = args.local
    if os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(args.remote))
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)

    client = connect()
    try:
        inner = f"ssh -o BatchMode=yes {HOST} {shell_quote('cat ' + shlex.quote(args.remote))}"
        _, out, err = client.exec_command(inner, timeout=args.timeout)
        data = out.read()
        rc = out.channel.recv_exit_status()
        e = err.read().decode("utf-8", "replace")
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()

    if rc != 0:
        sys.stderr.write(f"取回失败 rc={rc}: {e[:300]}\n")
        return rc
    with open(dst, "wb") as f:
        f.write(data)
    print(f"downloaded {len(data)} bytes  {HOST}:{args.remote} -> {dst}")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="verb", required=True)

    r = sub.add_parser("run", help="执行一条命令")
    r.add_argument("cmd", nargs="+")
    r.add_argument("--work", default=WORK, help=f"先 cd 到这里（默认 {WORK}）")
    r.add_argument("--no-cd", action="store_true")
    r.add_argument("--timeout", type=float, default=1800.0)
    r.set_defaults(fn=do_run)

    p = sub.add_parser("put", help="上传一个文件")
    p.add_argument("local")
    p.add_argument("remote")
    p.set_defaults(fn=do_put)

    g = sub.add_parser("get", help="取回一个文件（目标是目录则按远端文件名落进去）")
    g.add_argument("remote")
    g.add_argument("local")
    g.add_argument("--timeout", type=float, default=1800.0)
    g.set_defaults(fn=do_get)

    args = ap.parse_args(argv[1:])
    if getattr(args, "no_cd", False):
        args.work = ""
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
