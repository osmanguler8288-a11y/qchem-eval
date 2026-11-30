#!/usr/bin/env python
"""把 cu04 上的加强搜索产物拉回本地。

    export QCE_SSH_PASSWORD='...'
    python deep_fetch.py                       # 拉全部已完成的 run
    python deep_fetch.py tishei_orig           # 只拉指定 run
    python deep_fetch.py --summary-only        # 只拉 deep_ph_summary.tsv

为什么单独写一个而不是复用 qce_get.py：qce_get.py 是「从 mu01 直接 cat」，
而加强搜索的产物在 cu04 上。两跳链路里本机不能直连 cu04，所以必须先
`ssh cu04 'cat 文件'` 在 mu01 上执行、拿回的是 cu04 的字节流。sftp 在这条
链路上恒 ENOENT（见 rsh.py 注释），只能用 cat 当下载通道。

读的是 stdout 的**原始字节**，不经 decode —— .mwf.log 里偶尔有 Multiwfn
的绘图控制字符，按 utf-8 解会替换成 U+FFFD，虽然不影响我们解析的那几个
正则，但会让 md5 对不上，事后排查时白费时间。

产物落在 field_test/qtaim_deep/：
    <name>.deep.CPprop.txt     最终临界点属性
    <name>.deep.mwf.clean.txt  去掉进度条后的日志（路径摘要在这里）
    <name>.deep.ph.tsv         各档 PH
    deep_ph_summary.tsv        所有 run 的 PH 并排
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rsh import connect, shell_quote   # noqa: E402

REMOTE = "/tmp/qce/gjf"
LOCAL = os.path.join(HERE, "qtaim_deep")

SUFFIXES = (".deep.CPprop.txt", ".deep.mwf.clean.txt", ".deep.ph.tsv")


def _run(client, cmd, timeout=600.0):
    _, out, err = client.exec_command(cmd, timeout=timeout)
    data = out.read()
    rc = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    return rc, data, e


def fetch(client, remote_name, local_dir, timeout=600.0):
    """从 cu04 取一个文件。返回 (字节数, rc)。文件不存在时返回 (0, 非0)。"""
    remote_path = f"{REMOTE}/{remote_name}"
    # 用 test -s 先探一下，避免 cat 不存在时把 stderr 混进来
    cmd = f"ssh -o BatchMode=yes cu04 'cat {shell_quote(remote_path)}'"
    rc, data, err = _run(client, cmd, timeout)
    if rc != 0:
        return 0, rc
    dst = os.path.join(local_dir, remote_name)
    with open(dst, "wb") as f:
        f.write(data)
    return len(data), 0


def list_remote_runs(client):
    cmd = (f"ssh -o BatchMode=yes cu04 "
           f"'ls -1 {REMOTE}/*.deep.ph.tsv 2>/dev/null | xargs -n1 basename'")
    rc, data, err = _run(client, cmd, 120)
    if rc != 0:
        return []
    return [ln.strip() for ln in data.decode("utf-8", "replace").splitlines()
            if ln.strip().endswith(".deep.ph.tsv")]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="只拉这些 run（默认拉全部已完成的）")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv[1:])

    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")
    os.makedirs(LOCAL, exist_ok=True)

    client = connect()
    try:
        if args.runs:
            names = args.runs
        else:
            files = list_remote_runs(client)
            names = [f[: -len(".deep.ph.tsv")] for f in files]
            print(f"cu04 上已完成 {len(names)} 个 deep run")

        total = 0
        if not args.summary_only:
            for nm in sorted(names):
                got = []
                for suf in SUFFIXES:
                    n, rc = fetch(client, nm + suf, LOCAL)
                    if rc == 0:
                        got.append(f"{suf.rsplit('.', 1)[0].split('.')[-1]}:{n}")
                        total += n
                print(f"  {'✓' if got else '✗'} {nm:<22}{'  '.join(got)}")
        n, rc = fetch(client, "deep_ph_summary.tsv", LOCAL, 300)
        if rc == 0:
            print(f"  ✓ deep_ph_summary.tsv  {n} B")
            total += n
        else:
            print("  ✗ deep_ph_summary.tsv 不存在（批量脚本还没跑完汇总？）")
        print(f"\n共 {total / 1024:.0f} KB -> {os.path.relpath(LOCAL, HERE)}")
        return 0
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
