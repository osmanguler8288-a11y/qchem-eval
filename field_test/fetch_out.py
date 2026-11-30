#!/usr/bin/env python3
"""把 cu04 上的 CPprop / 日志批量拉回本地。

## 两条路，为什么选这条

`/tmp/qce/gjf` 在 cu04 的本地盘上，mu01 看不见（mu01 只挂到 `/nfs-cu07-*`
这类共享盘）。而 `/home/mayj` 是 mu01 / cu04 共享的。所以：

  1. 在 cu04 上 `tar czf /home/mayj/_bundle.tgz`（文件落在共享 home）
  2. 回到 mu01，用 sftp `get` 那个 tgz

sftp 在 mu01 这一跳是可用的（`rsh.py put` 实测能传 36 KB 的 tgz），
所以不再需要 `pull_xyz.py` 那套 base64 / ASCII 哨兵。哨兵那套是给
"只能 cat"链路的兜底，二进制文件走它会被 str 解码悄悄丢字节。

用法：
    python fetch_out.py --dir /tmp/qce/gjf --out out_bundle
    python fetch_out.py --patterns '*.CPprop.txt' '*.log' '*.mwf.clean.txt'
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile

import rsh

TARBALL = "/home/mayj/_bundle.tgz"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="cu04")
    ap.add_argument("--dir", default="/tmp/qce/gjf")
    ap.add_argument("--out", default="out_bundle")
    ap.add_argument("--patterns", nargs="+",
                    default=["*.CPprop.txt", "*.log", "*.mwf.clean.txt"])
    ap.add_argument("--keep-remote", action="store_true")
    a = ap.parse_args(argv[1:])

    pats = " ".join(a.patterns)
    client = rsh.connect()
    try:
        rc, out = rsh.run(
            client,
            f"ssh -o BatchMode=yes {a.node} {rsh.shell_quote('cd ' + a.dir + ' && tar czf ' + TARBALL + ' ' + pats + ' 2>/dev/null; ls -l ' + TARBALL + '; tar tzf ' + TARBALL + ' | wc -l')}")
        print(out.strip())
        if rc != 0:
            print("打包失败", file=sys.stderr)
            return 1

        os.makedirs(a.out, exist_ok=True)
        tgz = os.path.join(a.out, "_bundle.tgz")
        sftp = client.open_sftp()
        try:
            sftp.get(TARBALL, tgz)
        finally:
            sftp.close()
        n = os.path.getsize(tgz)
        print(f"收到 {n / 1e6:.2f} MB -> {tgz}")

        with tarfile.open(tgz) as t:
            names = t.getnames()
            t.extractall(a.out, filter="data")
        print(f"解包到 {a.out}：{len(names)} 个文件")

        if not a.keep_remote:
            rsh.run(client, f"rm -f {TARBALL}")
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
