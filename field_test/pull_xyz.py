#!/usr/bin/env python3
"""把远端 xyz 拉到本地（走 `cat`，不用 sftp）。

为什么不用 sftp：这条两跳链路上 sftp 子系统不可用（CMD_OPEN 恒 ENOENT，
连 /tmp 都打不开）。所以只能 `cat` 出来再在本地重组，用 ASCII 哨兵分隔。

用法：
    python pull_xyz.py out_dir /nfs-cu07-1/mqh/tmqm_plus/pool_ti/HIXYES.xyz ...
    python pull_xyz.py out_dir --list files.txt
"""

from __future__ import annotations

import os
import sys

import rsh

SENT = "@@@FILE@@@"


def pull(paths: list[str], outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    client = rsh.connect()
    got = []
    try:
        # 一次 cat 多个文件，比逐个建连快一个数量级
        for i in range(0, len(paths), 12):
            chunk = paths[i:i + 12]
            cmd = "; ".join(
                f"echo '{SENT} {p}'; cat {rsh.shell_quote(p)} 2>&1" for p in chunk)
            rc, txt = rsh.run(client, cmd)
            cur, buf = None, []
            for ln in txt.splitlines(keepends=True):
                if ln.startswith(SENT + " "):
                    if cur:
                        got.append(_write(outdir, cur, buf))
                    cur, buf = ln[len(SENT) + 1:].strip(), []
                else:
                    buf.append(ln)
            if cur:
                got.append(_write(outdir, cur, buf))
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()
    return [g for g in got if g]


def _write(outdir: str, remote: str, lines: list[str]) -> str | None:
    body = "".join(lines)
    name = os.path.basename(remote)
    if not body.strip() or "No such file" in body[:120]:
        print(f"  MISS {remote}")
        return None
    dst = os.path.join(outdir, name)
    with open(dst, "w", newline="\n") as f:
        f.write(body if body.endswith("\n") else body + "\n")
    print(f"  {name:<24s} {len(body.splitlines()):>4d} lines")
    return dst


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    outdir = argv[1]
    if argv[2] == "--list":
        paths = [ln.strip() for ln in open(argv[3]) if ln.strip()]
    else:
        paths = argv[2:]
    n = len(pull(paths, outdir))
    print(f"\n{n}/{len(paths)} 个文件 -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
