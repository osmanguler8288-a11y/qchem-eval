#!/usr/bin/env python3
"""断点续传上传：cat >> 追加，断了重连接着传。

为什么不用 sftp：这台机器的两跳链路上 sftp 子系统的 CMD_OPEN 恒返回
ENOENT，连 /tmp 都打不开。为什么不用一次性 cat >：链路会在中途 EOFError，
24 分钟白传。所以改成「先查远端已有字节数，再从该偏移追加」，断线自动重连。

用法：
    python put_resume.py <local> <remote>
"""

from __future__ import annotations

import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rsh import connect, run, shell_quote  # noqa: E402


def remote_size(client, path: str) -> int:
    rc, txt = run(client, f"stat -c %s {shell_quote(path)} 2>/dev/null || echo 0")
    try:
        return int(txt.strip().splitlines()[-1])
    except Exception:
        return 0


def remote_md5(client, path: str) -> str:
    rc, txt = run(client, f"md5sum {shell_quote(path)} 2>/dev/null")
    parts = txt.strip().split()
    return parts[0] if parts else ""


def local_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    local, remote = argv[1], argv[2]
    total = os.path.getsize(local)
    want = local_md5(local)
    print(f"local {total} bytes md5={want}")

    client = connect()
    try:
        got = remote_size(client, remote)
        print(f"remote has {got} bytes")
        if got == total and remote_md5(client, remote) == want:
            print("already complete")
            return 0
        if got > total:
            print("remote larger than local, truncating")
            run(client, f": > {shell_quote(remote)}")
            got = 0

        stall = 0
        while got < total:
            try:
                with open(local, "rb") as f:
                    f.seek(got)
                    stdin, out, err = client.exec_command(
                        f"cat >> {shell_quote(remote)}", timeout=7200)
                    sent = 0
                    while True:
                        b = f.read(1 << 20)
                        if not b:
                            break
                        stdin.write(b)
                        stdin.flush()
                        sent += len(b)
                    stdin.channel.shutdown_write()
                    rc = out.channel.recv_exit_status()
                    msg = err.read().decode("utf-8", "replace")
                    if rc != 0:
                        raise RuntimeError(f"rc={rc} {msg[:200]}")
                new = remote_size(client, remote)
                print(f"  pushed {sent} bytes -> remote {new}/{total} "
                      f"({100.0*new/total:.1f}%)")
                if new <= got:
                    raise RuntimeError(f"no progress: {got} -> {new}")
                got = new
                stall = 0
            except Exception as e:
                print(f"  interrupted: {type(e).__name__}: {e}")
                stall += 1
                if stall > 12:
                    print("重试次数过多，放弃")
                    return 1
                try:
                    client.close()
                except Exception:
                    pass
                time.sleep(3)
                client = connect()
                got = remote_size(client, remote)
                print(f"  reconnected, remote now {got} bytes")

        final = remote_md5(client, remote)
        ok = final == want
        print(f"final md5 remote={final} local={want} -> {'OK' if ok else 'MISMATCH'}")
        return 0 if ok else 3
    finally:
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))
