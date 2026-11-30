#!/usr/bin/env python3
"""从 mu01 用 `cat` 下载文件（sftp 在两跳链路上不可用）。

用法：
    python qce_get.py /home/mayj/a.txt local_a.txt
"""
import os
import sys

from rsh import connect, shell_quote


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    remote, local = argv[1], argv[2]
    client = connect()
    try:
        _, out, err = client.exec_command(f"cat {shell_quote(remote)}", timeout=600)
        data = out.read()
        rc = out.channel.recv_exit_status()
        e = err.read().decode("utf-8", "replace")
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()
    if rc != 0:
        raise SystemExit(f"rc={rc}: {e[:300]}")
    with open(local, "wb") as f:
        f.write(data)
    os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
    print(f"downloaded {len(data)} bytes -> {local}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
