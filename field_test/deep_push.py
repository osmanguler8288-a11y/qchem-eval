#!/usr/bin/env python
"""把加强搜索的三个脚本 + 缺的 gjf 推到 cu04:/tmp/qce/gjf。

这条链路有两个坑，都在 rsh.py 的注释里记过，这里只是照它办：

  · **sftp 不可用。** 两跳链路上 sftp 子系统恒返回 ENOENT，连 /tmp 都打不开，
    所以只能用 exec_command 的标准输入当管道（`cat > 文件`）。
  · **文件必须先落到 mu01。** 本机只能直连 mu01；mu01 → cu04 是免密，
    所以路径是 本机 --stdin--> mu01:/tmp/qce_deep_stage --stdin--> cu04:/tmp/qce/gjf。
    想在本机直接对 cu04 做 `cat >` 是不行的，中间没有通道。

推完顺手 checksum 对一遍：这批文件里有 shell 脚本，一个字节错了就是
`bash: syntax error`，而在 9 小时批量的第 3 小时才发现这件事代价太大。

    export QCE_SSH_PASSWORD='...'
    python deep_push.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rsh import connect, put_stream, shell_quote   # noqa: E402

STAGE = "/tmp/qce_deep_stage"      # mu01 上的中转目录
WORK = "/tmp/qce/gjf"              # cu04 上的工作目录

FILES = [
    ("gauss/run_qtaim_deep.sh", "run_qtaim_deep.sh", True),
    ("gauss/qtaim_deep_batch.sh", "qtaim_deep_batch.sh", True),
    ("gauss/deep_targets.txt", "deep_targets.txt", False),
    # 预检发现这两个在 cu04 上不存在（本地文件名小写、清单里写成了大写，
    # 修清单时才发现真正原因是文件压根没推过）
    ("gauss/barqiv_orig.gjf", "barqiv_orig.gjf", False),
    ("gauss/barqiv_mlip.gjf", "barqiv_mlip.gjf", False),
]


def main():
    if not os.environ.get("QCE_SSH_PASSWORD"):
        raise SystemExit("未设置 QCE_SSH_PASSWORD")

    client = connect()
    try:
        # ---- 1. 建目录
        for d in (STAGE,):
            _, out, _ = client.exec_command(f"mkdir -p {shell_quote(d)}", timeout=60)
            out.channel.recv_exit_status()
        mu01 = lambda c, timeout=300: _run(client, c, timeout)   # noqa: E731

        rc, o, e = mu01(f"ssh -o BatchMode=yes cu04 'mkdir -p {WORK}'")
        if rc != 0:
            raise SystemExit(f"cu04 建目录失败：{e[:300]}")

        # ---- 2. 逐个推
        print(f"推 {len(FILES)} 个文件 -> cu04:{WORK}")
        for local_rel, remote_name, is_exe in FILES:
            local = os.path.join(HERE, local_rel)
            if not os.path.exists(local):
                raise SystemExit(f"本地缺文件：{local_rel}")
            stage_path = os.path.join(STAGE, remote_name)
            n = put_stream(client, local, stage_path)
            # mu01 -> cu04：在 mu01 上执行，重定向从 stage 读
            cmd = (f"ssh -o BatchMode=yes cu04 "
                   f"'cat > {WORK}/{remote_name}' < {shell_quote(stage_path)}")
            rc, o, e = mu01(cmd, timeout=600)
            if rc != 0:
                raise SystemExit(f"转到 cu04 失败 {remote_name}：{e[:300]}")
            flag = ""
            if is_exe:
                rc, o, e = mu01(f"ssh -o BatchMode=yes cu04 "
                                f"'chmod +x {WORK}/{remote_name}'")
                flag = " (chmod +x)" if rc == 0 else " (chmod 失败!)"
            print(f"  ✓ {remote_name:<26}{n:>7} B{flag}")

        # ---- 3. checksum 对账
        # 本地算一份、远端算一份，逐个比。不清 /tmp/qce_deep_stage，
        # 万一下次要重推还能省一次本机上传。
        print("\n校验：")
        import hashlib
        bad = 0
        for local_rel, remote_name, _ in FILES:
            local = os.path.join(HERE, local_rel)
            h_local = hashlib.md5(open(local, "rb").read()).hexdigest()
            rc, o, e = mu01(f"ssh -o BatchMode=yes cu04 "
                            f"'md5sum {WORK}/{remote_name}'")
            h_remote = o.split()[0] if o.strip() else "?"
            ok = (h_local == h_remote)
            bad += 0 if ok else 1
            print(f"  {'✓' if ok else '✗'} {remote_name:<26}"
                  f"{h_local[:10]} vs {h_remote[:10]}")

        # ---- 4. 顺手报一下能不能立刻开跑
        rc, o, e = mu01(f"ssh -o BatchMode=yes cu04 "
                        f"'ls -1 {WORK}/*.fchk 2>/dev/null | wc -l'")
        print(f"\ncu04 上现成 fchk：{o.strip()} 个（有 fchk 的体系跳过单点，直接搜）")
        if bad:
            print(f"!! {bad} 个文件校验不一致，先别开跑", file=sys.stderr)
            return 1
        print("✓ 全部一致，可以开跑")
        return 0
    finally:
        client.close()
        j = getattr(client, "_jump", None)
        if j is not None:
            j.close()


def _run(client, cmd, timeout=300.0):
    _, out, err = client.exec_command(cmd, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    rc = out.channel.recv_exit_status()
    e = err.read().decode("utf-8", "replace")
    return rc, o, e


if __name__ == "__main__":
    sys.exit(main())
