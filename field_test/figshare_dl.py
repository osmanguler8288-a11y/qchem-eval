#!/usr/bin/env python3
"""figshare 分片下载器。

实测出来的通道组合（必须照做，否则不通）：
  · 取签名 URL  必须直连（trust_env=False），走本地 HTTP 代理会撞 AWS WAF 的
                x-amzn-waf-action: challenge，返回 403。
  · 下载文件体  必须走本地 HTTP 代理 127.0.0.1:62374；直连反而 403。
  · 签名 URL 里 X-Amz-Expires 只有 10 秒，所以每个分片都要现取签名，
    且中途断了要重取。

用法：
    python figshare_dl.py <file_id> <out_path> [threads]
"""

from __future__ import annotations

import os
import sys
import threading
import time

import requests
import urllib3

urllib3.disable_warnings()

PROXY = os.environ.get("QCE_LOCAL_PROXY", "http://127.0.0.1:62374")
RESOLVE = "https://ndownloader.figshare.com/files/%s"


def fresh_session(use_proxy: bool) -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # 不读环境变量，完全由下面显式指定
    if use_proxy:
        s.proxies = {"http": PROXY, "https": PROXY}
    else:
        s.proxies = {"http": None, "https": None}
    return s


def signed_url(fid: str, tries: int = 5) -> str:
    """取 Cloudflare R2 预签名地址（走直连）。"""
    last = ""
    for _ in range(tries):
        try:
            s = fresh_session(use_proxy=False)
            r = s.get(RESOLVE % fid, allow_redirects=False, timeout=30, verify=False)
            loc = r.headers.get("Location")
            if loc:
                return loc
            last = f"status={r.status_code} waf={r.headers.get('x-amzn-waf-action')}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.5)
    raise RuntimeError(f"拿不到签名 URL: {last}")


def total_size(fid: str) -> int:
    url = signed_url(fid)
    s = fresh_session(use_proxy=True)
    r = s.get(url, headers={"Range": "bytes=0-0"}, timeout=60, verify=False)
    cr = r.headers.get("Content-Range", "")
    if "/" in cr:
        return int(cr.rsplit("/", 1)[-1])
    cl = r.headers.get("Content-Length")
    if cl and r.status_code == 200:
        return int(cl)
    raise RuntimeError(f"拿不到文件大小: status={r.status_code} hdr={dict(r.headers)}")


class Downloader:
    def __init__(self, fid: str, path: str, threads: int, size: int):
        self.fid = fid
        self.path = path
        self.threads = threads
        self.size = size
        self.done = 0
        self.lock = threading.Lock()
        self.err: list[str] = []

    def fetch_range(self, start: int, end: int) -> None:
        """下载 [start, end] 闭区间并写入文件对应位置。"""
        s = fresh_session(use_proxy=True)
        pos = start
        stall = 0
        while pos <= end:
            try:
                url = signed_url(self.fid)
                hdr = {"Range": f"bytes={pos}-{end}"}
                r = s.get(url, headers=hdr, stream=True, timeout=(30, 90), verify=False)
                if r.status_code not in (200, 206):
                    stall += 1
                    if stall > 30:
                        raise RuntimeError(f"连续失败 status={r.status_code}")
                    time.sleep(2)
                    continue
                with open(self.path, "r+b") as f:
                    f.seek(pos)
                    for chunk in r.iter_content(1 << 20):
                        if not chunk:
                            break
                        f.write(chunk)
                        pos += len(chunk)
                        with self.lock:
                            self.done += len(chunk)
                        if pos > end:
                            break
                stall = 0
            except Exception as e:
                stall += 1
                if stall > 30:
                    raise RuntimeError(f"{type(e).__name__}: {e}")
                time.sleep(2)
        if pos <= end:
            raise RuntimeError(f"分片未下完: 期望到 {end} 实际 {pos}")

    def run(self) -> None:
        # 预分配，保证多线程写同一文件时偏移正确
        with open(self.path, "wb") as f:
            f.truncate(self.size)

        step = self.size // self.threads + 1
        jobs = []
        for i in range(self.threads):
            a = i * step
            b = min(a + step - 1, self.size - 1)
            if a > b:
                break
            jobs.append((a, b))

        ts = []
        for a, b in jobs:
            t = threading.Thread(target=self._guard, args=(a, b), daemon=True)
            t.start()
            ts.append(t)

        t0 = time.time()
        while any(t.is_alive() for t in ts):
            time.sleep(3)
            el = time.time() - t0
            with self.lock:
                d = self.done
            pct = 100.0 * d / self.size
            sp = d / el if el > 0 else 0
            eta = (self.size - d) / sp if sp > 0 else 0
            sys.stdout.write(
                f"\r  {d/1e9:6.2f}/{self.size/1e9:.2f} GB  {pct:5.1f}%  "
                f"{sp/1e6:5.2f} MB/s  ETA {eta/60:5.1f} min   "
            )
            sys.stdout.flush()
        print()
        if self.err:
            raise RuntimeError("; ".join(self.err))

    def _guard(self, a: int, b: int) -> None:
        try:
            self.fetch_range(a, b)
        except Exception as e:
            with self.lock:
                self.err.append(f"[{a}-{b}] {type(e).__name__}: {e}")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    fid, out = argv[1], argv[2]
    threads = int(argv[3]) if len(argv) > 3 else 8

    size = total_size(fid)
    print(f"file_id={fid}  size={size/1e9:.3f} GB  threads={threads}  -> {out}")
    t0 = time.time()
    Downloader(fid, out, threads, size).run()
    el = time.time() - t0
    real = os.path.getsize(out)
    print(f"完成 {real/1e9:.3f} GB，耗时 {el/60:.1f} 分钟，"
          f"均速 {real/el/1e6:.2f} MB/s")
    return 0 if real == size else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
