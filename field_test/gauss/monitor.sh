#!/bin/bash
# 每 5 分钟记一次每个作业的 SCF 圈数 / 是否出 SCF Done / 是否 Normal termination。
# 为什么不在本地轮询：这一链是「本机 -> mu01 -> cu04」，每查一次都要重新握手，
# 查密了既慢又容易被第一跳限流（connnect 直接回 WinError 10060）。
# 在 cu04 上自己跑循环、把结果落成文件，本地只要 cat 就行。
cd /tmp/qce/gjf || exit 1
for i in $(seq 1 288); do
  echo "== $(date +%H:%M:%S)"
  while read -r f; do
    [ -n "$f" ] || continue
    [ -s "$f.log" ] || { echo "$f - - -"; continue; }
    cyc=$(grep -cE '^ Cycle' "$f.log")
    done_=$(grep -c 'SCF Done' "$f.log")
    norm=$(grep -c 'Normal termination' "$f.log")
    cp=$( [ -s "$f.CPprop.txt" ] && echo 1 || echo 0 )
    echo "$f $cyc $done_ $norm $cp"
  done < list_todo.txt
  sleep 300
done
