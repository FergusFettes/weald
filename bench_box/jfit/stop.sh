#!/usr/bin/env bash
# stop the joint fit: its driver and the bench runs it started, by pid from each cmdline
for p in $(pgrep -f weald-jfit-); do
  c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *jfit.py*|*bench_box/*) kill $p 2>/dev/null && echo "kill $p";; esac
done | wc -l
echo "threads $(cat /sys/fs/cgroup/pids.current) of $(cat /sys/fs/cgroup/pids.max)"
