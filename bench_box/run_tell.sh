#!/usr/bin/env bash
# run_tell.sh LABEL LOG CMD...: run CMD into LOG, append "LABEL rc=N" to bench_box/status.log, exit with CMD's code
label=$1; log=$2; shift 2
"$@" > "$log" 2>&1
rc=$?
grep -qE "Traceback|Out of memory|RESOURCE_EXHAUSTED" "$log" && [ $rc -eq 0 ] && rc=97
printf '%s %s rc=%s %s\n' "$(date -u +%FT%TZ)" "$label" "$rc" "$(tail -1 "$log" | cut -c1-160)" >> /work/weald/bench_box/status.log
exit $rc
