#!/usr/bin/env bash
# TEMPORARY: prints one MEMSAMPLE line every few seconds while the given PID is alive. Remove before merge.

parent="${1:?usage: mem_sampler.sh <pid> [interval seconds]}"
interval="${2:-10}"
cg=/sys/fs/cgroup

read_cg() {
  if [[ -r "$cg/$1" ]]; then
    head -n1 "$cg/$1"
  fi
}

while kill -0 "$parent" 2>/dev/null; do
  mem=$(awk '$1 == "MemTotal:" { t = $2 } $1 == "MemAvailable:" { a = $2 } $1 == "SwapTotal:" { st = $2 } $1 == "SwapFree:" { sf = $2 }
    END { printf "total_kb=%d avail_kb=%d swap_used_kb=%d", t, a, st - sf }' /proc/meminfo)
  procs=$(ps -eo rss=,comm= 2>/dev/null | awk '{ sum += $1; n[$2]++; if ($1 > max) { max = $1; who = $2 } }
    END { printf "rss_sum_kb=%d rss_max_kb=%d rss_max_comm=%s cc1plus=%d cicc=%d cudafe=%d ptxas=%d", sum, max, who, n["cc1plus"], n["cicc"], n["cudafe++"], n["ptxas"] }')
  oom=""
  if [[ -r "$cg/memory.events" ]]; then
    oom=$(awk '$1 == "oom_kill" { print $2 }' "$cg/memory.events")
  fi
  echo "MEMSAMPLE t=$(date +%s) $mem $procs cg_cur=$(read_cg memory.current) cg_peak=$(read_cg memory.peak) cg_max=$(read_cg memory.max) oom_kill=$oom"
  sleep "$interval"
done
