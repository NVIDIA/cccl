#!/usr/bin/env bash

# TEMPORARY (nvcc parallelism experiment): samples CPU and memory counters while a build runs.
#
#   par_sampler.sh --start <log file> [interval seconds]
#   par_sampler.sh --stop  <log file>     # stops the sampler, prints a PARSUMMARY line and the samples
#
# The sampler stops the build when it no longer fits in memory: swap use grows by PAR_ABORT_SWAP_KB (default 8 GiB)
# or available memory falls to PAR_ABORT_AVAIL_KB (default 1 GiB) in two samples in a row.

pid_file="/tmp/.par_sampler.pid"
mode="${1:?usage: par_sampler.sh --start|--stop <log file> [interval]}"
log="${2:?log file required}"
interval="${3:-5}"
cg=/sys/fs/cgroup
abort_swap_kb="${PAR_ABORT_SWAP_KB:-8388608}"
abort_avail_kb="${PAR_ABORT_AVAIL_KB:-1048576}"

machine() {
  local model threads cores sockets
  model=$(awk -F: '/^model name/ { gsub(/^[ \t]+/, "", $2); print $2; exit }' /proc/cpuinfo)
  threads=$(lscpu 2> /dev/null | awk -F: '/^Thread\(s\) per core/ { gsub(/[ \t]/, "", $2); print $2 }')
  cores=$(lscpu 2> /dev/null | awk -F: '/^Core\(s\) per socket/ { gsub(/[ \t]/, "", $2); print $2 }')
  sockets=$(lscpu 2> /dev/null | awk -F: '/^Socket\(s\)/ { gsub(/[ \t]/, "", $2); print $2 }')
  echo "PARMACHINE model='${model}' sockets=${sockets} cores_per_socket=${cores} threads_per_core=${threads} nproc=$(nproc --all) $(awk '$1 == "MemTotal:" { printf "mem_total_kb=%d ", $2 } $1 == "SwapTotal:" { printf "swap_total_kb=%d", $2 }' /proc/meminfo) kernel=$(uname -r)"
}

sample() {
  local stat mem procs psi oom cur peak
  stat=$(awk '
    $1 == "cpu" { printf "busy=%d total=%d iowait=%d steal=%d", $2 + $3 + $4 + $7 + $8 + $9, $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9, $6, $9 }
    $1 == "procs_running" { printf " run=%s", $2 }' /proc/stat)
  mem=$(awk '$1 == "MemTotal:" { t = $2 } $1 == "MemAvailable:" { a = $2 } $1 == "SwapTotal:" { st = $2 } $1 == "SwapFree:" { sf = $2 }
    END { printf "total_kb=%d avail_kb=%d swap_kb=%d", t, a, st - sf }' /proc/meminfo)
  procs=$(ps -eo rss=,comm= 2> /dev/null | awk '
    { n[$2]++; r[$2] += $1 }
    END {
      printf "nvcc=%d cicc=%d cudafe=%d ptxas=%d cc1plus=%d ninja=%d sccache=%d", n["nvcc"], n["cicc"], n["cudafe++"], n["ptxas"], n["cc1plus"], n["ninja"], n["sccache"]
      printf " cicc_rss_kb=%d cc1plus_rss_kb=%d", r["cicc"], r["cc1plus"]
    }')
  psi=""
  for res in cpu memory io; do
    if [[ -r "/proc/pressure/$res" ]]; then
      psi+=" psi_${res}_us=$(awk '$1 == "some" { split($NF, kv, "="); print kv[2] }' "/proc/pressure/$res")"
    fi
  done
  oom=""
  if [[ -r "$cg/memory.events" ]]; then
    oom=$(awk '$1 == "oom_kill" { print $2 }' "$cg/memory.events")
  fi
  cur=""
  peak=""
  [[ -r "$cg/memory.current" ]] && cur=$(head -n1 "$cg/memory.current")
  [[ -r "$cg/memory.peak" ]] && peak=$(head -n1 "$cg/memory.peak")
  echo "PARSAMPLE t=$(date +%s) $stat load=$(cut -d' ' -f1 /proc/loadavg) $mem cg_cur=$cur cg_peak=$peak oom_kill=$oom $procs$psi"
}

field() {
  # field <name> <sample line>
  sed -n "s/.* $1=\([0-9]*\).*/\1/p" <<< "$2"
}

case "$mode" in
--start)
  machine > "$log"
  (
    swap0=""
    over=0
    while true; do
      line=$(sample)
      echo "$line" >> "$log"
      swap=$(field swap_kb "$line")
      avail=$(field avail_kb "$line")
      [[ -z "$swap0" ]] && swap0="$swap"
      if [[ -n "$swap" && -n "$avail" ]] && ((swap - swap0 >= abort_swap_kb || avail <= abort_avail_kb)); then
        over=$((over + 1))
      else
        over=0
      fi
      if ((over == 2)); then
        echo "PARABORT t=$(date +%s) does_not_fit swap_growth_kb=$((swap - swap0)) avail_kb=${avail}" >> "$log"
        if [[ -z "${PAR_ABORT_DRYRUN:-}" ]]; then
          pkill -TERM -x ninja
          # ninja does not signal a step in its console pool, which is how the libcudacxx build runs lit.
          pkill -TERM -x lit
          sleep 30
          for name in cicc nvcc ptxas 'cudafe[+][+]' cc1plus; do
            pkill -KILL -x "$name"
          done
        fi
      fi
      sleep "$interval"
    done
  ) > /dev/null 2>&1 &
  echo $! > "$pid_file"
  ;;
--stop)
  if [[ -r "$pid_file" ]]; then
    kill "$(cat "$pid_file")" 2> /dev/null || :
  fi
  sample >> "$log"
  grep '^PARMACHINE' "$log" || :
  grep '^PARABORT' "$log" || :
  awk -v ncpu="$(nproc --all)" '
    /^PARABORT/ { aborted = 1 }
    !/^PARSAMPLE/ { next }
    {
      for (k = 1; k <= NF; k++) { split($k, kv, "="); v[kv[1]] = kv[2] }
      n++
      if (n == 1) { t0 = v["t"]; b0 = v["busy"]; tot0 = v["total"]; io0 = v["iowait"]; st0 = v["steal"]; swap0 = v["swap_kb"] }
      used = v["total_kb"] - v["avail_kb"]
      if (used > peak_used) peak_used = used
      if (v["swap_kb"] - swap0 > peak_swap) peak_swap = v["swap_kb"] - swap0
      if (v["cicc"] > max_cicc) max_cicc = v["cicc"]
      if (v["nvcc"] > max_nvcc) max_nvcc = v["nvcc"]
      if (v["cc1plus"] > max_cc1) max_cc1 = v["cc1plus"]
      if (v["load"] > max_load) max_load = v["load"]
      if (v["cicc_rss_kb"] > max_cicc_rss) max_cicc_rss = v["cicc_rss_kb"]
      if (n > 1 && v["total"] > ptot) {
        util = (v["busy"] - pbusy) / (v["total"] - ptot)
        if (util < 0.5) low50++
        if (util < 0.9) low90++
      }
      pbusy = v["busy"]; ptot = v["total"]
    }
    END {
      span = (ptot > tot0) ? ptot - tot0 : 1
      printf "PARSUMMARY seconds=%d samples=%d ncpu=%d avg_busy_cpus=%.1f samples_below_90pct=%d samples_below_50pct=%d iowait_pct=%.1f steal_pct=%.1f", v["t"] - t0, n, ncpu, (pbusy - b0) / span * ncpu, low90, low50, (v["iowait"] - io0) / span * 100, (v["steal"] - st0) / span * 100
      printf " peak_used_gib=%.1f total_gib=%.1f peak_swap_growth_gib=%.1f max_load=%.0f max_nvcc=%d max_cicc=%d max_cc1plus=%d max_cicc_rss_gib=%.1f oom_kill=%s aborted=%d\n", peak_used / 1048576, v["total_kb"] / 1048576, peak_swap / 1048576, max_load, max_nvcc, max_cicc, max_cc1, max_cicc_rss / 1048576, v["oom_kill"], aborted
    }' "$log"
  echo "::group::PARSAMPLE lines"
  cat "$log"
  echo "::endgroup::"
  ;;
*)
  echo "usage: par_sampler.sh --start|--stop <log file> [interval]" >&2
  exit 1
  ;;
esac
