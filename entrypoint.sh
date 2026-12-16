#!/usr/bin/env bash
set -euo pipefail

# Required for HF sync:
#   HF_REPO     e.g. ABasha154/qsarify-camber-l4-pilot-20261202
#   HF_TOKEN    Hugging Face token with write access to HF_REPO
# Optional:
#   HF_SUBDIR         subdirectory in HF dataset (default: runs/salad)
#   TPR_PATH          path to .tpr inside HF_REPO (default: ${HF_SUBDIR}/${DEFFNM}.tpr)
#   DEFFNM            GROMACS file prefix (default: md)
#   NTOMP             OpenMP threads (default: nproc, capped at 16)
#   CPT_MIN           checkpoint interval in minutes (default: 5)
#   SYNC_MIN          background HF upload interval in minutes (default: 15)
#   BENCH_STEPS       if set (e.g. 25000), runs a quick benchmark (-noconfout) and stops
#   EXTRA_GMX_FLAGS   default: "-nb gpu -pme gpu -bonded gpu"
#   DISCORD_WEBHOOK   optional Discord webhook URL for status & ns/day alerts
#   SALAD_API_KEY     optional Salad API key used to stop this container group
#   SALAD_ORG         Salad organization (fallback: SALAD_ORGANIZATION_NAME)
#   SALAD_PROJECT     Salad project (fallback: SALAD_PROJECT_NAME)
#   SALAD_GROUP       Salad container group (fallback: SALAD_CONTAINER_GROUP_NAME)

export HF_REPO=${HF_REPO:-}
export HF_TOKEN=${HF_TOKEN:-}
export HF_SUBDIR=${HF_SUBDIR:-runs/salad}
export DEFFNM=${DEFFNM:-md}
export TPR_PATH=${TPR_PATH:-${HF_SUBDIR}/${DEFFNM}.tpr}
export CPT_MIN=${CPT_MIN:-5}
export SYNC_MIN=${SYNC_MIN:-15}
export BENCH_STEPS=${BENCH_STEPS:-}
export EXTRA_GMX_FLAGS=${EXTRA_GMX_FLAGS:--nb gpu -pme gpu -bonded gpu}
export DISCORD_WEBHOOK=${DISCORD_WEBHOOK:-}
export SALAD_ORG=${SALAD_ORG:-${SALAD_ORGANIZATION_NAME:-saladiddw}}
export SALAD_PROJECT=${SALAD_PROJECT:-${SALAD_PROJECT_NAME:-default}}
export SALAD_GROUP=${SALAD_GROUP:-${SALAD_CONTAINER_GROUP_NAME:-}}

CORES=$(nproc)
if [ -n "${NTOMP:-}" ]; then
  THREADS="$NTOMP"
else
  THREADS=$(( CORES > 16 ? 16 : CORES ))
fi

GPU_NAME=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo "unknown GPU")
CPU_NAME=$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null | xargs || echo "unknown CPU")
NODE_ID=${SALAD_MACHINE_ID:-${CONTAINER_ID:-$(hostname)}}

notify() {
  local event="$1" title="$2" description="$3" mode="${4:-Production}" perf="${5:-pending}" progress="${6:-pending}" self_stop="${7:-pending}"
  echo "[$(date '+%F %T')] $title - $description"
  if [ -n "$DISCORD_WEBHOOK" ]; then
    NOTIFY_EVENT="$event" NOTIFY_TITLE="$title" NOTIFY_DESCRIPTION="$description" NOTIFY_MODE="$mode" \
      NOTIFY_PERFORMANCE="$perf" NOTIFY_PROGRESS="$progress" NOTIFY_SELF_STOP="$self_stop" \
      GPU_NAME="$GPU_NAME" CPU_NAME="$CPU_NAME" THREADS="$THREADS" NODE_ID="$NODE_ID" \
      python3 /usr/local/bin/discord_notify.py || true
  fi
}

salad_self_stop() {
  local result="not configured"
  if [ -n "${SALAD_API_KEY:-}" ] && [ -n "$SALAD_ORG" ] && [ -n "$SALAD_PROJECT" ] && [ -n "$SALAD_GROUP" ]; then
    local url="https://api.salad.com/api/public/organizations/${SALAD_ORG}/projects/${SALAD_PROJECT}/containers/${SALAD_GROUP}/stop"
    local attempt response status
    for attempt in 1 2 3; do
      response=$(curl -sS -w '\n%{http_code}' --max-time 30 -X POST "$url" -H "Salad-Api-Key: $SALAD_API_KEY" -H 'Content-Type: application/json' -d '{}' 2>/dev/null || true)
      status="${response##*$'\n'}"
      if [[ "$status" =~ ^2[0-9][0-9]$ || "$status" == "409" ]]; then
        result="requested (HTTP $status)"
        break
      fi
      [ "$attempt" -lt 3 ] && sleep 5
      result="failed (HTTP ${status:-unknown})"
    done
  fi
  printf '%s' "$result"
}

echo "=== GROMACS MD WORKER ==="
echo "Node: $NODE_ID | GPU: $GPU_NAME | CPU: $CPU_NAME (${CORES} cores, using -ntomp ${THREADS})"
gmx --version | head -n 12

if [ -z "$HF_REPO" ] || [ -z "$HF_TOKEN" ]; then
  echo "ERROR: HF_REPO and HF_TOKEN environment variables are required."
  echo "Sleeping 3600s so container does not crash-loop."
  sleep 3600
  exit 1
fi

mkdir -p /work/run
cd /work/run

# 1. Sync input TPR and any existing checkpoint/completion marker from HF
python3 - <<'PY'
import os
from huggingface_hub import HfApi, hf_hub_download

repo = os.environ["HF_REPO"]
token = os.environ["HF_TOKEN"]
subdir = os.environ.get("HF_SUBDIR", "runs/salad").strip("/")
deffnm = os.environ.get("DEFFNM", "md")
tpr_path = os.environ.get("TPR_PATH", f"{subdir}/{deffnm}.tpr").strip("/")
bench = bool(os.environ.get("BENCH_STEPS", "").strip())

api = HfApi(token=token)
files = set(api.list_repo_files(repo_id=repo, repo_type="dataset"))

if not bench and f"{subdir}/{deffnm}.gro" in files:
    open("ALREADY_DONE", "w").write("1")
    print(f"Found {subdir}/{deffnm}.gro in HF dataset -> job already complete.")
else:
    if tpr_path not in files:
        raise SystemExit(f"ERROR: TPR_PATH '{tpr_path}' not found in dataset '{repo}'")
    local_tpr = hf_hub_download(repo_id=repo, repo_type="dataset", filename=tpr_path, token=token, local_dir="/work/dl")
    os.replace(local_tpr, f"/work/run/{deffnm}.tpr")
    print(f"Downloaded TPR -> /work/run/{deffnm}.tpr")
    if not bench:
        remote_cpt = f"{subdir}/{deffnm}.cpt"
        if remote_cpt in files:
            p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=remote_cpt, token=token, local_dir="/work/dl")
            os.replace(p, f"/work/run/{deffnm}.cpt")
            print(f"Restored {remote_cpt}")
PY

if [ -f ALREADY_DONE ]; then
  notify complete "✅ GROMACS MD Already Complete" "The existing result was found on Hugging Face." "Already complete" "already uploaded" "complete" "pending"
  STOP_RESULT=$(salad_self_stop)
  notify "$([[ "$STOP_RESULT" == requested* ]] && echo complete || echo error)" "${STOP_RESULT/requested/🛑 Self-Stop requested}" "SaladCloud self-stop result for an already completed job." "Already complete" "already uploaded" "complete" "$STOP_RESULT"
  exit 0
fi

upload_files() {
  # Keep stable artifact names even when -noappend creates md.partNNNN.*.
  for ext in log edr xtc gro; do
    if [ ! -s "${DEFFNM}.${ext}" ]; then
      latest=$(ls -1t "${DEFFNM}.part"*."${ext}" 2>/dev/null | head -1 || true)
      [ -n "$latest" ] && cp -f "$latest" "${DEFFNM}.${ext}"
    fi
  done
  python3 - <<'PY'
import os, glob
from huggingface_hub import HfApi, CommitOperationAdd

repo = os.environ["HF_REPO"]
token = os.environ["HF_TOKEN"]
subdir = os.environ.get("HF_SUBDIR", "runs/salad").strip("/")
deffnm = os.environ.get("DEFFNM", "md")
api = HfApi(token=token)

patterns = [
    f"{deffnm}.cpt",
    f"{deffnm}.gro",
    f"{deffnm}.log",
    f"{deffnm}.edr",
    f"{deffnm}.xtc",
    f"{deffnm}.part*.log",
    f"{deffnm}.part*.edr",
    f"{deffnm}.part*.xtc",
    f"{deffnm}.part*.gro",
]
seen = set()
ops = []
for pat in patterns:
    for fn in sorted(glob.glob(pat)):
        if fn not in seen and os.path.isfile(fn) and os.path.getsize(fn) > 0:
            seen.add(fn)
            ops.append(CommitOperationAdd(path_in_repo=f"{subdir}/{fn}", path_or_fileobj=fn))

if ops:
    try:
        api.create_commit(
            repo_id=repo,
            repo_type="dataset",
            operations=ops,
            commit_message=f"Sync {subdir}/{deffnm} ({len(ops)} files)",
        )
        print(f"Uploaded {len(ops)} files in 1 commit -> {subdir}/: {sorted(seen)}")
    except Exception as e:
        print(f"Batch upload failed: {e}")
PY
}

# 2. Quick benchmark mode
if [ -n "$BENCH_STEPS" ]; then
  notify start "🧪 GROMACS Benchmark Started" "Benchmark execution has started." "Benchmark" "pending" "${BENCH_STEPS} steps" "pending"
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" -nsteps "$BENCH_STEPS" -noconfout -ntmpi 1 -ntomp "$THREADS" $EXTRA_GMX_FLAGS
  PERF=$(grep -E "^Performance:" "${DEFFNM}.log" | tail -1 || echo "Performance: unknown")
  upload_files
  notify complete "🏁 GROMACS Benchmark Complete" "Benchmark files were uploaded to Hugging Face." "Benchmark" "$PERF" "${BENCH_STEPS} steps" "requested"
  STOP_RESULT=$(salad_self_stop)
  notify "$([[ "$STOP_RESULT" == requested* ]] && echo complete || echo error)" "🛑 SaladCloud Self-Stop" "Self-stop request completed after the benchmark upload." "Benchmark" "$PERF" "${BENCH_STEPS} steps" "$STOP_RESULT"
  if [[ "$STOP_RESULT" != requested* && "$STOP_RESULT" != "not configured" ]]; then
    notify error "🚨 SaladCloud Self-Stop Failed" "Stop the container group manually." "Benchmark" "$PERF" "${BENCH_STEPS} steps" "$STOP_RESULT"
  fi
  exit 0
fi

# 3. Production auto-resume mode with periodic HF checkpoint sync
RESUME_NOTE="Fresh"
EVENT="start"
if [ -f "${DEFFNM}.cpt" ]; then RESUME_NOTE="Resumed"; EVENT="resume"; fi
notify "$EVENT" "▶️ GROMACS MD ${RESUME_NOTE}" "Production simulation is running." "$RESUME_NOTE" "pending" "running" "pending"

(
  while true; do
    sleep "$(( SYNC_MIN * 60 ))"
    upload_files
  done
) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true' EXIT

# Use -noappend on resume so ephemeral-node restarts only need md.cpt (never fails
# due to missing/truncated prior xtc/edr/log and avoids re-downloading huge trajectories).
if [ -f "${DEFFNM}.cpt" ]; then
  RESUME_NOTE="Resumed"
  EVENT="resume"
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" -cpi "${DEFFNM}.cpt" -cpt "$CPT_MIN" -noappend -ntmpi 1 -ntomp "$THREADS" $EXTRA_GMX_FLAGS
else
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" -cpt "$CPT_MIN" -noappend -ntmpi 1 -ntomp "$THREADS" $EXTRA_GMX_FLAGS
fi

kill "$SYNC_PID" 2>/dev/null || true
LAST_LOG=$(ls -1t "${DEFFNM}"*.log 2>/dev/null | head -1 || echo "${DEFFNM}.log")
PERF=$(grep -E "^Performance:" "$LAST_LOG" 2>/dev/null | tail -1 || echo "Performance: unknown")
# Also copy final part*.gro to ${DEFFNM}.gro so ALREADY_DONE check works uniformly
FINAL_GRO=$(ls -1t "${DEFFNM}".part*.gro 2>/dev/null | head -1 || true)
[ -n "$FINAL_GRO" ] && [ ! -f "${DEFFNM}.gro" ] && cp "$FINAL_GRO" "${DEFFNM}.gro"
upload_files
notify complete "🎉 GROMACS MD Complete" "Results were uploaded to Hugging Face." "${RESUME_NOTE}" "$PERF" "finished" "requested"
STOP_RESULT=$(salad_self_stop)
notify "$([[ "$STOP_RESULT" == requested* ]] && echo complete || echo error)" "🛑 SaladCloud Self-Stop" "Self-stop request completed after the final upload." "${RESUME_NOTE}" "$PERF" "finished" "$STOP_RESULT"
if [[ "$STOP_RESULT" != requested* && "$STOP_RESULT" != "not configured" ]]; then
  notify error "🚨 SaladCloud Self-Stop Failed" "Stop the container group manually." "${RESUME_NOTE}" "$PERF" "finished" "$STOP_RESULT"
fi
exit 0
