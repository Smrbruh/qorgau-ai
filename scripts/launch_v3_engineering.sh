#!/usr/bin/env bash
# Run on an authorized, already provisioned, single-L40S host from the approved checkout.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 EXTRACTED_BUNDLE AUTHORIZATION_JSON OUTPUT_DIRECTORY" >&2
    exit 2
fi
bundle="$(realpath "$1")"
grant="$(realpath "$2")"
out="$(realpath -m "$3")"
python="${PYTHON:-.venv/bin/python}"
umask 077
mkdir -p "$out"
exec 9>"$bundle/.launch.lock"
flock -n 9
receipt="$(mktemp)"
trap 'rm -f "$receipt"' EXIT
"$python" -m qorgau.research.engineering verify-remote \
    --manifest "$bundle/manifest.json" --authorization "$grant" > "$receipt"
phase="$(jq -er .phase "$receipt")"
limit="$(jq -er .max_seconds "$receipt")"
grant_digest="$(sha256sum "$grant" | cut -d' ' -f1)"
started_file="$bundle/.started-$grant_digest"
if [[ ! -e "$started_file" ]]; then
    date +%s > "$started_file"
fi
deadline=$(( $(cat "$started_file") + limit ))
remaining() {
    local seconds=$((deadline - $(date +%s)))
    if (( seconds <= 15 )); then
        echo "Approved time exhausted. Preserve last.pt and obtain a recorded extension." >&2
        return 1
    fi
    echo "$seconds"
}
run() {
    local name="$1" dir="$out/$1" seconds reason
    local args=(--pretrained "$bundle/yolox_nano.pth")
    if [[ -f "$dir/last.pt" ]]; then args=(--resume); fi
    seconds="$(remaining)"
    timeout --signal=TERM --kill-after=5s "$((seconds - 5))" \
        "$python" -m qorgau.research train --config "$bundle/$name.json" \
        --lock "$bundle/lock.json" --root "$bundle/data" --output "$dir" \
        --authorization "$grant" --max-seconds "$((seconds - 15))" "${args[@]}"
    reason="$(jq -er .stop_reason "$dir/training.json")"
    if [[ "$reason" != completed ]]; then
        echo "$name stopped at $reason. Resume with the saved last.pt." >&2
        return 1
    fi
    seconds="$(remaining)"
    timeout --signal=TERM --kill-after=5s "$((seconds - 5))" \
        "$python" -m qorgau.research export-engineering --checkpoint "$dir/last.pt" \
        --lock "$bundle/lock.json" --output "$dir/onnx"
}
case "$phase" in
    profile)
        for batch in 8 16 32; do run "batch$batch"; done
        jq -s 'map(.history[0])' "$out"/batch{8,16,32}/training.json > "$out/batch-comparison.json"
        ;;
    e1) run E1 ;;
    *) exit 2 ;;
esac
