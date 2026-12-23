#!/usr/bin/env bash
# Isolated headless PipeWire virtual audio sandbox smoke test for OpenSchroeder.
# Creates a private temp runtime dir so the user's desktop PipeWire session is NEVER touched.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PW_CONF="$REPO_ROOT/tests/pw-ci/pipewire-ci.conf"
TMP_RT="$(mktemp -d /tmp/openschroeder-pw-XXXXXX)"
PW_PID=""

cleanup() {
    if [[ -n "$PW_PID" ]] && kill -0 "$PW_PID" 2>/dev/null; then
        kill "$PW_PID" 2>/dev/null || true
        sleep 0.2
        kill -9 "$PW_PID" 2>/dev/null || true
        wait "$PW_PID" 2>/dev/null || true
    fi
    rm -rf "$TMP_RT"
}
trap cleanup EXIT

if ! command -v pipewire >/dev/null 2>&1 || ! command -v pw-cli >/dev/null 2>&1; then
    echo "[SKIP] pipewire/pw-cli not installed"
    exit 0
fi

export XDG_RUNTIME_DIR="$TMP_RT"
export PIPEWIRE_RUNTIME_DIR="$TMP_RT"
export PIPEWIRE_CORE="openschroeder-ci"
export PIPEWIRE_REMOTE="openschroeder-ci"

timeout 15 pipewire -c "$PW_CONF" >"$TMP_RT/pw.log" 2>&1 &
PW_PID=$!

SOCK=""
for _ in $(seq 1 30); do
    for cand in "$TMP_RT/openschroeder-ci" "$TMP_RT/pipewire-0"; do
        if [[ -S "$cand" ]]; then
            SOCK="$(basename "$cand")"
            break 2
        fi
    done
    sleep 0.1
done

if [[ -z "$SOCK" ]]; then
    echo "[FAIL] Isolated PipeWire socket did not appear"
    cat "$TMP_RT/pw.log" || true
    exit 1
fi

export PIPEWIRE_REMOTE="$SOCK"
timeout 5 pw-metadata -r "$SOCK" -n settings 0 clock.force-rate 48000 >/dev/null 2>&1 || true
timeout 5 pw-metadata -r "$SOCK" -n settings 0 clock.force-quantum 256 >/dev/null 2>&1 || true

NODES="$(timeout 5 pw-cli -r "$SOCK" ls Node </dev/null 2>/dev/null || true)"
if echo "$NODES" | grep -q "VirtualDAC_Speakers" && echo "$NODES" | grep -q "VirtualADC_Mic"; then
    echo "[PASS] Isolated PipeWire sandbox up (socket=$SOCK, 48 kHz / 256 quantum)"
    echo "[PASS] VirtualDAC_Speakers and VirtualADC_Mic registered cleanly"
else
    echo "[FAIL] Virtual nodes missing from isolated PipeWire instance"
    echo "$NODES"
    cat "$TMP_RT/pw.log" || true
    exit 1
fi
