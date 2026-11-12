#!/usr/bin/env bash
# =============================================================================
#  test/run_tests.sh - Korrektheitstest und Benchmark-Sweep
#
#  Aufruf NICHT direkt, sondern ueber das Makefile (es liefert die Shell-Funktion
#  `launch` mit der Prozessbindung und alle Parameter als Umgebungsvariablen):
#
#      make test    # check + bench
#      make check   # nur Korrektheit
#      make bench   # nur Benchmark
#
#  check: fuer jede Prozesszahl in TEST_P und jede krumme Form in TEST_SHAPES
#         wird der Austausch einmal ausgefuehrt und jedes Zielelement geprueft.
#         Zusaetzlich wird kontrolliert, dass der Launcher wirklich P Raenge in
#         EINER gemeinsamen MPI-Welt gestartet hat (sonst laufen P unabhaengige
#         Einzelprozesse und der Test waere wertlos).
#  bench: Zeitmessung fuer jede Form in SHAPES und jede Prozesszahl in PROCS.
#         Die Messwerte stehen auf der Konsole; speichern mit  make bench | tee x.txt
# =============================================================================
set -euo pipefail

: "${LAUNCH_FN:?Bitte ueber 'make test' (oder check / bench) starten}"
eval "$LAUNCH_FN"

MODE="${1:-all}"
BIN="${TEST_BIN:-bin/test_slab_zy_m3}"
NODES="${NODES:-1}"

run_check() {
    local fails=0 p shape out n
    local ALLOW_OVERSUB=1   # Korrektheit ist von der Anzahl der Kerne unabhaengig
    echo "=== CHECK: Korrektheit (NODES=$NODES) ==="
    for p in $TEST_P; do
        for shape in $TEST_SHAPES; do
            printf 'P=%-3s %-10s ' "$p" "$shape"
            if ! out=$(launch "$p" "$NODES" "$BIN" --shape "$shape" --check-only \
                       --expect-nodes "$NODES" 2>&1); then
                echo "FEHLGESCHLAGEN"; echo "$out"; fails=$((fails + 1)); continue
            fi
            if grep -q '^\[skip\]' <<<"$out"; then echo "uebersprungen"; continue; fi
            n=$(grep -c "^=== .* P=$p," <<<"$out" || true)
            if [ "$n" -ne 1 ]; then
                echo "FEHLGESCHLAGEN: keine gemeinsame MPI-Welt mit $p Raengen"
                echo "  (Ursache oft: mpicc und mpirun gehoeren zu verschiedenen MPI-Installationen)"
                fails=$((fails + 1)); continue
            fi
            if ! grep -q '^\[check\] ok' <<<"$out"; then
                echo "FEHLGESCHLAGEN"; echo "$out"; fails=$((fails + 1)); continue
            fi
            echo "ok"
        done
    done
    if [ "$fails" -ne 0 ]; then echo "CHECK: $fails Fehler"; return 1; fi
    echo "CHECK: alle Tests bestanden."
}

run_bench() {
    local fails=0 p shape
    echo "=== BENCH: Zeitmessung (NODES=$NODES, reps=$REPS, warmup=$WARMUP, flush=${FLUSH_MB}MiB) ==="
    for shape in $SHAPES; do
        for p in $PROCS; do
            echo "--- shape=$shape P=$p"
            launch "$p" "$NODES" "$BIN" --shape "$shape" --bench-only \
                   --reps "$REPS" --warmup "$WARMUP" --flush-mb "$FLUSH_MB" \
                   --expect-nodes "$NODES" 2>&1 | grep -v '^===' || fails=$((fails + 1))
        done
    done
    if [ "$fails" -ne 0 ]; then echo "BENCH: $fails Laeufe fehlgeschlagen"; return 1; fi
}

case "$MODE" in
    check) run_check ;;
    bench) run_bench ;;
    all)   run_check; run_bench ;;
    *)     echo "Aufruf: $0 check|bench|all" >&2; exit 2 ;;
esac
