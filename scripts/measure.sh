#!/bin/bash
# scripts/measure.sh -- οι μετρήσεις του βήματος 11. Τρέξ' το με ΗΣΥΧΟ μηχάνημα, στην πρίζα.
#
#   bash scripts/measure.sh                       # k49 + Amazon (για την πρόβλεψη του DBLP)
#   bash scripts/measure.sh coPapersDBLP          # ο DBLP, ΑΦΟΥ γίνει commit η πρόβλεψη (βήμα 12)
#
# Γράφει (προσθέτει γραμμές, δεν σβήνει):
#   results/timings.csv  όλες οι εκδοχές x νήματα 1..PMAX x γράφοι, χρόνος κάθε φάσης
#   results/depth.csv    ο ίδιος γράφος με βάθος quadtree L = 5..10 (για να διαλέξουμε L)
#   results/direct.csv   άπωση απευθείας O(n^2) στον k49, με 1..PMAX νήματα (μόνο αν τρέχει ο k49)
#   results/crossover.csv Barnes-Hut vs απευθείας για m = 100 .. n σημεία του k49 (σειριακή + OpenMP)
#   results/machine.txt  τι μηχάνημα, ποιος compiler, ποιες σημαίες
# Μεταβλητές: REPS (επαναλήψεις ανά φάση, 7), PMAX (μέγιστα νήματα: όσοι πυρήνες)
set -euo pipefail
cd "$(dirname "$0")/.."

GRAPHS=${*:-"k49_norm_10NN com-Amazon"}
REPS=${REPS:-7}
PMAX=${PMAX:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}
VERSIONS="seq omp pth"
[ -x tsne_cilk ] && VERSIONS="$VERSIONS cilk"
HEADER="tag,graph,version,threads,n,nnz,L,theta,reps,P,attr,tree,cm,walk,total,direct"
mkdir -p results

# Μία εκτέλεση: run <εκδοχή> <γράφος> <νήματα> [άλλα ορίσματα] -> τυπώνει τη γραμμή csv
run() {
  local v=$1 g=$2 p=$3
  shift 3
  if [ "$v" = cilk ]; then
    CILK_NWORKERS=$p ./tsne_cilk "data/$g" -p "$p" -r "$REPS" "$@"
  else
    "./tsne_$v" "data/$g" -p "$p" -r "$REPS" "$@"
  fi | grep '^csv,'
}

# --- το μηχάνημα (η εκφώνηση το ζητάει στην αναφορά) ---
{
  echo "date:      $(date)"
  echo "cpu:       $(sysctl -n machdep.cpu.brand_string 2>/dev/null || grep -m1 'model name' /proc/cpuinfo)"
  echo "cores:     $(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null) performance + $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null) efficiency, $(sysctl -n hw.logicalcpu 2>/dev/null || nproc) hardware threads"
  echo "memory:    $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB"
  echo "os:        $(sw_vers -productName 2>/dev/null) $(sw_vers -productVersion 2>/dev/null) ($(uname -sm))"
  echo "power:     $(pmset -g batt 2>/dev/null | head -1)"
  echo "compiler:  $(clang --version | head -1)"
  [ -x tsne_cilk ] && echo "opencilk:  $(${CILKCC:-$HOME/opencilk/bin/clang} --version | head -1)"
  echo "flags:     -O2 -Wall (omp: -fopenmp + libomp, pthreads: -pthread, cilk: -fopencilk)"
  echo "reps:      $REPS per phase, median"
} > results/machine.txt
cat results/machine.txt

# --- κλιμάκωση: κάθε εκδοχή, κάθε αριθμός νημάτων ---
OUT=results/timings.csv
[ -f $OUT ] || echo "$HEADER" > $OUT
for g in $GRAPHS; do
  for v in $VERSIONS; do
    if [ "$v" = seq ]; then ps=1; else ps=$(seq 1 "$PMAX"); fi
    for p in $ps; do run "$v" "$g" "$p" | tee -a $OUT; done
  done
done

# --- βάθος του quadtree: L = 5..10, με όλα τα νήματα (OpenMP) ---
OUT=results/depth.csv
[ -f $OUT ] || echo "$HEADER" > $OUT
for g in $GRAPHS; do
  for L in 5 6 7 8 9 10; do run omp "$g" "$PMAX" -L $L | tee -a $OUT; done
done

# --- πάνω από ποιο n κερδίζει το Barnes-Hut την απευθείας (σημεία του k49) ---
if [[ " $GRAPHS " == *" k49_norm_10NN "* ]]; then
  MATIO="$(pkg-config --cflags --libs matio)"
  SRC="src/crossover.c starter/data.c src/quadtree.c src/bh.c src/rep_direct.c"
  clang -O2 -Wall -o crossover_seq $SRC src/par_seq.c $MATIO -lm 2>/dev/null
  if [ "$(uname -s)" = Darwin ]; then OMPF="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp"; else OMPF=-fopenmp; fi
  clang -O2 -Wall -o crossover_omp $SRC src/par_omp.c $OMPF $MATIO -lm 2>/dev/null
  OUT=results/crossover.csv
  [ -f $OUT ] || echo "tag,version,threads,m,L,t_bh,t_direct" > $OUT
  ./crossover_seq data/k49_norm_10NN -r 5 | tee -a $OUT
  ./crossover_omp data/k49_norm_10NN -p "$PMAX" -r 5 | tee -a $OUT
fi

# --- άπωση απευθείας στον k49 (η εκφώνηση τη ζητάει παράλληλη) ---
if [[ " $GRAPHS " == *" k49_norm_10NN "* ]]; then
  OUT=results/direct.csv
  [ -f $OUT ] || echo "$HEADER" > $OUT
  for p in $(seq 1 "$PMAX"); do REPS=3 run omp k49_norm_10NN "$p" --direct | tee -a $OUT; done
fi
