# Graph t-SNE gradient with Barnes–Hut — sequential, OpenMP, Pthreads, OpenCilk

Homework 1 of *Parallel & Distributed Computer Systems 2026* (the assignment text is in
[ASSIGNMENT.md](ASSIGNMENT.md)). One t-SNE gradient `4 (F_attr − F_rep)` at the given state `Y0`,
for the three graphs in `data/`, in four versions that give **bit-identical** results.

## Build and run

```bash
make                    # tsne_seq, tsne_omp, tsne_pth, test_small
make tsne_cilk          # OpenCilk version (needs OpenCilk's clang: make tsne_cilk CILKCC=/path/to/clang)
./test_small            # hand-checked small examples (4-node graph of the guide, bisection example)
./tsne_omp data/k49_norm_10NN -p 8 -r 5
CILK_NWORKERS=8 ./tsne_cilk data/k49_norm_10NN -p 8 -r 5
make results            # sequential run on the 3 graphs -> results/<graph>.mat (beta, Fattr, Frep, Z)
make agree              # every parallel version vs the sequential results (must be IDENTICAL)
make cilksan            # OpenCilk race detector on k49
bash scripts/measure.sh [graphs...]   # all timings -> results/*.csv
python3 scripts/plots.py              # results/plots/*.svg
python3 scripts/predict.py            # DBLP prediction from the k49/Amazon timings
bash report/build.sh                  # report/report.pdf (4 pages) and report/slides.pdf (5 slides), in Greek
```

Options of `tsne_*`: `-p threads`, `-L depth` (quadtree leaves 2^L x 2^L; default ≈ 4 points per
leaf), `-t theta` (default 0.5 from `Y0`), `-r reps` (median of reps per phase), `--save`,
`--agree`, `--direct` (also the O(n²) repulsion).

## Code, in reading order

| file | what it does |
|---|---|
| `src/tsne.h` | the five phases and their functions (start here) |
| `src/p.c` | phase 1: `p_{j|i}` per node (uniform, or bisection on `beta_i`), then symmetrize with a binary search for the reverse edge |
| `src/attr.c` | phase 2: attraction, one pass over the edges (sparse × dense, entries computed on the fly) |
| `src/rep_direct.c` | O(n²) repulsion, for checking and for the k49 comparison |
| `src/quadtree.c` | phases 3–4: fixed-depth quadtree (all levels kept), counting sort of the points into leaves, centers of mass level by level |
| `src/bh.c` | phase 5: Barnes–Hut walk per point (diagonal criterion `r/d < theta`), partial `Z` per chunk |
| `src/par.h` | `par_for(n, chunk, body, arg)`: the only place the versions differ |
| `src/par_seq.c`, `par_omp.c`, `par_pthreads.c`, `par_cilk.c` | sequential / `omp parallel for schedule(dynamic,1)` / hand-made threads with a shared atomic chunk counter / `cilk_for` (work stealing) |
| `src/main.c` | reads the data, times each phase, checks against `<graph>-ref.mat`, prints one `csv,` line |
| `src/save.c` | writes/reads `results/<graph>.mat` (same layout as the reference files) |
| `src/test_small.c` | the small examples worked by hand |
| `src/crossover.c` | Barnes–Hut vs direct for m = 100 … n points (below what n is direct faster?) |

**Why the results are identical in all versions and for any number of threads:** every kernel
writes only its own entries; sums (`Z`, statistics) are kept per chunk and added in a fixed order;
the two shared counters of the tree construction use atomic adds, and each leaf is then sorted so
the point order does not depend on which thread came first.

## Results

`results/` holds everything behind the report: `<graph>.mat` (our beta, Fattr, Frep, Z),
`timings.csv` (every version × threads 1–8 × graph, time per phase), `depth.csv` (choice of L),
`direct.csv` and `crossover.csv` (direct vs Barnes–Hut), `prediction_dblp.*` (the DBLP prediction),
`machine.txt` (machine, compilers, flags) and `plots/`.
