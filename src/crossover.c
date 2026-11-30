/* src/crossover.c -- Βήμα 11: «Below what n is the direct sum faster?» (εκφώνηση, για τον k49).
 *
 * Παίρνουμε m από τα σημεία του Y0 (κάθε (n/m)-οστό, ώστε να μοιάζουν με όλο το σύνολο)
 * και για κάθε m μετράμε την άπωση με δύο τρόπους:
 *   Barnes-Hut: κατασκευή δέντρου + κέντρα + διαδρομή (L = qt_default_depth(m), theta του Y0)
 *   απευθείας : O(m^2)
 * Για μικρά m μια εκτέλεση κρατάει μικροδευτερόλεπτα, οπότε κάθε μέτρηση επαναλαμβάνει
 * την πράξη αρκετές φορές ώστε να διαρκεί ~10 ms, και διαιρούμε.
 *
 * Χρήση: ./crossover_<εκδοχή> data/k49_norm_10NN [-p threads] [-r reps]
 * Τυπώνει: cross,version,threads,m,L,t_bh,t_direct
 */
#include "tsne.h"
#include "par.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

typedef struct { int64_t m; const double *Y; double *F; int L; double theta; } op_t;

static void op_bh(op_t *o) {
  qtree_t T;
  qt_build(&T, o->m, o->Y, o->L);
  qt_centers(&T);
  compute_rep_bh(&T, o->theta, o->F, NULL);
  qt_free(&T);
}

static void op_direct(op_t *o) { compute_rep_direct(o->m, o->Y, o->F); }

/* διάμεσος χρόνος μιας εκτέλεσης, από reps «παρτίδες» των iters εκτελέσεων */
static double timeit(void (*op)(op_t *), op_t *o, int reps) {
  double t0 = now();
  op(o);
  double once = now() - t0;
  int iters = once > 0.01 ? 1 : (int)fmin(10000, ceil(0.01 / fmax(once, 1e-7)));
  double t[64];
  for (int r = 0; r < reps; r++) {
    t0 = now();
    for (int k = 0; k < iters; k++) op(o);
    t[r] = (now() - t0) / iters;
  }
  qsort(t, reps, sizeof *t, cmp);
  return t[reps / 2];
}

int main(int argc, char **argv) {
  const char *base = NULL;
  int p = 0, reps = 5;
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "-p") && a + 1 < argc) p = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-r") && a + 1 < argc) reps = atoi(argv[++a]);
    else base = argv[a];
  }
  if (!base || reps < 1 || reps > 64) {
    fprintf(stderr, "usage: %s data/<graph> [-p threads] [-r reps (1..64)]\n", argv[0]);
    return 1;
  }
  par_init(p);
  state_t S;
  if (read_state(base, &S)) return 1;

  const int64_t ms[] = {100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 0};
  double *Y = malloc(2 * S.n * sizeof *Y), *F = malloc(2 * S.n * sizeof *F);
  for (int q = 0; q < 10; q++) {
    int64_t m = ms[q] ? ms[q] : S.n;            /* η τελευταία: όλα τα σημεία */
    if (m > S.n) continue;
    for (int64_t k = 0; k < m; k++) {            /* κάθε (n/m)-οστό σημείο */
      int64_t i = (int64_t)((double)k * S.n / m);
      Y[2 * k] = S.Y0[2 * i];
      Y[2 * k + 1] = S.Y0[2 * i + 1];
    }
    op_t o = { m, Y, F, qt_default_depth(m), S.theta };
    double tb = timeit(op_bh, &o, reps), td = timeit(op_direct, &o, reps);
    printf("cross,%s,%d,%lld,%d,%.9f,%.9f\n", par_name(), par_threads(), (long long)m, o.L, tb, td);
    fflush(stdout);
  }
  free(Y); free(F); free(S.Y0);
  return 0;
}
