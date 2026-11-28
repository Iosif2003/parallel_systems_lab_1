/* src/main.c -- διαβάζει έναν γράφο, τρέχει τις φάσεις και τις ελέγχει με το <graph>-ref.mat.
 * Χρήση: ./tsne data/k49_norm_10NN [--direct]
 *   --direct: τρέχει και την άπωση απευθείας, O(n^2) (μόνο για μικρούς γράφους, π.χ. k49)
 */
#include "tsne.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Ρολόι τοίχου σε δευτερόλεπτα (για τον χρόνο κάθε φάσης). */
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* max_k |x_k - ref_k|: η μεγαλύτερη απόλυτη διαφορά */
static double max_abs_diff(const double *x, const double *ref, int64_t len) {
  double e = 0;
  for (int64_t k = 0; k < len; k++) e = fmax(e, fabs(x[k] - ref[k]));
  return e;
}

/* max|x - ref| / max|ref|: το σφάλμα που ζητάει η εκφώνηση */
static double rel_err(const double *x, const double *ref, int64_t len) {
  double r = 0;
  for (int64_t k = 0; k < len; k++) r = fmax(r, fabs(ref[k]));
  return max_abs_diff(x, ref, len) / r;
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && strcmp(argv[2], "--direct"))) {
    fprintf(stderr, "usage: %s data/<graph> [--direct]\n", argv[0]);
    return 1;
  }
  const char *base = argv[1];
  int direct = (argc == 3);

  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R)) return 1;
  if (S.n != W.n || R.n != W.n) { fprintf(stderr, "sizes do not match\n"); return 1; }
  int64_t n = W.n;
  printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g\n", base, (long long)n,
         (long long)W.nnz, S.u, S.theta);

  /* Το compute_P ψάχνει δυαδικά μέσα σε κάθε κομμάτι: ελέγχουμε ότι είναι ταξινομημένα. */
  for (int64_t j = 0; j < n; j++)
    for (int64_t k = W.colptr[j] + 1; k < W.colptr[j + 1]; k++)
      if (W.row[k - 1] >= W.row[k]) {
        fprintf(stderr, "column %lld is not sorted\n", (long long)j);
        return 1;
      }

  /* ---- Φάση 1: P ---- */
  double *beta = malloc(n * sizeof *beta);
  double *P = malloc(W.nnz * sizeof *P);
  pstats_t st;
  double t0 = now();
  compute_P(&W, S.u, beta, P, &st);
  double tP = now() - t0;

  double sumP = 0;
  for (int64_t k = 0; k < W.nnz; k++) sumP += P[k];
  int64_t mismatch = 0;  /* κόμβοι όπου ο ένας λέει «ομοιόμορφη» και ο άλλος όχι */
  for (int64_t i = 0; i < n; i++) mismatch += (beta[i] > 0) != (R.beta[i] > 0);

  printf("[P]     %.4f s | sum P - 1 = %.2e | max|beta - ref| = %.2e | uniform mismatch = %lld\n",
         tP, sumP - 1, max_abs_diff(beta, R.beta, n), (long long)mismatch);
  printf("        bisection: %lld nodes, %.1f steps on average, max %d, %lld hit the cap\n",
         (long long)st.nbisect, st.nbisect ? (double)st.iters_total / st.nbisect : 0.0,
         st.iters_max, (long long)st.nmaxed);

  /* ---- Φάση 2: έλξη ---- */
  double *Fattr = malloc(2 * n * sizeof *Fattr);
  t0 = now();
  compute_attr(&W, P, S.Y0, Fattr);
  double tA = now() - t0;

  double sx = 0, sy = 0;  /* έλεγχος: Σ_i F_attr_i = 0 (κάθε ακμή τραβάει τα δύο άκρα αντίθετα) */
  for (int64_t i = 0; i < n; i++) { sx += Fattr[2 * i]; sy += Fattr[2 * i + 1]; }
  printf("[attr]  %.4f s | rel err = %.2e | max abs err = %.2e | sum = (%.1e, %.1e)\n",
         tA, rel_err(Fattr, R.Fattr, 2 * n), max_abs_diff(Fattr, R.Fattr, 2 * n), sx, sy);

  /* ---- Άπωση απευθείας, O(n^2): μόνο με --direct (στον k49 θέλει λίγα δευτερόλεπτα,
   *      στο Amazon θα ήθελε πολλά λεπτά) ---- */
  if (direct) {
    double *Frep = malloc(2 * n * sizeof *Frep);
    t0 = now();
    double Z = compute_rep_direct(n, S.Y0, Frep);
    double tD = now() - t0;
    printf("[direct] %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e\n",
           tD, rel_err(Frep, R.Frep, 2 * n), Z, fabs(Z - R.Z) / R.Z);
    free(Frep);
  }

  free(beta); free(P); free(Fattr);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
