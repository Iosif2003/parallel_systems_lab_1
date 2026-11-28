/* src/main.c -- διαβάζει έναν γράφο, τρέχει τις φάσεις και τις ελέγχει με το <graph>-ref.mat.
 * Χρήση: ./tsne data/k49_norm_10NN [-L depth] [-t theta] [--direct]
 *   -L depth: βάθος του quadtree (φύλλα 2^L x 2^L)· αν λείπει, διαλέγεται από το n
 *   -t theta: γωνία ανοίγματος του Barnes-Hut· αν λείπει, από το <graph>-Y0.mat (0.5)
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
  const char *base = NULL;
  int direct = 0, L = 0;
  double theta = -1;   /* -1 = πάρε το theta από το <graph>-Y0.mat (0.5) */
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "--direct")) direct = 1;
    else if (!strcmp(argv[a], "-L") && a + 1 < argc) L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-t") && a + 1 < argc) theta = atof(argv[++a]);
    else if (!base) base = argv[a];
    else base = NULL, a = argc;  /* περίσσιο όρισμα: τύπωσε τη χρήση */
  }
  if (!base || L < 0 || L > QT_MAXDEPTH) {
    fprintf(stderr, "usage: %s data/<graph> [-L depth (1..%d)] [-t theta] [--direct]\n", argv[0],
            QT_MAXDEPTH);
    return 1;
  }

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

  /* ---- Φάσεις 3-4: quadtree (κατασκευή) και κέντρα μάζας ---- */
  if (L == 0) L = qt_default_depth(n);
  qtree_t T;
  t0 = now();
  qt_build(&T, n, S.Y0, L);
  double tT = now() - t0;
  t0 = now();
  qt_centers(&T);
  double tC = now() - t0;

  int64_t G = (int64_t)1 << L, occupied = 0, maxleaf = 0;   /* πόσο γεμάτα είναι τα φύλλα */
  for (int64_t f = 0; f < G * G; f++) {
    int64_t c = T.cnt[qt_cell(L, 0, 0) + f];
    if (c > 0) occupied++;
    if (c > maxleaf) maxleaf = c;
  }
  int bad_levels = 0;                 /* έλεγχος: σε ΚΑΘΕ επίπεδο τα N αθροίζουν σε n */
  for (int l = 0; l <= L; l++) {
    int64_t sum = 0, g = (int64_t)1 << l;
    for (int64_t c = 0; c < g * g; c++) sum += T.cnt[qt_cell(l, 0, 0) + c];
    bad_levels += (sum != n);
  }
  double mx = 0, my = 0;              /* έλεγχος: κέντρο της ρίζας = μέσος όρος όλων των σημείων */
  for (int64_t i = 0; i < n; i++) { mx += S.Y0[2 * i]; my += S.Y0[2 * i + 1]; }
  mx /= n; my /= n;
  printf("[tree]  %.4f s | L = %d (%lld x %lld leaves) | occupied %lld (%.1f%%), "
         "%.1f points per occupied leaf, max %lld\n",
         tT, L, (long long)G, (long long)G, (long long)occupied, 100.0 * occupied / (G * G),
         (double)n / occupied, (long long)maxleaf);
  printf("[cm]    %.4f s | root N = %lld | levels with wrong total = %d | root center err = %.1e\n",
         tC, (long long)T.cnt[0], bad_levels, fmax(fabs(T.cm[0] - mx), fabs(T.cm[1] - my)));

  /* ---- Φάση 5: η διαδρομή Barnes-Hut (F_rep και Z) ---- */
  if (theta < 0) theta = S.theta;
  double *Frep = malloc(2 * n * sizeof *Frep);
  int64_t visits;
  t0 = now();
  double Z = compute_rep_bh(&T, theta, Frep, &visits);
  double tW = now() - t0;
  printf("[walk]  %.4f s | theta = %g | Frep rel err = %.2e | Z = %.10g, rel err = %.2e | "
         "%.1f cells per point\n", tW, theta, rel_err(Frep, R.Frep, 2 * n), Z,
         fabs(Z - R.Z) / R.Z, (double)visits / n);

  /* ---- Άπωση απευθείας, O(n^2): μόνο με --direct (στον k49 θέλει λίγα δευτερόλεπτα,
   *      στο Amazon θα ήθελε πολλά λεπτά). Τη συγκρίνουμε και με το Barnes-Hut. ---- */
  if (direct) {
    double *Fd = malloc(2 * n * sizeof *Fd);
    t0 = now();
    double Zd = compute_rep_direct(n, S.Y0, Fd);
    double tD = now() - t0;
    printf("[direct] %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e\n",
           tD, rel_err(Fd, R.Frep, 2 * n), Zd, fabs(Zd - R.Z) / R.Z);
    printf("         Barnes-Hut vs direct: Frep rel err = %.2e, Z rel err = %.2e, "
           "Barnes-Hut is %.1fx faster (tree + cm + walk)\n",
           rel_err(Frep, Fd, 2 * n), fabs(Z - Zd) / Zd, tD / (tT + tC + tW));
    free(Fd);
  }

  qt_free(&T);
  free(beta); free(P); free(Fattr); free(Frep);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
