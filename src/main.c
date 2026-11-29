/* src/main.c -- διαβάζει έναν γράφο, τρέχει τις φάσεις, μετράει τον χρόνο της καθεμιάς,
 * τις ελέγχει με το <graph>-ref.mat και (με --save) αποθηκεύει τα αποτελέσματα.
 *
 * Χρήση: ./tsne_<εκδοχή> data/k49_norm_10NN [-p threads] [-L depth] [-t theta] [-r reps]
 *                                          [--save] [--agree] [--direct]
 *   (εκδοχές: tsne_seq, tsne_omp, ...: ίδιο πρόγραμμα, άλλος «μοιραστής δουλειάς», δες par.h)
 *   -p threads: πόσα νήματα (στη σειριακή αγνοείται)
 *   -L depth: βάθος του quadtree (φύλλα 2^L x 2^L)· αν λείπει, διαλέγεται από το n
 *   -t theta: γωνία ανοίγματος του Barnes-Hut· αν λείπει, από το <graph>-Y0.mat (0.5)
 *   -r reps : κάθε φάση τρέχει reps φορές και κρατάμε τον ΔΙΑΜΕΣΟ χρόνο (default 1)
 *   --save  : γράφει results/<graph>.mat (beta, Fattr, Frep, Z)
 *   --agree : συγκρίνει τα αποτελέσματα με το results/<graph>.mat της σειριακής
 *   --direct: τρέχει και την άπωση απευθείας, O(n^2) (μόνο για μικρούς γράφους, π.χ. k49)
 *
 * Η τελευταία γραμμή που τυπώνει αρχίζει με "csv," και έχει όλους τους χρόνους, για να
 * τη μαζεύουν τα scripts των μετρήσεων (βήμα 11).
 */
#include "tsne.h"
#include "par.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define MAXREP 100

/* Ρολόι τοίχου σε δευτερόλεπτα (για τον χρόνο κάθε φάσης). */
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* Ο διάμεσος των r χρόνων: ταξινομούμε και παίρνουμε τον μεσαίο.
 * Διάμεσος και όχι μέσος όρος: μια «κακή» επανάληψη (π.χ. το λειτουργικό έτρεξε κάτι άλλο
 * εκείνη τη στιγμή) δεν τον μετακινεί. */
static double median(double *t, int r) {
  for (int a = 1; a < r; a++)               /* insertion sort: λίγα στοιχεία */
    for (int b = a; b > 0 && t[b - 1] > t[b]; b--) {
      double x = t[b]; t[b] = t[b - 1]; t[b - 1] = x;
    }
  return r % 2 ? t[r / 2] : 0.5 * (t[r / 2 - 1] + t[r / 2]);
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
  int direct = 0, save = 0, agree = 0, L = 0, reps = 1, p = 0;
  double theta = -1;   /* -1 = πάρε το theta από το <graph>-Y0.mat (0.5) */
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "--direct")) direct = 1;
    else if (!strcmp(argv[a], "--save")) save = 1;
    else if (!strcmp(argv[a], "--agree")) agree = 1;
    else if (!strcmp(argv[a], "-p") && a + 1 < argc) p = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-L") && a + 1 < argc) L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-t") && a + 1 < argc) theta = atof(argv[++a]);
    else if (!strcmp(argv[a], "-r") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!base) base = argv[a];
    else base = NULL, a = argc;  /* περίσσιο όρισμα: τύπωσε τη χρήση */
  }
  if (!base || L < 0 || L > QT_MAXDEPTH || reps < 1 || reps > MAXREP) {
    fprintf(stderr, "usage: %s data/<graph> [-p threads] [-L depth (1..%d)] [-t theta] "
            "[-r reps (1..%d)] [--save] [--agree] [--direct]\n", argv[0], QT_MAXDEPTH, MAXREP);
    return 1;
  }
  const char *name = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;  /* "k49_norm_10NN" */
  par_init(p);                       /* φτιάχνει (και «ζεσταίνει») τα νήματα του μοντέλου */
  int nthreads = par_threads();

  graph_t W; state_t S; ref_t R;
  if (read_graph(base, &W) || read_state(base, &S) || read_ref(base, &R)) return 1;
  if (S.n != W.n || R.n != W.n) { fprintf(stderr, "sizes do not match\n"); return 1; }
  int64_t n = W.n;
  if (L == 0) L = qt_default_depth(n);
  if (theta < 0) theta = S.theta;
  printf("%s [%s, %d thread(s)]: n = %lld, nnz = %lld, u = %g, theta = %g, L = %d, reps = %d\n",
         name, par_name(), nthreads, (long long)n, (long long)W.nnz, S.u, theta, L, reps);

  /* Το compute_P ψάχνει δυαδικά μέσα σε κάθε κομμάτι: ελέγχουμε ότι είναι ταξινομημένα. */
  for (int64_t j = 0; j < n; j++)
    for (int64_t k = W.colptr[j] + 1; k < W.colptr[j + 1]; k++)
      if (W.row[k - 1] >= W.row[k]) {
        fprintf(stderr, "column %lld is not sorted\n", (long long)j);
        return 1;
      }

  double tm[MAXREP], t0;   /* οι χρόνοι των επαναλήψεων μιας φάσης */

  /* ---- Φάση 1: P ---- */
  double *beta = malloc(n * sizeof *beta);
  double *P = malloc(W.nnz * sizeof *P);
  pstats_t st;
  for (int r = 0; r < reps; r++) {
    t0 = now();
    compute_P(&W, S.u, beta, P, &st);
    tm[r] = now() - t0;
  }
  double tP = median(tm, reps);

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
  for (int r = 0; r < reps; r++) {
    t0 = now();
    compute_attr(&W, P, S.Y0, Fattr);
    tm[r] = now() - t0;
  }
  double tA = median(tm, reps);

  double sx = 0, sy = 0;  /* έλεγχος: Σ_i F_attr_i = 0 (κάθε ακμή τραβάει τα δύο άκρα αντίθετα) */
  for (int64_t i = 0; i < n; i++) { sx += Fattr[2 * i]; sy += Fattr[2 * i + 1]; }
  printf("[attr]  %.4f s | rel err = %.2e | max abs err = %.2e | sum = (%.1e, %.1e)\n",
         tA, rel_err(Fattr, R.Fattr, 2 * n), max_abs_diff(Fattr, R.Fattr, 2 * n), sx, sy);

  /* ---- Φάση 3: quadtree (κατασκευή) ---- */
  qtree_t T;
  for (int r = 0; r < reps; r++) {
    if (r > 0) qt_free(&T);            /* το προηγούμενο δέντρο, πριν φτιάξουμε ξανά */
    t0 = now();
    qt_build(&T, n, S.Y0, L);
    tm[r] = now() - t0;
  }
  double tT = median(tm, reps);

  /* ---- Φάση 4: κέντρα μάζας ---- */
  for (int r = 0; r < reps; r++) {
    t0 = now();
    qt_centers(&T);
    tm[r] = now() - t0;
  }
  double tC = median(tm, reps);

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
  printf("[tree]  %.4f s | %lld x %lld leaves | occupied %lld (%.1f%%), "
         "%.1f points per occupied leaf, max %lld\n",
         tT, (long long)G, (long long)G, (long long)occupied, 100.0 * occupied / (G * G),
         (double)n / occupied, (long long)maxleaf);
  printf("[cm]    %.4f s | root N = %lld | levels with wrong total = %d | root center err = %.1e\n",
         tC, (long long)T.cnt[0], bad_levels, fmax(fabs(T.cm[0] - mx), fabs(T.cm[1] - my)));

  /* ---- Φάση 5: η διαδρομή Barnes-Hut (F_rep και Z) ---- */
  double *Frep = malloc(2 * n * sizeof *Frep);
  int64_t visits = 0;
  double Z = 0;
  for (int r = 0; r < reps; r++) {
    t0 = now();
    Z = compute_rep_bh(&T, theta, Frep, &visits);
    tm[r] = now() - t0;
  }
  double tW = median(tm, reps);
  printf("[walk]  %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e | "
         "%.1f cells per point\n", tW, rel_err(Frep, R.Frep, 2 * n), Z,
         fabs(Z - R.Z) / R.Z, (double)visits / n);

  /* ---- Η κλίση: 4 (F_attr - F_rep). Τη συγκρίνουμε με την κλίση από το ref. ---- */
  double *grad = malloc(2 * n * sizeof *grad), *gref = malloc(2 * n * sizeof *gref);
  for (int64_t k = 0; k < 2 * n; k++) {
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
    gref[k] = 4.0 * (R.Fattr[k] - R.Frep[k]);
  }
  double total = tP + tA + tT + tC + tW;
  printf("[grad]  rel err = %.2e | total time (P + attr + tree + cm + walk) = %.4f s\n",
         rel_err(grad, gref, 2 * n), total);

  /* ---- Αποθήκευση: results/<graph>.mat ---- */
  if (save) {
    char path[4096];
    mkdir("results", 0755);            /* αν υπάρχει ήδη, απλώς αποτυγχάνει: δεν πειράζει */
    snprintf(path, sizeof path, "results/%s.mat", name);
    if (save_results(path, n, beta, Fattr, Frep, Z)) return 1;
    printf("[save]  %s (written and read back OK)\n", path);
  }

  /* ---- Συμφωνία με τη σειριακή: «All four must agree» (εκφώνηση) ---- */
  if (agree) {
    char path[4096];
    snprintf(path, sizeof path, "results/%s.mat", name);
    double *b2 = malloc(n * sizeof *b2), *fa2 = malloc(2 * n * sizeof *fa2),
           *fr2 = malloc(2 * n * sizeof *fr2), Z2;
    if (load_results(path, n, b2, fa2, fr2, &Z2)) {
      fprintf(stderr, "cannot read %s (run the sequential version with --save first)\n", path);
      return 1;
    }
    double eb = max_abs_diff(beta, b2, n), ea = max_abs_diff(Fattr, fa2, 2 * n),
           er = max_abs_diff(Frep, fr2, 2 * n), ez = fabs(Z - Z2);
    printf("[agree] vs %s: max |diff| beta %.1e, Fattr %.1e, Frep %.1e, Z %.1e%s\n", path, eb, ea,
           er, ez, (eb == 0 && ea == 0 && er == 0 && ez == 0) ? "  -> IDENTICAL" : "");
    free(b2); free(fa2); free(fr2);
  }

  /* ---- Άπωση απευθείας, O(n^2): μόνο με --direct (στον k49 θέλει λίγα δευτερόλεπτα,
   *      στο Amazon θα ήθελε πολλά λεπτά). Τη συγκρίνουμε και με το Barnes-Hut. ---- */
  double tD = 0;
  if (direct) {
    double *Fd = malloc(2 * n * sizeof *Fd), Zd = 0;
    for (int r = 0; r < reps; r++) {
      t0 = now();
      Zd = compute_rep_direct(n, S.Y0, Fd);
      tm[r] = now() - t0;
    }
    tD = median(tm, reps);
    printf("[direct] %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e\n",
           tD, rel_err(Fd, R.Frep, 2 * n), Zd, fabs(Zd - R.Z) / R.Z);
    printf("         Barnes-Hut vs direct: Frep rel err = %.2e, Z rel err = %.2e, "
           "Barnes-Hut is %.1fx faster (tree + cm + walk)\n",
           rel_err(Frep, Fd, 2 * n), fabs(Z - Zd) / Zd, tD / (tT + tC + tW));
    free(Fd);
  }

  /* Μία γραμμή με όλα, για τα scripts:
   * csv,graph,version,threads,n,nnz,L,theta,reps,P,attr,tree,cm,walk,total,direct */
  printf("csv,%s,%s,%d,%lld,%lld,%d,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", name,
         par_name(), nthreads, (long long)n, (long long)W.nnz, L, theta, reps, tP, tA, tT, tC,
         tW, total, tD);

  qt_free(&T);
  free(beta); free(P); free(Fattr); free(Frep); free(grad); free(gref);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
