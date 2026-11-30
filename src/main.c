/* src/main.c -- το κύριο πρόγραμμα: διαβάζει έναν γράφο, τρέχει τις 5 φάσεις της κλίσης,
 * μετράει τον χρόνο της καθεμιάς και ελέγχει τα αποτελέσματα με το <graph>-ref.mat.
 *
 * Χρήση: ./tsne_<εκδοχή> data/k49_norm_10NN [-p threads] [-L depth] [-t theta] [-r reps]
 *                                          [--save] [--agree] [--direct]
 *   εκδοχές: tsne_seq, tsne_omp, tsne_pth, tsne_cilk -- ΙΔΙΟ πρόγραμμα, άλλος «μοιραστής
 *            δουλειάς» (δες par.h)
 *   -p threads: πόσα νήματα (στη σειριακή αγνοείται· στην OpenCilk μαζί με CILK_NWORKERS)
 *   -L depth  : βάθος του quadtree (φύλλα 2^L x 2^L)· αν λείπει, διαλέγεται από το n
 *   -t theta  : γωνία ανοίγματος του Barnes-Hut· αν λείπει, από το <graph>-Y0.mat (0.5)
 *   -r reps   : κάθε φάση τρέχει reps φορές και κρατάμε τον ΔΙΑΜΕΣΟ χρόνο (προεπιλογή 1)
 *   --save    : γράφει results/<graph>.mat (beta, Fattr, Frep, Z)
 *   --agree   : συγκρίνει τα αποτελέσματα με το results/<graph>.mat της σειριακής
 *   --direct  : τρέχει και την άπωση απευθείας, O(n^2) (μόνο για μικρούς γράφους, π.χ. k49)
 *
 * Η τελευταία γραμμή που τυπώνει αρχίζει με "csv," και έχει όλους τους χρόνους· από αυτή
 * τη γραμμή διαβάζουν τα scripts των μετρήσεων (scripts/measure.sh).
 *
 * Πώς διαβάζεται: το main() στο τέλος του αρχείου είναι ο «πίνακας περιεχομένων»
 * (φάσεις 1-5 με τη σειρά). Οι βοηθητικές συναρτήσεις πάνω από αυτό κάνουν τους ελέγχους
 * και τις εκτυπώσεις, για να μη γεμίζουν το main.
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

/* ======================= Οι επιλογές της γραμμής εντολών ======================= */

typedef struct {
  const char *base;   /* "data/k49_norm_10NN" */
  const char *name;   /* "k49_norm_10NN" (για τα αρχεία στο results/) */
  int p, L, reps;     /* νήματα, βάθος δέντρου, επαναλήψεις (0 = προεπιλογή) */
  double theta;       /* -1 = από το <graph>-Y0.mat */
  int save, agree, direct;
} opts_t;

static int parse_args(int argc, char **argv, opts_t *o) {
  *o = (opts_t){ NULL, NULL, 0, 0, 1, -1, 0, 0, 0 };
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "--direct")) o->direct = 1;
    else if (!strcmp(argv[a], "--save")) o->save = 1;
    else if (!strcmp(argv[a], "--agree")) o->agree = 1;
    else if (!strcmp(argv[a], "-p") && a + 1 < argc) o->p = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-L") && a + 1 < argc) o->L = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-t") && a + 1 < argc) o->theta = atof(argv[++a]);
    else if (!strcmp(argv[a], "-r") && a + 1 < argc) o->reps = atoi(argv[++a]);
    else if (!o->base) o->base = argv[a];
    else return -1;                                   /* περίσσιο όρισμα */
  }
  if (!o->base || o->L < 0 || o->L > QT_MAXDEPTH || o->reps < 1 || o->reps > MAXREP) {
    fprintf(stderr, "usage: %s data/<graph> [-p threads] [-L depth (1..%d)] [-t theta] "
            "[-r reps (1..%d)] [--save] [--agree] [--direct]\n", argv[0], QT_MAXDEPTH, MAXREP);
    return -1;
  }
  o->name = strrchr(o->base, '/') ? strrchr(o->base, '/') + 1 : o->base;
  return 0;
}

/* ======================= Χρόνος ======================= */

/* Ρολόι τοίχου σε δευτερόλεπτα. */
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

/* ======================= Σφάλματα ======================= */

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

/* ======================= Έλεγχοι και εκτυπώσεις ανά φάση ======================= */

/* Το compute_P ψάχνει δυαδικά μέσα σε κάθε κομμάτι του row: πρέπει να είναι ταξινομημένα. */
static int check_sorted(const graph_t *W) {
  for (int64_t j = 0; j < W->n; j++)
    for (int64_t k = W->colptr[j] + 1; k < W->colptr[j + 1]; k++)
      if (W->row[k - 1] >= W->row[k]) {
        fprintf(stderr, "column %lld is not sorted\n", (long long)j);
        return -1;
      }
  return 0;
}

/* Φάση 1: άθροισμα P (πρέπει 1), beta σε σχέση με το ref, στατιστικά διχοτόμησης. */
static void report_P(const graph_t *W, const double *beta, const double *P, const pstats_t *st,
                     const ref_t *R, double t) {
  double sumP = 0;
  for (int64_t k = 0; k < W->nnz; k++) sumP += P[k];
  int64_t mismatch = 0;  /* κόμβοι όπου ο ένας λέει «ομοιόμορφη» και ο άλλος όχι */
  for (int64_t i = 0; i < W->n; i++) mismatch += (beta[i] > 0) != (R->beta[i] > 0);
  printf("[P]     %.4f s | sum P - 1 = %.2e | max|beta - ref| = %.2e | uniform mismatch = %lld\n",
         t, sumP - 1, max_abs_diff(beta, R->beta, W->n), (long long)mismatch);
  printf("        bisection: %lld nodes, %.1f steps on average, max %d, %lld hit the cap\n",
         (long long)st->nbisect, st->nbisect ? (double)st->iters_total / st->nbisect : 0.0,
         st->iters_max, (long long)st->nmaxed);
}

/* Φάση 2: F_attr σε σχέση με το ref, και Σ_i F_attr_i = 0 (κάθε ακμή τραβάει τα δύο άκρα
 * αντίθετα, άρα οι δυνάμεις αθροίζουν σε μηδέν). */
static void report_attr(int64_t n, const double *Fattr, const ref_t *R, double t) {
  double sx = 0, sy = 0;
  for (int64_t i = 0; i < n; i++) { sx += Fattr[2 * i]; sy += Fattr[2 * i + 1]; }
  printf("[attr]  %.4f s | rel err = %.2e | max abs err = %.2e | sum = (%.1e, %.1e)\n",
         t, rel_err(Fattr, R->Fattr, 2 * n), max_abs_diff(Fattr, R->Fattr, 2 * n), sx, sy);
}

/* Φάσεις 3-4: πόσο γεμάτα είναι τα φύλλα, σε ΚΑΘΕ επίπεδο τα N αθροίζουν σε n,
 * και το κέντρο της ρίζας είναι ο μέσος όρος όλων των σημείων. */
static void report_tree(const qtree_t *T, const double *Y, double tT, double tC) {
  int L = T->L;
  int64_t n = T->n, G = (int64_t)1 << L, occupied = 0, maxleaf = 0;
  for (int64_t f = 0; f < G * G; f++) {
    int64_t c = T->cnt[qt_cell(L, 0, 0) + f];
    if (c > 0) occupied++;
    if (c > maxleaf) maxleaf = c;
  }
  int bad_levels = 0;
  for (int l = 0; l <= L; l++) {
    int64_t sum = 0, g = (int64_t)1 << l;
    for (int64_t c = 0; c < g * g; c++) sum += T->cnt[qt_cell(l, 0, 0) + c];
    bad_levels += (sum != n);
  }
  double mx = 0, my = 0;
  for (int64_t i = 0; i < n; i++) { mx += Y[2 * i]; my += Y[2 * i + 1]; }
  mx /= n;
  my /= n;
  printf("[tree]  %.4f s | %lld x %lld leaves | occupied %lld (%.1f%%), "
         "%.1f points per occupied leaf, max %lld\n",
         tT, (long long)G, (long long)G, (long long)occupied, 100.0 * occupied / (G * G),
         (double)n / occupied, (long long)maxleaf);
  printf("[cm]    %.4f s | root N = %lld | levels with wrong total = %d | root center err = %.1e\n",
         tC, (long long)T->cnt[0], bad_levels, fmax(fabs(T->cm[0] - mx), fabs(T->cm[1] - my)));
}

/* Φάση 5: F_rep και Z σε σχέση με το ref (εκεί υπολογίστηκαν με theta = 0.1, σχεδόν ακριβή). */
static void report_walk(int64_t n, const double *Frep, double Z, int64_t visits, const ref_t *R,
                        double t) {
  printf("[walk]  %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e | "
         "%.1f cells per point\n", t, rel_err(Frep, R->Frep, 2 * n), Z,
         fabs(Z - R->Z) / R->Z, (double)visits / n);
}

/* Η κλίση 4 (F_attr - F_rep), σε σχέση με την κλίση που βγαίνει από το ref. */
static void report_grad(int64_t n, const double *Fattr, const double *Frep, const ref_t *R,
                        double total) {
  double *grad = malloc(2 * n * sizeof *grad), *gref = malloc(2 * n * sizeof *gref);
  for (int64_t k = 0; k < 2 * n; k++) {
    grad[k] = 4.0 * (Fattr[k] - Frep[k]);
    gref[k] = 4.0 * (R->Fattr[k] - R->Frep[k]);
  }
  printf("[grad]  rel err = %.2e | total time (P + attr + tree + cm + walk) = %.4f s\n",
         rel_err(grad, gref, 2 * n), total);
  free(grad);
  free(gref);
}

/* «All four must agree» (εκφώνηση): σύγκριση με το results/<graph>.mat της σειριακής. */
static int check_agree(const char *name, int64_t n, const double *beta, const double *Fattr,
                       const double *Frep, double Z) {
  char path[4096];
  snprintf(path, sizeof path, "results/%s.mat", name);
  double *b2 = malloc(n * sizeof *b2), *fa2 = malloc(2 * n * sizeof *fa2),
         *fr2 = malloc(2 * n * sizeof *fr2), Z2;
  if (load_results(path, n, b2, fa2, fr2, &Z2)) {
    fprintf(stderr, "cannot read %s (run the sequential version with --save first)\n", path);
    return -1;
  }
  double eb = max_abs_diff(beta, b2, n), ea = max_abs_diff(Fattr, fa2, 2 * n),
         er = max_abs_diff(Frep, fr2, 2 * n), ez = fabs(Z - Z2);
  printf("[agree] vs %s: max |diff| beta %.1e, Fattr %.1e, Frep %.1e, Z %.1e%s\n", path, eb, ea,
         er, ez, (eb == 0 && ea == 0 && er == 0 && ez == 0) ? "  -> IDENTICAL" : "");
  free(b2); free(fa2); free(fr2);
  return 0;
}

/* ======================= Το πρόγραμμα ======================= */

int main(int argc, char **argv) {
  opts_t o;
  if (parse_args(argc, argv, &o)) return 1;
  par_init(o.p);                     /* φτιάχνει (και «ζεσταίνει») τα νήματα του μοντέλου */

  /* ---- Διάβασμα: γράφος W, σημεία Y0, τιμές αναφοράς ---- */
  graph_t W; state_t S; ref_t R;
  if (read_graph(o.base, &W) || read_state(o.base, &S) || read_ref(o.base, &R)) return 1;
  if (S.n != W.n || R.n != W.n) { fprintf(stderr, "sizes do not match\n"); return 1; }
  if (check_sorted(&W)) return 1;
  int64_t n = W.n;
  int L = o.L ? o.L : qt_default_depth(n);
  double theta = o.theta >= 0 ? o.theta : S.theta;
  printf("%s [%s, %d thread(s)]: n = %lld, nnz = %lld, u = %g, theta = %g, L = %d, reps = %d\n",
         o.name, par_name(), par_threads(), (long long)n, (long long)W.nnz, S.u, theta, L, o.reps);

  double *beta = malloc(n * sizeof *beta);
  double *P = malloc(W.nnz * sizeof *P);
  double *Fattr = malloc(2 * n * sizeof *Fattr);
  double *Frep = malloc(2 * n * sizeof *Frep);
  double tm[MAXREP], t0;             /* οι χρόνοι των επαναλήψεων μιας φάσης */

  /* ---- Φάση 1: ο πίνακας P (p.c) ---- */
  pstats_t st;
  for (int r = 0; r < o.reps; r++) {
    t0 = now();
    compute_P(&W, S.u, beta, P, &st);
    tm[r] = now() - t0;
  }
  double tP = median(tm, o.reps);
  report_P(&W, beta, P, &st, &R, tP);

  /* ---- Φάση 2: η έλξη (attr.c) ---- */
  for (int r = 0; r < o.reps; r++) {
    t0 = now();
    compute_attr(&W, P, S.Y0, Fattr);
    tm[r] = now() - t0;
  }
  double tA = median(tm, o.reps);
  report_attr(n, Fattr, &R, tA);

  /* ---- Φάση 3: κατασκευή του quadtree (quadtree.c) ---- */
  qtree_t T;
  for (int r = 0; r < o.reps; r++) {
    if (r > 0) qt_free(&T);          /* το δέντρο της προηγούμενης επανάληψης (εκτός χρόνου) */
    t0 = now();
    qt_build(&T, n, S.Y0, L);
    tm[r] = now() - t0;
  }
  double tT = median(tm, o.reps);

  /* ---- Φάση 4: κέντρα μάζας (quadtree.c) ---- */
  for (int r = 0; r < o.reps; r++) {
    t0 = now();
    qt_centers(&T);
    tm[r] = now() - t0;
  }
  double tC = median(tm, o.reps);
  report_tree(&T, S.Y0, tT, tC);

  /* ---- Φάση 5: η διαδρομή Barnes-Hut, F_rep και Z (bh.c) ---- */
  int64_t visits = 0;
  double Z = 0;
  for (int r = 0; r < o.reps; r++) {
    t0 = now();
    Z = compute_rep_bh(&T, theta, Frep, &visits);
    tm[r] = now() - t0;
  }
  double tW = median(tm, o.reps);
  report_walk(n, Frep, Z, visits, &R, tW);

  /* ---- Η κλίση 4 (F_attr - F_rep) και ο συνολικός χρόνος ---- */
  double total = tP + tA + tT + tC + tW;
  report_grad(n, Fattr, Frep, &R, total);

  /* ---- Προαιρετικά: αποθήκευση, σύγκριση με τη σειριακή, άπωση απευθείας ---- */
  if (o.save) {
    char path[4096];
    mkdir("results", 0755);          /* αν υπάρχει ήδη, απλώς αποτυγχάνει: δεν πειράζει */
    snprintf(path, sizeof path, "results/%s.mat", o.name);
    if (save_results(path, n, beta, Fattr, Frep, Z)) return 1;
    printf("[save]  %s (written and read back OK)\n", path);
  }
  if (o.agree && check_agree(o.name, n, beta, Fattr, Frep, Z)) return 1;

  double tD = 0;                     /* άπωση απευθείας, O(n^2) (rep_direct.c) */
  if (o.direct) {
    double *Fd = malloc(2 * n * sizeof *Fd), Zd = 0;
    for (int r = 0; r < o.reps; r++) {
      t0 = now();
      Zd = compute_rep_direct(n, S.Y0, Fd);
      tm[r] = now() - t0;
    }
    tD = median(tm, o.reps);
    printf("[direct] %.4f s | Frep rel err = %.2e | Z = %.10g, rel err = %.2e\n",
           tD, rel_err(Fd, R.Frep, 2 * n), Zd, fabs(Zd - R.Z) / R.Z);
    printf("         Barnes-Hut vs direct: Frep rel err = %.2e, Z rel err = %.2e, "
           "Barnes-Hut is %.1fx faster (tree + cm + walk)\n",
           rel_err(Frep, Fd, 2 * n), fabs(Z - Zd) / Zd, tD / (tT + tC + tW));
    free(Fd);
  }

  /* Μία γραμμή με όλα, για τα scripts:
   * csv,graph,version,threads,n,nnz,L,theta,reps,P,attr,tree,cm,walk,total,direct */
  printf("csv,%s,%s,%d,%lld,%lld,%d,%g,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", o.name,
         par_name(), par_threads(), (long long)n, (long long)W.nnz, L, theta, o.reps, tP, tA, tT,
         tC, tW, total, tD);

  qt_free(&T);
  free(beta); free(P); free(Fattr); free(Frep);
  free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
  return 0;
}
