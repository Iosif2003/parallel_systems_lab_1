/* src/test_small.c -- έλεγχοι με το χέρι σε μικρά παραδείγματα του οδηγού.
 *   - ο γράφος των 4 κόμβων (τρίγωνο 0-1-2 και ουρά 2-3, όλα τα βάρη 1, οδηγός §4)
 *   - ο κόμβος του §6 με βάρη 1.0, 0.8, 0.5, 0.2 και στόχο perplexity 2 (οδηγός §8)
 * Μεταγλώττιση και τρέξιμο:  make test_small && ./test_small
 */
#include <math.h>
#include <stdio.h>
#include "tsne.h"

static int fails = 0;
static void check(const char *what, double got, double want, double tol) {
  int ok = fabs(got - want) <= tol;
  if (!ok) fails++;
  printf("  %-28s %10.5f   (αναμενόμενο %10.5f)  %s\n", what, got, want, ok ? "OK" : "<-- ΛΑΘΟΣ");
}

int main(void) {
  /* CSC: οι γείτονες του κόμβου j είναι τα row[k], για k από colptr[j] ως colptr[j+1]-1 */
  int64_t colptr[] = {0, 2, 4, 7, 8};
  int64_t row[]    = {1, 2,   0, 2,   0, 1, 3,   2};
  double  val[]    = {1, 1,   1, 1,   1, 1, 1,   1};
  graph_t W = { .n = 4, .nnz = 8, .colptr = colptr, .row = row, .val = val, .label = NULL };

  printf("Βήμα 1: οι γείτονες κάθε κόμβου\n");
  for (int64_t j = 0; j < W.n; j++) {
    printf("  %lld:", (long long)j);
    for (int64_t l = W.colptr[j]; l < W.colptr[j + 1]; l++)
      printf(" %lld", (long long)W.row[l]);
    printf("\n");
  }

  /* ---- Βήμα 2α-β: ο πίνακας P στον μικρό γράφο (οδηγός §9) ---- */
  printf("\nΒήμα 2: P στον γράφο των 4 κόμβων\n");
  double beta[4], P[8];
  compute_P(&W, 10.0, beta, P, NULL);
  const double expect[8] = {0.125, 0.10417, 0.125, 0.10417, 0.10417, 0.10417, 0.16667, 0.16667};
  double sum = 0;
  for (int64_t i = 0; i < W.n; i++)
    for (int64_t k = W.colptr[i]; k < W.colptr[i + 1]; k++) {
      char what[64];
      snprintf(what, sizeof what, "P[%lld]  (i=%lld, j=%lld)", (long long)k, (long long)i, (long long)W.row[k]);
      check(what, P[k], expect[k], 1e-5);
      sum += P[k];
    }
  check("άθροισμα P", sum, 1.0, 1e-12);
  for (int i = 0; i < 4; i++) check("beta (ομοιόμορφη -> 0)", beta[i], 0.0, 0.0);

  /* ---- Βήμα 2γ: διχοτόμηση στον κόμβο του §6, στόχος perplexity 2 (οδηγός §8) ---- */
  printf("\nΒήμα 2γ: διχοτόμηση, βάρη 1.0 0.8 0.5 0.2, στόχος perplexity 2\n");
  double w4[4] = {1.0, 0.8, 0.5, 0.2}, p4[4];
  int it;
  double b = row_probs(w4, 4, 2.0, p4, &it);
  check("beta*", b, 4.6318, 1e-3);
  const double pexp[4] = {0.716, 0.255, 0.029, 0.000};
  double H = 0;
  for (int t = 0; t < 4; t++) {
    char what[32];
    snprintf(what, sizeof what, "p[%d]", t);
    check(what, p4[t], pexp[t], 1e-3);
    if (p4[t] > 0) H -= p4[t] * log(p4[t]);
  }
  check("perplexity e^H", exp(H), 2.0, 1e-4);
  printf("  βήματα διχοτόμησης: %d\n", it);

  /* ---- Βήμα 3: έλξη στον μικρό γράφο, σημεία (0,0) (1,0) (0,1) (2,2) (οδηγός §10-11) ---- */
  printf("\nΒήμα 3: F_attr στον γράφο των 4 κόμβων\n");
  double Y[8] = {0, 0,   1, 0,   0, 1,   2, 2};
  double Fa[8];
  compute_attr(&W, P, Y, Fa);
  const double faexp[8] = {-0.0625, -0.0521,   0.0972, -0.0347,   -0.0903, 0.0590,   0.0556, 0.0278};
  for (int t = 0; t < 8; t++) {
    char what[32];
    snprintf(what, sizeof what, "F_attr[%d].%c", t / 2, t % 2 ? 'y' : 'x');
    check(what, Fa[t], faexp[t], 1e-4);
  }

  /* ---- Βήμα 4: άπωση απευθείας στα ίδια 4 σημεία (οδηγός §12) ---- */
  printf("\nΒήμα 4: F_rep και Z απευθείας, στα 4 σημεία\n");
  double Fr[8];
  double Z = compute_rep_direct(4, Y, Fr);
  check("Z", Z, 3.5556, 1e-4);
  const double frexp[8] = {-0.0773, -0.0773,   0.0938, -0.0469,   -0.0469, 0.0938,   0.0304, 0.0304};
  for (int t = 0; t < 8; t++) {
    char what[32];
    snprintf(what, sizeof what, "F_rep[%d].%c", t / 2, t % 2 ? 'y' : 'x');
    check(what, Fr[t], frexp[t], 1e-4);
  }

  /* ---- Βήμα 5: quadtree βάθους 2 στα ίδια 4 σημεία ----
   * Τετράγωνο-ρίζα [0,2] x [0,2]. Επίπεδο 1: κελιά πλευράς 1, ένα σημείο στο καθένα.
   * Επίπεδο 2 (φύλλα 4x4, πλευρά 0.5): (0,0) στο φύλλο 0, (1,0) στο 2, (0,1) στο 8, (2,2) στο 15. */
  printf("\nΒήμα 5: quadtree με L = 2 στα 4 σημεία\n");
  qtree_t T;
  qt_build(&T, 4, Y, 2);
  qt_centers(&T);
  check("ρίζα: N", T.cnt[0], 4, 0);
  check("ρίζα: κέντρο x", T.cm[0], 0.75, 1e-12);
  check("ρίζα: κέντρο y", T.cm[1], 0.75, 1e-12);
  for (int b = 0; b < 2; b++)
    for (int a = 0; a < 2; a++) {
      int64_t c = qt_cell(1, a, b);
      int pt = a + 2 * b;   /* σε αυτά τα 4 σημεία, το κελί (a,b) του επιπέδου 1 έχει το σημείο a+2b */
      char what[48];
      snprintf(what, sizeof what, "επίπεδο 1 (%d,%d): N", a, b);
      check(what, T.cnt[c], 1, 0);
      snprintf(what, sizeof what, "επίπεδο 1 (%d,%d): κέντρο x", a, b);
      check(what, T.cm[2 * c], Y[2 * pt], 1e-12);
      snprintf(what, sizeof what, "επίπεδο 1 (%d,%d): κέντρο y", a, b);
      check(what, T.cm[2 * c + 1], Y[2 * pt + 1], 1e-12);
    }
  const int leafof[4] = {0, 2, 8, 15};
  for (int pt = 0; pt < 4; pt++) {
    char what[48];
    snprintf(what, sizeof what, "φύλλο %d: N (σημείο %d)", leafof[pt], pt);
    check(what, T.cnt[qt_cell(2, 0, 0) + leafof[pt]], 1, 0);
  }

  /* ---- Βήμα 6: Barnes-Hut με theta = 0: κανένα κελί δεν γίνεται δεκτό, όλα ανοίγουν
   *      ως τα φύλλα, άρα πρέπει να βγει ΑΚΡΙΒΩΣ η απευθείας (Fr, Z από το βήμα 4) ---- */
  printf("\nΒήμα 6: Barnes-Hut με theta = 0 (πρέπει = απευθείας)\n");
  double Fb[8];
  double Zb = compute_rep_bh(&T, 0.0, Fb, NULL);
  check("Z", Zb, Z, 1e-12);
  for (int t = 0; t < 8; t++) {
    char what[32];
    snprintf(what, sizeof what, "F_rep[%d].%c", t / 2, t % 2 ? 'y' : 'x');
    check(what, Fb[t], Fr[t], 1e-12);
  }
  qt_free(&T);

  printf("\n%s (%d λάθη)\n", fails ? "ΑΠΕΤΥΧΕ" : "ΟΛΑ ΣΩΣΤΑ", fails);
  return fails != 0;
}
