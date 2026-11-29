/* src/rep_direct.c -- Βήμα 4: η άπωση απευθείας, O(n^2) (οδηγός Μέρος Δ).
 *
 *   k_ij      = (1 + d_ij^2)^{-1}
 *   Z         = Σ_{i} Σ_{j != i} k_ij                 (ΚΑΘΕ ζευγάρι μετράει δύο φορές: i-j και j-i)
 *   F_rep_i   = (1/Z) Σ_{j != i} k_ij^2 (y_i - y_j)
 *
 * Τη χρειαζόμαστε για δύο λόγους: (1) τη ζητάει η εκφώνηση για τον k49 (σύγκριση χρόνου
 * με το Barnes-Hut), (2) είναι η «ακριβής» απάντηση για να ελέγξουμε το Barnes-Hut.
 * Επιστρέφει το Z· το Frep (2*n) βγαίνει ήδη διαιρεμένο με το Z.
 *
 * Παράλληλα (βήμα 8): κάθε κομμάτι = σημεία i από a ως b-1· κάθε κομμάτι γράφει το δικό του
 * μερικό Z στο zpart[a / CH], και τα προσθέτουμε με τη σειρά στο τέλος.
 */
#include "tsne.h"
#include "par.h"
#include <stdlib.h>

#define CH_DIRECT 64   /* σημεία ανά κομμάτι (το καθένα κοστίζει n πράξεις) */

typedef struct { int64_t n; const double *Y; double *F, *zpart; } dctx_t;

static void direct_body(void *v, int64_t a, int64_t b) {
  dctx_t *c = v;
  const double *Y = c->Y;
  double z = 0;
  for (int64_t i = a; i < b; i++) {
    double yix = Y[2 * i], yiy = Y[2 * i + 1];
    double fx = 0, fy = 0, zi = 0;
    for (int64_t j = 0; j < c->n; j++) {
      if (j == i) continue;                 /* όχι ο εαυτός του */
      double dx = yix - Y[2 * j], dy = yiy - Y[2 * j + 1];
      double q = 1.0 / (1.0 + dx * dx + dy * dy);
      zi += q;                              /* η συμβολή του ζεύγους (i,j) στο Z */
      fx += q * q * dx;                     /* k^2 (y_i - y_j), χωρίς ακόμα το 1/Z */
      fy += q * q * dy;
    }
    c->F[2 * i] = fx;
    c->F[2 * i + 1] = fy;
    z += zi;
  }
  c->zpart[a / CH_DIRECT] = z;
}

double compute_rep_direct(int64_t n, const double *Y, double *Frep) {
  int64_t nch = par_nchunks(n, CH_DIRECT);
  dctx_t c = { n, Y, Frep, malloc(nch * sizeof(double)) };
  par_for(n, CH_DIRECT, direct_body, &c);
  double Z = 0;
  for (int64_t q = 0; q < nch; q++) Z += c.zpart[q];   /* με τη σειρά: ίδιο σε κάθε εκδοχή */
  free(c.zpart);
  for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= Z;     /* το Z το ξέρουμε μόνο στο τέλος */
  return Z;
}
