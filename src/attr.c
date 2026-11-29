/* src/attr.c -- Βήμα 3: η έλξη (οδηγός Μέρος Γ, εκφώνηση "Attraction: a sparse x dense product").
 *
 *   F_attr_i = Σ_{j γείτονας του i}  p_ij * (1 + d_ij^2)^{-1} * (y_i - y_j)
 *
 * Είναι ένα γινόμενο αραιού πίνακα (A_ij = p_ij * k_ij, με το μοτίβο του P) επί πυκνού (Y, n x 2).
 * Το A δεν το αποθηκεύουμε: κάθε στοιχείο του υπολογίζεται τη στιγμή που χρειάζεται.
 * Κόστος: ένα πέρασμα πάνω στις nnz ακμές.
 *
 * Παράλληλα (βήμα 8): κάθε κομμάτι = κόμβοι a..b-1. Κάθε i γράφει μόνο το Fattr[2i], Fattr[2i+1],
 * άρα καμία σύγκρουση. Το κόστος ενός κόμβου είναι ανάλογο του βαθμού του (DBLP: 1 έως 3.299),
 * γι' αυτό τα κομμάτια μοιράζονται δυναμικά (par_omp.c).
 */
#include "tsne.h"
#include "par.h"

#define CH_NODES 256   /* κόμβοι ανά κομμάτι */

typedef struct { const graph_t *W; const double *P, *Y; double *F; } actx_t;

static void attr_body(void *v, int64_t a, int64_t b) {
  actx_t *c = v;
  const graph_t *W = c->W;
  const double *Y = c->Y;
  for (int64_t i = a; i < b; i++) {
    double yix = Y[2 * i], yiy = Y[2 * i + 1];
    double fx = 0, fy = 0;
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
      int64_t j = W->row[k];
      double dx = yix - Y[2 * j], dy = yiy - Y[2 * j + 1];
      double w = c->P[k] / (1.0 + dx * dx + dy * dy);   /* A_ij = p_ij * k_ij */
      fx += w * dx;
      fy += w * dy;
    }
    c->F[2 * i] = fx;
    c->F[2 * i + 1] = fy;
  }
}

void compute_attr(const graph_t *W, const double *P, const double *Y, double *Fattr) {
  actx_t c = { W, P, Y, Fattr };
  par_for(W->n, CH_NODES, attr_body, &c);
}
