/* src/attr.c -- Βήμα 3: η έλξη (οδηγός Μέρος Γ, εκφώνηση "Attraction: a sparse x dense product").
 *
 *   F_attr_i = Σ_{j γείτονας του i}  p_ij * (1 + d_ij^2)^{-1} * (y_i - y_j)
 *
 * Είναι ένα γινόμενο αραιού πίνακα (A_ij = p_ij * k_ij, με το μοτίβο του P) επί πυκνού (Y, n x 2).
 * Το A δεν το αποθηκεύουμε: κάθε στοιχείο του υπολογίζεται τη στιγμή που χρειάζεται.
 * Κόστος: ένα πέρασμα πάνω στις nnz ακμές.
 */
#include "tsne.h"

void compute_attr(const graph_t *W, const double *P, const double *Y, double *Fattr) {
  for (int64_t i = 0; i < W->n; i++) {
    double yix = Y[2 * i], yiy = Y[2 * i + 1];
    double fx = 0, fy = 0;
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
      int64_t j = W->row[k];
      double dx = yix - Y[2 * j], dy = yiy - Y[2 * j + 1];
      double a = P[k] / (1.0 + dx * dx + dy * dy);   /* A_ij = p_ij * k_ij */
      fx += a * dx;
      fy += a * dy;
    }
    Fattr[2 * i] = fx;        /* κάθε i γράφει μόνο τη δική του θέση: */
    Fattr[2 * i + 1] = fy;    /* καλό για το παράλληλο (καμία σύγκρουση) */
  }
}
