/* src/rep_direct.c -- Βήμα 4: η άπωση απευθείας, O(n^2) (οδηγός Μέρος Δ).
 *
 *   k_ij      = (1 + d_ij^2)^{-1}
 *   Z         = Σ_{i} Σ_{j != i} k_ij                 (ΚΑΘΕ ζευγάρι μετράει δύο φορές: i-j και j-i)
 *   F_rep_i   = (1/Z) Σ_{j != i} k_ij^2 (y_i - y_j)
 *
 * Τη χρειαζόμαστε για δύο λόγους: (1) τη ζητάει η εκφώνηση για τον k49 (σύγκριση χρόνου
 * με το Barnes-Hut), (2) είναι η «ακριβής» απάντηση για να ελέγξουμε το Barnes-Hut.
 * Επιστρέφει το Z· το Frep (2*n) βγαίνει ήδη διαιρεμένο με το Z.
 */
#include "tsne.h"

double compute_rep_direct(int64_t n, const double *Y, double *Frep) {
  double Z = 0;
  for (int64_t i = 0; i < n; i++) {
    double yix = Y[2 * i], yiy = Y[2 * i + 1];
    double fx = 0, fy = 0, zi = 0;
    for (int64_t j = 0; j < n; j++) {
      if (j == i) continue;                 /* όχι ο εαυτός του */
      double dx = yix - Y[2 * j], dy = yiy - Y[2 * j + 1];
      double q = 1.0 / (1.0 + dx * dx + dy * dy);
      zi += q;                              /* η συμβολή του ζεύγους (i,j) στο Z */
      fx += q * q * dx;                     /* k^2 (y_i - y_j), χωρίς ακόμα το 1/Z */
      fy += q * q * dy;
    }
    Frep[2 * i] = fx;
    Frep[2 * i + 1] = fy;
    Z += zi;
  }
  for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= Z;  /* το Z το ξέρουμε μόνο στο τέλος */
  return Z;
}
