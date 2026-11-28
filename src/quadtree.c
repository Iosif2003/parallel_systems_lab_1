/* src/quadtree.c -- Βήμα 5: το quadtree σταθερού βάθους (εκφώνηση "Which quadtree", επιλογή "Fixed depth").
 *
 * Η ιδέα: παίρνουμε το τετράγωνο που χωράει όλα τα σημεία και το κόβουμε σαν σκακιέρα.
 *   επίπεδο 0: 1 κελί (όλο το τετράγωνο)
 *   επίπεδο 1: 2x2 κελιά
 *   επίπεδο l: 2^l x 2^l κελιά
 *   επίπεδο L: 2^L x 2^L κελιά = τα ΦΥΛΛΑ
 * Κάθε κελί (l, a, b) έχει 4 παιδιά στο επίπεδο l+1: (2a, 2b), (2a+1, 2b), (2a, 2b+1), (2a+1, 2b+1).
 * Κρατάμε ΟΛΑ τα επίπεδα, και τα άδεια κελιά (απλώς έχουν N = 0).
 *
 * Δύο φάσεις (η εκφώνηση θέλει χωριστό χρόνο για την καθεμία):
 *   qt_build   : σε ποιο φύλλο πέφτει κάθε σημείο + ταξινόμηση των σημείων ανά φύλλο (counting sort)
 *   qt_centers : N_cell και κέντρο μάζας κάθε κελιού, από τα φύλλα προς τη ρίζα
 */
#include "tsne.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int qt_default_depth(int64_t n) {
  /* Περίπου 4 σημεία ανά φύλλο αν ήταν ομοιόμορφα απλωμένα: 4^L ≈ n/4.
   * Τα σημεία είναι μαζεμένα σε νησάκια, οπότε στα ΓΕΜΑΤΑ φύλλα πέφτουν περισσότερα.
   * Είναι αφετηρία· το σωστό L το διαλέγουμε με μετρήσεις (βήμα 11). */
  int L = (int)lround(log((double)n / 4.0) / log(4.0));
  if (L < 1) L = 1;
  if (L > QT_MAXDEPTH) L = QT_MAXDEPTH;
  return L;
}

/* Σε ποιο φύλλο (αριθμός f = a + b * 2^L) πέφτει το σημείο (x, y). */
static int64_t leaf_of(const qtree_t *T, double x, double y) {
  int64_t G = (int64_t)1 << T->L;
  int64_t a = (int64_t)((x - T->x0) / T->side * G);
  int64_t b = (int64_t)((y - T->y0) / T->side * G);
  if (a >= G) a = G - 1;   /* το σημείο πάνω στη δεξιά/πάνω άκρη πάει στο τελευταίο κελί */
  if (b >= G) b = G - 1;
  if (a < 0) a = 0;
  if (b < 0) b = 0;
  return a + b * G;
}

void qt_build(qtree_t *T, int64_t n, const double *Y, int L) {
  T->L = L;
  T->n = n;

  /* (1) Το τετράγωνο-ρίζα: η μεγαλύτερη από τις δύο πλευρές του ορθογωνίου των σημείων. */
  double xmin = Y[0], xmax = Y[0], ymin = Y[1], ymax = Y[1];
  for (int64_t i = 1; i < n; i++) {
    xmin = fmin(xmin, Y[2 * i]);     xmax = fmax(xmax, Y[2 * i]);
    ymin = fmin(ymin, Y[2 * i + 1]); ymax = fmax(ymax, Y[2 * i + 1]);
  }
  T->x0 = xmin;
  T->y0 = ymin;
  T->side = fmax(xmax - xmin, ymax - ymin);
  if (T->side == 0) T->side = 1;     /* όλα τα σημεία στο ίδιο σημείο: οποιαδήποτε πλευρά κάνει */

  int64_t G = (int64_t)1 << L, nleaf = G * G;
  T->ncells = qt_cell(L + 1, 0, 0);  /* 1 + 4 + ... + 4^L = η αρχή του (ανύπαρκτου) επιπέδου L+1 */
  T->cnt   = calloc(T->ncells, sizeof *T->cnt);
  T->cm    = calloc(2 * T->ncells, sizeof *T->cm);
  T->start = malloc((nleaf + 1) * sizeof *T->start);
  T->perm  = malloc(n * sizeof *T->perm);
  T->Ys    = malloc(2 * n * sizeof *T->Ys);

  /* (2) Το φύλλο κάθε σημείου. */
  int64_t *leaf = malloc(n * sizeof *leaf);
  for (int64_t i = 0; i < n; i++) leaf[i] = leaf_of(T, Y[2 * i], Y[2 * i + 1]);

  /* (3) Counting sort: «μοίρασε τα σημεία σε κουτιά».
   *  α. μέτρα πόσα σημεία έχει κάθε φύλλο (γράφεται κατευθείαν στο N των φύλλων)
   *  β. αθροιστικά: το φύλλο f ξεκινάει στη θέση start[f] = πόσα σημεία έχουν τα φύλλα πριν από αυτό
   *  γ. βάλε κάθε σημείο στην επόμενη ελεύθερη θέση του φύλλου του */
  int64_t *lcnt = T->cnt + qt_cell(L, 0, 0);
  for (int64_t i = 0; i < n; i++) lcnt[leaf[i]]++;
  T->start[0] = 0;
  for (int64_t f = 0; f < nleaf; f++) T->start[f + 1] = T->start[f] + lcnt[f];
  int64_t *fill = malloc(nleaf * sizeof *fill);
  memcpy(fill, T->start, nleaf * sizeof *fill);
  for (int64_t i = 0; i < n; i++) {
    int64_t s = fill[leaf[i]]++;
    T->perm[s] = i;                  /* στη θέση s κάθεται το σημείο i */
    T->Ys[2 * s] = Y[2 * i];         /* αντίγραφο των συντεταγμένων με τη σειρά των φύλλων: */
    T->Ys[2 * s + 1] = Y[2 * i + 1]; /* τα σημεία ενός φύλλου είναι δίπλα-δίπλα στη μνήμη */
  }
  free(fill);
  free(leaf);
}

void qt_centers(qtree_t *T) {
  int L = T->L;
  int64_t G = (int64_t)1 << L;

  /* (1) Φύλλα: κέντρο μάζας = μέσος όρος των σημείων τους. (Το N το έγραψε ήδη το qt_build.) */
  for (int64_t f = 0; f < G * G; f++) {
    int64_t c = qt_cell(L, 0, 0) + f;
    double sx = 0, sy = 0;
    for (int64_t s = T->start[f]; s < T->start[f + 1]; s++) {
      sx += T->Ys[2 * s];
      sy += T->Ys[2 * s + 1];
    }
    if (T->cnt[c] > 0) {
      T->cm[2 * c] = sx / T->cnt[c];
      T->cm[2 * c + 1] = sy / T->cnt[c];
    }
  }

  /* (2) Από κάτω προς τα πάνω: κάθε κελί = τα 4 παιδιά του.
   *     N = άθροισμα των N τους, κέντρο = μέσος όρος των κέντρων τους με βάρος το N. */
  for (int l = L - 1; l >= 0; l--) {
    int64_t g = (int64_t)1 << l;
    for (int64_t b = 0; b < g; b++)
      for (int64_t a = 0; a < g; a++) {
        int64_t c = qt_cell(l, a, b), N = 0;
        double sx = 0, sy = 0;
        for (int db = 0; db < 2; db++)
          for (int da = 0; da < 2; da++) {
            int64_t ch = qt_cell(l + 1, 2 * a + da, 2 * b + db);
            N += T->cnt[ch];
            sx += T->cnt[ch] * T->cm[2 * ch];
            sy += T->cnt[ch] * T->cm[2 * ch + 1];
          }
        T->cnt[c] = N;
        if (N > 0) {
          T->cm[2 * c] = sx / N;
          T->cm[2 * c + 1] = sy / N;
        }
      }
  }
}

void qt_free(qtree_t *T) {
  free(T->cnt); free(T->cm); free(T->start); free(T->perm); free(T->Ys);
}
