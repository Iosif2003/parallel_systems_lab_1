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
 *
 * Παράλληλα (βήμα 8): όλα είναι par_for πάνω σε σημεία ή σε κελιά. Τα δύο σημεία όπου
 * πολλά νήματα γράφουν στο ΙΔΙΟ μέρος (μέτρημα ανά φύλλο, επόμενη ελεύθερη θέση φύλλου)
 * γίνονται με atomic πρόσθεση. Για να μη μας αλλάξει η σειρά των σημείων μέσα στο φύλλο
 * (όποιο νήμα έφτασε πρώτο), στο τέλος ταξινομούμε κάθε φύλλο κατά αριθμό σημείου:
 * το δέντρο βγαίνει ΙΔΙΟ με του σειριακού, σε κάθε εκδοχή.
 */
#include "tsne.h"
#include "par.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define CH_PTS   16384  /* σημεία ανά κομμάτι (φτηνές πράξεις ανά σημείο: μεγάλα κομμάτια) */
#define CH_CELLS 1024   /* φύλλα ή κελιά ανά κομμάτι */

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

typedef struct {
  qtree_t *T;
  const double *Y;
  double *box;        /* min/max ανά κομμάτι: 4 τιμές (xmin, xmax, ymin, ymax) */
  int64_t *leaf;      /* leaf[i] = το φύλλο του σημείου i */
  int64_t *fill;      /* fill[f] = η επόμενη ελεύθερη θέση στο φύλλο f */
  int l;              /* για τα κέντρα: σε ποιο επίπεδο δουλεύουμε */
} qctx_t;

/* (1) min/max x και y των σημείων a..b-1 */
static void bbox_body(void *v, int64_t a, int64_t b) {
  qctx_t *c = v;
  const double *Y = c->Y;
  double xmin = Y[2 * a], xmax = Y[2 * a], ymin = Y[2 * a + 1], ymax = Y[2 * a + 1];
  for (int64_t i = a + 1; i < b; i++) {
    xmin = fmin(xmin, Y[2 * i]);     xmax = fmax(xmax, Y[2 * i]);
    ymin = fmin(ymin, Y[2 * i + 1]); ymax = fmax(ymax, Y[2 * i + 1]);
  }
  double *bx = c->box + 4 * (a / CH_PTS);
  bx[0] = xmin; bx[1] = xmax; bx[2] = ymin; bx[3] = ymax;
}

/* (2) + (3α) το φύλλο κάθε σημείου, και μέτρημα. Δύο νήματα μπορεί να μετράνε ταυτόχρονα
 * στο ίδιο φύλλο: με απλό ++ το ένα θα έσβηνε το +1 του άλλου, γι' αυτό atomic. */
static void leaf_body(void *v, int64_t a, int64_t b) {
  qctx_t *c = v;
  qtree_t *T = c->T;
  int64_t *lcnt = T->cnt + qt_cell(T->L, 0, 0);
  for (int64_t i = a; i < b; i++) {
    int64_t f = leaf_of(T, c->Y[2 * i], c->Y[2 * i + 1]);
    c->leaf[i] = f;
    __atomic_fetch_add(&lcnt[f], 1, __ATOMIC_RELAXED);
  }
}

/* (3γ) κάθε σημείο παίρνει την επόμενη ελεύθερη θέση του φύλλου του (πάλι atomic). */
static void place_body(void *v, int64_t a, int64_t b) {
  qctx_t *c = v;
  for (int64_t i = a; i < b; i++) {
    int64_t s = __atomic_fetch_add(&c->fill[c->leaf[i]], 1, __ATOMIC_RELAXED);
    c->T->perm[s] = i;
  }
}

/* (3δ) για τα φύλλα a..b-1: ταξινόμηση των σημείων του φύλλου κατά αριθμό (insertion sort:
 * λίγα σημεία ανά φύλλο), ώστε η σειρά να μην εξαρτάται από το ποιο νήμα έφτασε πρώτο,
 * και αντίγραφο των συντεταγμένων με αυτή τη σειρά. */
static void sort_body(void *v, int64_t a, int64_t b) {
  qctx_t *c = v;
  qtree_t *T = c->T;
  for (int64_t f = a; f < b; f++) {
    int64_t s0 = T->start[f], s1 = T->start[f + 1];
    for (int64_t s = s0 + 1; s < s1; s++) {
      int64_t x = T->perm[s], t = s;
      while (t > s0 && T->perm[t - 1] > x) { T->perm[t] = T->perm[t - 1]; t--; }
      T->perm[t] = x;
    }
    for (int64_t s = s0; s < s1; s++) {
      T->Ys[2 * s] = c->Y[2 * T->perm[s]];          /* τα σημεία ενός φύλλου είναι πλέον */
      T->Ys[2 * s + 1] = c->Y[2 * T->perm[s] + 1];  /* δίπλα-δίπλα στη μνήμη */
    }
  }
}

void qt_build(qtree_t *T, int64_t n, const double *Y, int L) {
  T->L = L;
  T->n = n;
  qctx_t c = { T, Y, NULL, NULL, NULL, 0 };

  /* (1) Το τετράγωνο-ρίζα: η μεγαλύτερη από τις δύο πλευρές του ορθογωνίου των σημείων.
   *     Κάθε κομμάτι βρίσκει τα δικά του min/max, και μετά τα συνδυάζουμε. */
  int64_t nch = par_nchunks(n, CH_PTS);
  c.box = malloc(4 * nch * sizeof(double));
  par_for(n, CH_PTS, bbox_body, &c);
  double xmin = c.box[0], xmax = c.box[1], ymin = c.box[2], ymax = c.box[3];
  for (int64_t q = 1; q < nch; q++) {
    xmin = fmin(xmin, c.box[4 * q]);     xmax = fmax(xmax, c.box[4 * q + 1]);
    ymin = fmin(ymin, c.box[4 * q + 2]); ymax = fmax(ymax, c.box[4 * q + 3]);
  }
  free(c.box);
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

  /* (2) + (3α) Το φύλλο κάθε σημείου και πόσα σημεία έχει κάθε φύλλο. */
  c.leaf = malloc(n * sizeof(int64_t));
  par_for(n, CH_PTS, leaf_body, &c);

  /* (3β) Αθροιστικά: το φύλλο f ξεκινάει στη θέση start[f] = πόσα σημεία έχουν τα φύλλα
   *      πριν από αυτό. Σειριακό: ένα πέρασμα στα 4^L φύλλα (ελάχιστο σε σχέση με τα υπόλοιπα). */
  int64_t *lcnt = T->cnt + qt_cell(L, 0, 0);
  T->start[0] = 0;
  for (int64_t f = 0; f < nleaf; f++) T->start[f + 1] = T->start[f] + lcnt[f];

  /* (3γ) Κάθε σημείο στη θέση του. */
  c.fill = malloc(nleaf * sizeof(int64_t));
  memcpy(c.fill, T->start, nleaf * sizeof(int64_t));
  par_for(n, CH_PTS, place_body, &c);

  /* (3δ) Σταθερή σειρά μέσα σε κάθε φύλλο + αντίγραφο συντεταγμένων. */
  par_for(nleaf, CH_CELLS, sort_body, &c);

  free(c.fill);
  free(c.leaf);
}

/* Κέντρα (1): για τα φύλλα a..b-1, μέσος όρος των σημείων τους. (Το N το έγραψε ήδη το qt_build.) */
static void cmleaf_body(void *v, int64_t a, int64_t b) {
  qtree_t *T = ((qctx_t *)v)->T;
  for (int64_t f = a; f < b; f++) {
    int64_t c = qt_cell(T->L, 0, 0) + f;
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
}

/* Κέντρα (2): για τα κελιά a..b-1 του επιπέδου l: N = άθροισμα των 4 παιδιών,
 * κέντρο = μέσος όρος των κέντρων τους με βάρος το N. */
static void cmlevel_body(void *v, int64_t a, int64_t b) {
  qctx_t *ctx = v;
  qtree_t *T = ctx->T;
  int l = ctx->l;
  int64_t g = (int64_t)1 << l;
  for (int64_t q = a; q < b; q++) {
    int64_t ax = q % g, by = q / g;      /* το κελί q του επιπέδου είναι το (ax, by) */
    int64_t c = qt_cell(l, ax, by), N = 0;
    double sx = 0, sy = 0;
    for (int db = 0; db < 2; db++)
      for (int da = 0; da < 2; da++) {
        int64_t ch = qt_cell(l + 1, 2 * ax + da, 2 * by + db);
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

void qt_centers(qtree_t *T) {
  int L = T->L;
  int64_t G = (int64_t)1 << L;
  qctx_t c = { T, NULL, NULL, NULL, NULL, 0 };
  par_for(G * G, CH_CELLS, cmleaf_body, &c);
  /* Από κάτω προς τα πάνω, ένα επίπεδο τη φορά: το επίπεδο l χρειάζεται ΤΕΛΕΙΩΜΕΝΟ το l+1,
   * και αυτό το εξασφαλίζει το par_for, που επιστρέφει μόνο όταν τελειώσουν όλα τα κομμάτια.
   * Τα μικρά επίπεδα (λίγα κελιά) βγαίνουν ένα κομμάτι και τρέχουν χωρίς νήματα. */
  for (int l = L - 1; l >= 0; l--) {
    int64_t g = (int64_t)1 << l;
    c.l = l;
    par_for(g * g, CH_CELLS, cmlevel_body, &c);
  }
}

void qt_free(qtree_t *T) {
  free(T->cnt); free(T->cm); free(T->start); free(T->perm); free(T->Ys);
}
