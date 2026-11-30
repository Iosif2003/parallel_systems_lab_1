/* src/bh.c -- Βήμα 6: η άπωση με Barnes-Hut (εκφώνηση "Repulsion: a quadtree and Barnes-Hut").
 *
 * Για κάθε σημείο i περπατάμε το δέντρο από τη ρίζα. Σε κάθε κελί:
 *   - άδειο (N = 0): τίποτα
 *   - αρκετά ΜΑΚΡΙΑ, δηλαδή r_cell / d < theta (r_cell = διαγώνιος του κελιού, d = απόσταση
 *     του y_i από το κέντρο μάζας): όλο το κελί μετράει σαν ΕΝΑ σημείο με βάρος N:
 *         Z     += N * q,              q = (1 + d^2)^{-1}
 *         F_i   += N * q^2 * (y_i - y_cell)
 *   - αλλιώς, αν είναι φύλλο: τα σημεία του ένα-ένα (εκτός από το ίδιο το i)
 *   - αλλιώς: «άνοιξέ» το και πήγαινε στα 4 παιδιά του
 * Στο τέλος διαιρούμε με το Z, όπως στην απευθείας.
 *
 * Το κελί που περιέχει το ίδιο το y_i δεν γίνεται ποτέ δεκτό: και το y_i και το κέντρο μάζας
 * είναι μέσα στο κελί, άρα d <= διαγώνιος, δηλαδή r/d >= 1 > theta. Γι' αυτό ο εαυτός
 * χρειάζεται εξαίρεση μόνο στα φύλλα.
 */
#include "tsne.h"
#include "par.h"
#include <stdlib.h>

typedef struct {
  const qtree_t *T;
  double th2;          /* theta^2 */
  int64_t i;           /* το σημείο που κάνει τη διαδρομή */
  double x, y;         /* οι συντεταγμένες του */
  double fx, fy, z;    /* τα αθροίσματα: δύναμη (χωρίς το 1/Z) και η συμβολή του στο Z */
  int64_t visits;      /* πόσα μη-άδεια κελιά επισκέφτηκε (για την αναφορά / την τάξη) */
} walk_t;

static void walk(walk_t *w, int l, int64_t a, int64_t b) {
  const qtree_t *T = w->T;
  int64_t c = qt_cell(l, a, b);
  int64_t N = T->cnt[c];
  if (N == 0) return;
  w->visits++;

  double dx = w->x - T->cm[2 * c], dy = w->y - T->cm[2 * c + 1];
  double d2 = dx * dx + dy * dy;
  double h = T->side / (double)((int64_t)1 << l);   /* πλευρά του κελιού στο επίπεδο l */
  double r2 = 2 * h * h;                            /* διαγώνιος^2 = h^2 + h^2 */

  if (r2 < w->th2 * d2) {          /* r/d < theta, χωρίς ρίζες και διαιρέσεις: r^2 < theta^2 d^2 */
    double q = 1.0 / (1.0 + d2);
    w->z += N * q;
    w->fx += N * q * q * dx;
    w->fy += N * q * q * dy;
    return;
  }

  if (l == T->L) {                 /* φύλλο που δεν είναι αρκετά μακριά: ένα-ένα */
    int64_t f = a + (b << l);
    for (int64_t s = T->start[f]; s < T->start[f + 1]; s++) {
      if (T->perm[s] == w->i) continue;            /* όχι ο εαυτός του */
      double ex = w->x - T->Ys[2 * s], ey = w->y - T->Ys[2 * s + 1];
      double q = 1.0 / (1.0 + ex * ex + ey * ey);
      w->z += q;
      w->fx += q * q * ex;
      w->fy += q * q * ey;
    }
    return;
  }

  for (int db = 0; db < 2; db++)   /* άνοιξε το κελί: τα 4 παιδιά του */
    for (int da = 0; da < 2; da++)
      walk(w, l + 1, 2 * a + da, 2 * b + db);
}

/* ---- Παράλληλα (βήμα 8): κάθε κομμάτι = θέσεις s από a ως b-1 (με τη σειρά των φύλλων).
 *      Κάθε σημείο κάνει τη δική του διαδρομή και γράφει μόνο το δικό του Frep· το δέντρο
 *      το διαβάζουν όλα, κανένα δεν το αλλάζει. Κάθε κομμάτι κρατάει το δικό του μερικό Z
 *      (και πλήθος επισκέψεων), και τα προσθέτουμε με τη σειρά στο τέλος. ---- */
#define CH_WALK 128    /* σημεία ανά κομμάτι */

typedef struct { const qtree_t *T; double theta; double *Frep, *zpart; int64_t *vpart; } bctx_t;

static void bh_body(void *v, int64_t a, int64_t b) {
  bctx_t *c = v;
  const qtree_t *T = c->T;
  double z = 0;
  int64_t vis = 0;
  /* Τα σημεία τα παίρνουμε με τη σειρά των φύλλων (s), όχι με τη σειρά 0..n-1:
   * διαδοχικά σημεία είναι γείτονες στο επίπεδο, κάνουν σχεδόν την ίδια διαδρομή,
   * και βρίσκουν τα ίδια κελιά ήδη στην cache. */
  for (int64_t s = a; s < b; s++) {
    walk_t w = { .T = T, .th2 = c->theta * c->theta,
                 .i = T->perm[s], .x = T->Ys[2 * s], .y = T->Ys[2 * s + 1] };  /* τα υπόλοιπα = 0 */
    walk(&w, 0, 0, 0);
    c->Frep[2 * w.i] = w.fx;       /* γράφουμε στη θέση του σημείου i, όχι του s */
    c->Frep[2 * w.i + 1] = w.fy;
    z += w.z;
    vis += w.visits;
  }
  c->zpart[a / CH_WALK] = z;
  c->vpart[a / CH_WALK] = vis;
}

double compute_rep_bh(const qtree_t *T, double theta, double *Frep, int64_t *visits) {
  int64_t nch = par_nchunks(T->n, CH_WALK);
  bctx_t c = { T, theta, Frep, malloc(nch * sizeof(double)), malloc(nch * sizeof(int64_t)) };
  par_for(T->n, CH_WALK, bh_body, &c);
  double Z = 0;
  int64_t vis = 0;
  for (int64_t q = 0; q < nch; q++) { Z += c.zpart[q]; vis += c.vpart[q]; }  /* με τη σειρά */
  free(c.zpart);
  free(c.vpart);
  for (int64_t k = 0; k < 2 * T->n; k++) Frep[k] /= Z;
  if (visits) *visits = vis;
  return Z;
}
