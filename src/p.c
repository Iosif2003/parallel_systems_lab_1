/* src/p.c -- Βήμα 2: ο πίνακας P (οδηγός §6-9, εκφώνηση "From the graph to probabilities").
 *
 * Δύο κομμάτια:
 *   (α) για κάθε κόμβο i, η «γνώμη» του p_{j|i} για κάθε γείτονα j:
 *       ομοιόμορφη (1/d) αν d <= u ή αν όλα τα βάρη του είναι ίσα, αλλιώς με διχοτόμηση στο beta_i.
 *   (β) συμμετρικοποίηση: P[k] = (p_{j|i} + p_{i|j}) / (2n), όπου η p_{i|j} βρίσκεται
 *       στο κομμάτι του j, στη θέση m όπου row[m] == i.
 */
#include "tsne.h"
#include "par.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define TOL     1e-5   /* ανοχή στην εντροπία: |H - log min(u,d)| < TOL (εκφώνηση) */
#define MAXITER 100    /* όριο βημάτων διχοτόμησης (οδηγός §8: χρειάζεται για ισοπαλίες στο μέγιστο) */

/* Εντροπία της γραμμής για δοκιμαστικό beta b, όταν ξέρουμε τα logr[t] = log(w_t / wmax) <= 0.
 *   e_t = (w_t/wmax)^b = exp(b * logr_t)    (<= 1, άρα δεν υπερχειλίζει)
 *   S   = Σ e_t                             (>= 1, γιατί ο μεγαλύτερος όρος είναι ακριβώς 1)
 *   p_t = e_t / S,  log p_t = b*logr_t - log S
 *   H   = -Σ p_t log p_t = log S - b * (Σ e_t logr_t) / S
 * Δεν παίρνουμε ποτέ log(p), άρα δεν υπάρχει πρόβλημα 0*log 0. */
static double entropy(const double *logr, int64_t d, double b) {
  double S = 0, Sl = 0;
  for (int64_t t = 0; t < d; t++) {
    double e = exp(b * logr[t]);
    S += e;
    Sl += e * logr[t];
  }
  return log(S) - b * Sl / S;
}

double row_probs(const double *val, int64_t d, double u, double *p, int *iters) {
  *iters = 0;
  double wmin = val[0], wmax = val[0];
  for (int64_t t = 1; t < d; t++) {
    if (val[t] < wmin) wmin = val[t];
    if (val[t] > wmax) wmax = val[t];
  }

  /* Ομοιόμορφη γραμμή: λίγοι γείτονες (d <= u) ή όλοι ίσοι. Τότε beta = 0. */
  if ((double)d <= u || wmin == wmax) {
    for (int64_t t = 0; t < d; t++) p[t] = 1.0 / d;
    return 0.0;
  }

  /* Δανειζόμαστε τον πίνακα p για να κρατήσουμε τα log(w/wmax): ένα log ανά γείτονα μία φορά,
   * και μετά σε κάθε βήμα μόνο ένα exp ανά γείτονα (οδηγός §8, «πιο γρήγορη διχοτόμηση»). */
  double *logr = p;
  for (int64_t t = 0; t < d; t++) logr[t] = log(val[t] / wmax);

  double target = log(u);          /* εδώ d > u, άρα min(u, d) = u */
  double lo = 0, hi = INFINITY, b = 1;
  int it = 0;
  while (it < MAXITER) {
    it++;
    double H = entropy(logr, d, b);
    if (fabs(H - target) < TOL) break;
    if (H > target) {              /* ακόμα πολύ «απλωμένη»: μεγάλωσε το beta */
      lo = b;
      b = isinf(hi) ? 2 * b : (lo + hi) / 2;   /* χωρίς άνω όριο ακόμα: διπλασίασε */
    } else {                       /* πολύ «οξεία»: μίκρυνε το beta */
      hi = b;
      b = (lo + hi) / 2;
    }
  }
  *iters = it;

  /* Οι πιθανότητες στο τελικό beta, γραμμένες πάνω στα logr. */
  double S = 0;
  for (int64_t t = 0; t < d; t++) S += exp(b * logr[t]);
  for (int64_t t = 0; t < d; t++) p[t] = exp(b * logr[t]) / S;
  return b;
}

/* Η θέση m στο κομμάτι [a, b) όπου row[m] == key. Τα row μέσα σε κάθε κομμάτι είναι
 * ταξινομημένα (έτσι αποθηκεύει η MATLAB τους αραιούς πίνακες· το main το ελέγχει),
 * οπότε ψάχνουμε δυαδικά: log(d) βήματα αντί για d. */
static int64_t find_pos(const int64_t *row, int64_t a, int64_t b, int64_t key) {
  while (a < b) {
    int64_t mid = a + (b - a) / 2;
    if (row[mid] < key) a = mid + 1;
    else b = mid;
  }
  return a;  /* ο καλών ελέγχει ότι row[a] == key */
}

/* ---- Παράλληλα: κάθε κομμάτι = κόμβοι a..b-1. Κάθε κόμβος γράφει ΜΟΝΟ στις δικές του θέσεις
 *      (beta[i], pc[k] και P[k] για k στο κομμάτι του), άρα κανένα νήμα δεν πατάει σε άλλο. ---- */
#define CH_NODES 256   /* κόμβοι ανά κομμάτι */

typedef struct {
  const graph_t *W;
  double u, *beta, *pc, *P;
  pstats_t *part;      /* ένα pstats_t ανά κομμάτι: τα στατιστικά αθροίζονται στο τέλος */
} pctx_t;

/* (α) η γνώμη του καθενός, για τους κόμβους a..b-1 */
static void rows_body(void *v, int64_t a, int64_t b) {
  pctx_t *c = v;
  const graph_t *W = c->W;
  pstats_t s = {0, 0, 0, 0};
  for (int64_t i = a; i < b; i++) {
    int64_t k0 = W->colptr[i], d = W->colptr[i + 1] - k0;
    int it;
    c->beta[i] = row_probs(W->val + k0, d, c->u, c->pc + k0, &it);
    if (it > 0) {
      s.nbisect++;
      s.iters_total += it;
      if (it > s.iters_max) s.iters_max = it;
      if (it == MAXITER) s.nmaxed++;
    }
  }
  c->part[a / CH_NODES] = s;
}

/* (β) μέσος όρος των δύο γνωμών, για τις ακμές των κόμβων a..b-1.
 *     Διαβάζει pc από ΑΛΛΟΥΣ κόμβους (pc[m]), γι' αυτό τρέχει μόνο αφού τελειώσει ΟΛΟ το (α). */
static void sym_body(void *v, int64_t a, int64_t b) {
  pctx_t *c = v;
  const graph_t *W = c->W;
  for (int64_t i = a; i < b; i++) {
    for (int64_t k = W->colptr[i]; k < W->colptr[i + 1]; k++) {
      int64_t j = W->row[k];
      int64_t m = find_pos(W->row, W->colptr[j], W->colptr[j + 1], i);
      if (m >= W->colptr[j + 1] || W->row[m] != i) {
        fprintf(stderr, "compute_P: η ακμή %lld-%lld δεν έχει αντίστροφη (ο W δεν είναι συμμετρικός)\n",
                (long long)i, (long long)j);
        exit(1);
      }
      c->P[k] = (c->pc[k] + c->pc[m]) / (2.0 * W->n);
    }
  }
}

void compute_P(const graph_t *W, double u, double *beta, double *P, pstats_t *st) {
  int64_t n = W->n, nch = par_nchunks(n, CH_NODES);
  pctx_t c = { W, u, beta, malloc(W->nnz * sizeof(double)), P, malloc(nch * sizeof(pstats_t)) };

  par_for(n, CH_NODES, rows_body, &c);   /* (α) */
  par_for(n, CH_NODES, sym_body, &c);    /* (β): το par_for του (α) έχει ήδη περιμένει όλους */

  pstats_t s = {0, 0, 0, 0};             /* τα στατιστικά των κομματιών, με τη σειρά */
  for (int64_t q = 0; q < nch; q++) {
    s.nbisect += c.part[q].nbisect;
    s.iters_total += c.part[q].iters_total;
    if (c.part[q].iters_max > s.iters_max) s.iters_max = c.part[q].iters_max;
    s.nmaxed += c.part[q].nmaxed;
  }
  free(c.pc);
  free(c.part);
  if (st) *st = s;
}
