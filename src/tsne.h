/* src/tsne.h -- οι συναρτήσεις της εργασίας, μία ανά φάση.
 * Σύμβαση για τα σημεία και τις δυνάμεις: πίνακας 2*n, το σημείο i είναι το (X[2*i], X[2*i+1]). */
#ifndef TSNE_H
#define TSNE_H
#include "../starter/data.h"

/* ---- Βήμα 2 (φάση 1): ο πίνακας P ---- */

/* Στατιστικά της διχοτόμησης, για την αναφορά (οδηγός §8, «Για την εργασία σου»). */
typedef struct {
  int64_t nbisect;      /* πόσοι κόμβοι χρειάστηκαν διχοτόμηση */
  int64_t iters_total;  /* σύνολο βημάτων όλων τους (μέσος όρος = iters_total / nbisect) */
  int     iters_max;    /* τα περισσότερα βήματα που έκανε ένας κόμβος */
  int64_t nmaxed;       /* πόσοι έφτασαν το όριο βημάτων χωρίς να πιάσουν την ανοχή */
} pstats_t;

/* Μία γραμμή: βάρη val[0..d-1] -> πιθανότητες p[0..d-1] με perplexity min(u, d).
 * Επιστρέφει το beta (0 αν η γραμμή είναι ομοιόμορφη) και στο *iters τα βήματα. */
double row_probs(const double *val, int64_t d, double u, double *p, int *iters);

/* Όλος ο γράφος. beta: n τιμές. P: nnz τιμές στις ΙΔΙΕΣ θέσεις με το W->row
 * (το P[k] πάει με το row[k], όπως το val[k]). st μπορεί να είναι NULL. */
void compute_P(const graph_t *W, double u, double *beta, double *P, pstats_t *st);

/* ---- Βήμα 3 (φάση 2): η έλξη, F_attr (2*n) από P και Y ---- */
void compute_attr(const graph_t *W, const double *P, const double *Y, double *Fattr);

/* ---- Βήμα 4: η άπωση απευθείας, O(n^2). Γράφει Frep (2*n, ήδη /Z), επιστρέφει το Z ---- */
double compute_rep_direct(int64_t n, const double *Y, double *Frep);

#endif
