/* src/tsne.h -- οι συναρτήσεις της εργασίας, μία ανά φάση.
 *
 * Η κλίση του t-SNE σε 5 φάσεις (ο χρόνος της καθεμιάς μετριέται χωριστά):
 *   1. P            p.c          από τα βάρη του γράφου στις πιθανότητες p_ij
 *   2. attr         attr.c       έλξη κατά μήκος των ακμών (αραιός x πυκνός)
 *   3. tree         quadtree.c   το quadtree των σημείων
 *   4. cm           quadtree.c   N και κέντρο μάζας κάθε κελιού
 *   5. walk         bh.c         άπωση με Barnes-Hut (F_rep και Z)
 *   (+ rep_direct.c: η ίδια άπωση απευθείας, O(n^2), για σύγκριση)
 * Όλοι οι πυρήνες μοιράζουν τη δουλειά τους στα νήματα μέσω του par_for (par.h).
 *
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

/* ---- Βήμα 5: quadtree σταθερού βάθους L (φύλλα = πλέγμα 2^L x 2^L) ---- */
#define QT_MAXDEPTH 11   /* 4^11 ≈ 4 εκατ. φύλλα· πιο βαθύ θέλει πολλή μνήμη για τα άδεια κελιά */

typedef struct {
  int     L;            /* βάθος */
  int64_t n;            /* πλήθος σημείων */
  double  x0, y0, side; /* το τετράγωνο-ρίζα: [x0, x0 + side] x [y0, y0 + side] */
  int64_t ncells;       /* κελιά σε όλα τα επίπεδα: 1 + 4 + 16 + ... + 4^L */
  int64_t *cnt;         /* N_cell: πόσα σημεία έχει κάθε κελί */
  double  *cm;          /* κέντρο μάζας κάθε κελιού: (cm[2c], cm[2c+1]) */
  int64_t *start;       /* φύλλο f: τα σημεία του είναι στις θέσεις start[f] .. start[f+1]-1 */
  int64_t *perm;        /* perm[s] = ποιο σημείο κάθεται στη θέση s */
  double  *Ys;          /* οι συντεταγμένες με τη σειρά των θέσεων s: (Ys[2s], Ys[2s+1]) */
} qtree_t;

/* Ο αριθμός του κελιού (l, a, b) στους πίνακες cnt/cm: πρώτα όλα τα κελιά του επιπέδου 0,
 * μετά του 1, κ.ο.κ. Το επίπεδο l ξεκινάει στο 1 + 4 + ... + 4^(l-1) = (4^l - 1) / 3,
 * και μέσα του τα κελιά είναι γραμμή-γραμμή: a + b * 2^l. */
static inline int64_t qt_cell(int l, int64_t a, int64_t b) {
  return ((((int64_t)1 << (2 * l)) - 1) / 3) + a + (b << l);
}

int  qt_default_depth(int64_t n);
void qt_build(qtree_t *T, int64_t n, const double *Y, int L);  /* φάση «construction» */
void qt_centers(qtree_t *T);                                    /* φάση «centers of mass» */
void qt_free(qtree_t *T);

/* ---- Βήμα 6: η άπωση με Barnes-Hut. Γράφει Frep (2*n, ήδη /Z), επιστρέφει το Z.
 *      visits (μπορεί NULL): σύνολο μη-άδειων κελιών που επισκέφτηκαν όλα τα σημεία ---- */
double compute_rep_bh(const qtree_t *T, double theta, double *Frep, int64_t *visits);

/* ---- Βήμα 7: αποθήκευση beta, Fattr, Frep, Z σε .mat (ίδια μορφή με το -ref.mat).
 *      Επιστρέφει 0 αν γράφτηκε ΚΑΙ ξαναδιαβάστηκε ίδιο ---- */
int save_results(const char *path, int64_t n, const double *beta, const double *Fattr,
                 const double *Frep, double Z);
/* ---- Βήμα 8: το αντίστροφο, για να συγκρίνουμε μια παράλληλη εκδοχή με τη σειριακή ---- */
int load_results(const char *path, int64_t n, double *beta, double *Fattr, double *Frep, double *Z);

#endif
