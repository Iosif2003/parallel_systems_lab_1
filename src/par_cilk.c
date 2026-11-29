/* src/par_cilk.c -- η εκδοχή OpenCilk του par_for.
 *
 * cilk_for: λέμε μόνο «αυτές οι επαναλήψεις μπορούν να τρέξουν παράλληλα». Το ΠΟΙΟΣ κάνει τι
 * το αποφασίζει ο χρονοπρογραμματιστής του OpenCilk με «κλοπή δουλειάς» (work stealing):
 *   - το cilk_for κόβει τα κομμάτια στη μέση, ξανά και ξανά (διαίρει-και-βασίλευε)
 *   - κάθε worker έχει τη δική του ουρά με μισά που περιμένουν
 *   - ένας worker που μένει χωρίς δουλειά ΚΛΕΒΕΙ το μεγαλύτερο μισό από την ουρά κάποιου άλλου
 * Άρα το μοίρασμα είναι δυναμικό, όπως στο OpenMP dynamic και στον μετρητή των Pthreads,
 * χωρίς κοινό μετρητή που τον χτυπάνε όλοι.
 *
 * Πόσοι workers: η μεταβλητή περιβάλλοντος CILK_NWORKERS (αλλιώς όσοι πυρήνες έχει το μηχάνημα).
 * Το OpenCilk τη διαβάζει ΜΙΑ φορά, όταν ξεκινάει το πρόγραμμα, άρα τρέχουμε:
 *     CILK_NWORKERS=4 ./tsne_cilk data/k49_norm_10NN -p 4
 * (το -p εδώ μόνο ελέγχει ότι συμφωνεί, για να μη μετρήσουμε κατά λάθος με άλλο αριθμό).
 */
#include "par.h"
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#include <stdio.h>
#include <stdlib.h>

static void warm_body(void *arg, int64_t a, int64_t b) {
  volatile int64_t x = a + b;            /* τοπική: καμία κοινή μεταβλητή, άρα κανένα race */
  (void)arg;
  (void)x;
}

void par_init(int p) {
  par_for(1024, 1, warm_body, NULL);     /* ζέσταμα: ξεκινάει τους workers τώρα */
  if (p > 0 && __cilkrts_get_nworkers() != p) {
    fprintf(stderr, "OpenCilk runs %d workers, not %d: run it as CILK_NWORKERS=%d ./tsne_cilk ...\n",
            __cilkrts_get_nworkers(), p, p);
    exit(1);                             /* καλύτερα να σταματήσει παρά να μετρήσει λάθος */
  }
}

int par_threads(void) { return __cilkrts_get_nworkers(); }
const char *par_name(void) { return "cilk"; }

void par_for(int64_t n, int64_t chunk, par_body_t body, void *arg) {
  int64_t nch = par_nchunks(n, chunk);
  if (nch <= 1) {                        /* ένα κομμάτι μόνο: χωρίς παραλληλισμό */
    if (n > 0) body(arg, 0, n);
    return;
  }
  /* grainsize 1: κάθε επανάληψη (= ένα δικό μας κομμάτι) μπορεί να κλαπεί μόνη της·
   * τα κομμάτια είναι ήδη αρκετά μεγάλα ώστε να μη χρειάζεται να τα μαζεύει ο Cilk. */
#pragma cilk grainsize 1
  cilk_for (int64_t c = 0; c < nch; c++) {
    int64_t a = c * chunk, b = a + chunk < n ? a + chunk : n;
    body(arg, a, b);
  }
  /* το cilk_for τελειώνει όταν τελειώσουν όλες οι επαναλήψεις (σιωπηρό cilk_sync) */
}
