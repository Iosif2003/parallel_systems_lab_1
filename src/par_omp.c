/* src/par_omp.c -- η εκδοχή OpenMP του par_for.
 *
 * Μία ομάδα νημάτων (thread team) που φτιάχνει το OpenMP μία φορά και την ξαναχρησιμοποιεί.
 * schedule(dynamic, 1): κάθε νήμα παίρνει το ΕΠΟΜΕΝΟ ελεύθερο κομμάτι μόλις τελειώσει
 * το προηγούμενο. Χρειάζεται γιατί τα κομμάτια δεν κοστίζουν το ίδιο: ένας κόμβος του DBLP
 * έχει 1 γείτονα κι ένας άλλος 3.299, ένα σημείο σε πυκνό νησάκι ανοίγει πολύ περισσότερα
 * κελιά από ένα απομονωμένο. Με static (ίσα μερίδια από πριν) τα νήματα που πέτυχαν
 * τα «βαριά» κομμάτια θα αργούσαν και τα άλλα θα περίμεναν. Επίσης ο M3 έχει 4 γρήγορους
 * και 4 αργούς πυρήνες: με dynamic οι γρήγοροι απλώς παίρνουν περισσότερα κομμάτια.
 */
#include "par.h"
#include <omp.h>

void par_init(int p) {
  if (p > 0) omp_set_num_threads(p);
#pragma omp parallel
  { /* ζέσταμα: τα νήματα φτιάχνονται ΤΩΡΑ, όχι μέσα στην πρώτη φάση που μετράμε */ }
}

int par_threads(void) { return omp_get_max_threads(); }
const char *par_name(void) { return "omp"; }

void par_for(int64_t n, int64_t chunk, par_body_t body, void *arg) {
  int64_t nch = par_nchunks(n, chunk);
  if (nch <= 1) {               /* ένα κομμάτι μόνο: δεν αξίζει να ξυπνήσουμε τα νήματα */
    if (n > 0) body(arg, 0, n);
    return;
  }
#pragma omp parallel for schedule(dynamic, 1)
  for (int64_t c = 0; c < nch; c++) {
    int64_t a = c * chunk, b = a + chunk < n ? a + chunk : n;
    body(arg, a, b);
  }
  /* εδώ υπάρχει σιωπηρό φράγμα: το parallel for τελειώνει όταν τελειώσουν όλα τα κομμάτια */
}
