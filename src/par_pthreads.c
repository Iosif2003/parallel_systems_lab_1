/* src/par_pthreads.c -- η εκδοχή Pthreads του par_for: τα νήματα τα φτιάχνουμε «με το χέρι».
 *
 * Σε κάθε κλήση του par_for:
 *   1. φτιάχνουμε p-1 νήματα με pthread_create (το κύριο νήμα δουλεύει κι αυτό: σύνολο p)
 *   2. όλα τρέχουν το ίδιο worker: «πάρε τον αριθμό του επόμενου κομματιού από τον κοινό
 *      μετρητή next, κάνε το, ξαναπάρε», μέχρι να τελειώσουν τα κομμάτια
 *   3. περιμένουμε να τελειώσουν όλα με pthread_join (αυτό είναι το φράγμα)
 *
 * Ο μετρητής next αυξάνεται με atomic πρόσθεση: δύο νήματα που ζητάνε ταυτόχρονα
 * παίρνουν σίγουρα ΔΙΑΦΟΡΕΤΙΚΑ κομμάτια. Είναι το ίδιο μοίρασμα με το
 * schedule(dynamic, 1) του OpenMP, γραμμένο από εμάς.
 *
 * Διαφορά από το OpenMP: εκεί τα νήματα φτιάχνονται μία φορά και ξαναχρησιμοποιούνται·
 * εδώ φτιάχνονται και καταστρέφονται σε κάθε φάση (μερικές δεκάδες μs κάθε φορά).
 * Στις μεγάλες φάσεις δεν φαίνεται· στις πολύ μικρές (κατασκευή δέντρου) ίσως.
 */
#include "par.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define MAXTHREADS 256

static int nthreads = 1;

void par_init(int p) {
  if (p <= 0) {                       /* χωρίς -p: όσοι πυρήνες έχει το μηχάνημα */
    const char *e = getenv("PTH_NUM_THREADS");
    p = e ? atoi(e) : (int)sysconf(_SC_NPROCESSORS_ONLN);
  }
  if (p < 1) p = 1;
  if (p > MAXTHREADS) p = MAXTHREADS;
  nthreads = p;
}

int par_threads(void) { return nthreads; }
const char *par_name(void) { return "pthreads"; }

typedef struct {
  int64_t n, chunk, nch;
  int64_t next;          /* το επόμενο κομμάτι που δεν έχει πάρει κανείς (κοινό σε όλα τα νήματα) */
  par_body_t body;
  void *arg;
} job_t;

static void *worker(void *v) {
  job_t *j = v;
  for (;;) {
    int64_t c = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);  /* «δώσε μου το επόμενο» */
    if (c >= j->nch) break;                                          /* τελείωσαν */
    int64_t a = c * j->chunk, b = a + j->chunk < j->n ? a + j->chunk : j->n;
    j->body(j->arg, a, b);
  }
  return NULL;
}

void par_for(int64_t n, int64_t chunk, par_body_t body, void *arg) {
  job_t j = { n, chunk, par_nchunks(n, chunk), 0, body, arg };
  int nt = nthreads < j.nch ? nthreads : (int)j.nch;   /* όχι περισσότερα νήματα από κομμάτια */
  if (nt <= 1) {                                       /* ένα νήμα: τα κάνει όλα το κύριο */
    worker(&j);
    return;
  }
  pthread_t th[MAXTHREADS];
  for (int t = 1; t < nt; t++)
    if (pthread_create(&th[t], NULL, worker, &j)) {
      fprintf(stderr, "pthread_create failed\n");
      exit(1);
    }
  worker(&j);                                          /* και το κύριο νήμα δουλεύει */
  for (int t = 1; t < nt; t++) pthread_join(th[t], NULL);
  /* μετά το join, ό,τι έγραψαν τα νήματα φαίνεται σίγουρα στο κύριο νήμα */
}
