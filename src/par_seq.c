/* src/par_seq.c -- η σειριακή εκδοχή του par_for: τα κομμάτια ένα-ένα, με τη σειρά, σε ένα νήμα.
 * Είναι η «βάση» με την οποία συγκρίνουμε τις παράλληλες (ταχύτητα και αποτελέσματα). */
#include "par.h"

void par_init(int p) { (void)p; }
int par_threads(void) { return 1; }
const char *par_name(void) { return "seq"; }

void par_for(int64_t n, int64_t chunk, par_body_t body, void *arg) {
  for (int64_t a = 0; a < n; a += chunk) body(arg, a, a + chunk < n ? a + chunk : n);
}
