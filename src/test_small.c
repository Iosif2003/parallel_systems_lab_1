/* src/test_small.c -- ο γράφος των 4 κόμβων του οδηγού, γραμμένος με το χέρι.
 * Τρίγωνο 0-1-2 και ουρά 2-3, όλα τα βάρη 1 (οδηγός §4).
 * Μεταγλώττιση από τον φάκελο του repo:
 *   gcc -O2 -Wall -o test_small src/test_small.c && ./test_small
 */
#include <stdio.h>
#include "../starter/data.h"

int main(void) {
  /* CSC: οι γείτονες του κόμβου j είναι τα row[k], για k από colptr[j] ως colptr[j+1]-1 */
  int64_t colptr[] = {0, 2, 4, 7, 8};
  int64_t row[]    = {1, 2,   0, 2,   0, 1, 3,   2};
  double  val[]    = {1, 1,   1, 1,   1, 1, 1,   1};
  graph_t W = { .n = 4, .nnz = 8, .colptr = colptr, .row = row, .val = val, .label = NULL };

  /* θέσεις (οδηγός §10): το σημείο i είναι το (Y[2*i], Y[2*i+1]) */
  double Y[] = {0, 0,   1, 0,   0, 1,   2, 2};
  (void)Y; /* θα το χρησιμοποιήσουμε στο βήμα 3 */

  for (int64_t j = 0; j < W.n; j++) {
    printf("%lld:", (long long)j);
    /* ΕΣΥ: για k από W.colptr[j] ως W.colptr[j+1]-1, τύπωσε το W.row[k] (με ένα κενό μπροστά) */
    for(int l = W.colptr[j]; l <= (W.colptr[j+1]-1); l++) {
        printf("%lld ", W.row[l]);
      }
    printf("\n");
  }
  return 0;
}
