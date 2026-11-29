/* src/par.h -- ο «μοιραστής δουλειάς»: ΜΙΑ συνάρτηση, μία υλοποίηση ανά μοντέλο.
 *
 *   par_for(n, chunk, body, arg)
 *     κόβει το [0, n) σε κομμάτια των chunk στοιχείων: [0, chunk), [chunk, 2*chunk), ...
 *     και τρέχει body(arg, a, b) μία φορά για κάθε κομμάτι [a, b), μοιρασμένα στα νήματα.
 *     Επιστρέφει όταν έχουν τελειώσει ΟΛΑ τα κομμάτια (λειτουργεί και ως φράγμα / barrier).
 *
 * Οι πυρήνες (p.c, attr.c, quadtree.c, bh.c, rep_direct.c) γράφονται ΜΙΑ φορά πάνω σε αυτό:
 * «τι κάνω στα στοιχεία a..b-1». ΠΟΙΟ νήμα παίρνει ποιο κομμάτι το αποφασίζει το αρχείο
 * που μεταγλωττίζεται μαζί τους:
 *   par_seq.c       ένα-ένα τα κομμάτια, χωρίς νήματα (η σειριακή εκδοχή)
 *   par_omp.c       OpenMP:   #pragma omp parallel for schedule(dynamic)
 *   par_pthreads.c  Pthreads: (βήμα 9)
 *   par_cilk.c      OpenCilk: (βήμα 10)
 *
 * Αθροίσματα (π.χ. το Z): κάθε κομμάτι γράφει το ΔΙΚΟ του μερικό άθροισμα στη θέση a / chunk
 * ενός πίνακα, και μετά τα προσθέτουμε με τη σειρά. Δεν χρειάζονται κλειδαριές, και το
 * αποτέλεσμα βγαίνει ΙΔΙΟ bit-προς-bit σε όλες τις εκδοχές και για κάθε αριθμό νημάτων
 * (η πρόσθεση δεκαδικών εξαρτάται από τη σειρά· εδώ η σειρά είναι πάντα η ίδια).
 */
#ifndef PAR_H
#define PAR_H
#include <stdint.h>

typedef void (*par_body_t)(void *arg, int64_t a, int64_t b);

void par_for(int64_t n, int64_t chunk, par_body_t body, void *arg);
void par_init(int p);          /* p νήματα (p <= 0: η προεπιλογή του μοντέλου) + «ζέσταμα» */
int  par_threads(void);        /* πόσα νήματα θα χρησιμοποιηθούν */
const char *par_name(void);    /* "seq", "omp", "pthreads", "cilk" */

/* πόσα κομμάτια βγαίνουν από n στοιχεία */
static inline int64_t par_nchunks(int64_t n, int64_t chunk) { return (n + chunk - 1) / chunk; }

#endif
