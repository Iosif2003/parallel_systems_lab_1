/* src/save.c -- Βήμα 7: αποθήκευση των αποτελεσμάτων ενός γράφου σε .mat (εκφώνηση:
 * "Save your beta, F_attr, F_rep, and Z for each graph in your repository").
 *
 * Ίδια μορφή και ίδια ονόματα μεταβλητών με το <graph>-ref.mat (MATLAB 7.3, συμπιεσμένο):
 *   beta  n x 1,   Fattr 2 x n,   Frep 2 x n,   Z 1 x 1
 * ώστε όποιος έχει διαβάσει το ref να διαβάζει και το δικό μας με τον ίδιο τρόπο.
 * Μετά το γράψιμο το ξαναδιαβάζουμε και ελέγχουμε ότι βγαίνουν ακριβώς τα ίδια νούμερα.
 */
#include "tsne.h"
#include <matio.h>
#include <stdio.h>
#include <string.h>

static int put(mat_t *f, const char *name, size_t rows, size_t cols, const double *x) {
  size_t dims[2] = {rows, cols};
  /* DONT_COPY: η matio γράφει κατευθείαν από τον δικό μας πίνακα και δεν τον ελευθερώνει */
  matvar_t *v = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, (void *)x,
                              MAT_F_DONT_COPY_DATA);
  if (!v) return -1;
  int err = Mat_VarWrite(f, v, MAT_COMPRESSION_ZLIB);
  Mat_VarFree(v);
  return err;
}

/* Ξαναδιαβάζει τη μεταβλητή name και ελέγχει ότι είναι ίδια, bit προς bit, με το x. */
static int same(mat_t *f, const char *name, size_t len, const double *x) {
  matvar_t *v = Mat_VarRead(f, name);
  int ok = v && v->data_type == MAT_T_DOUBLE && v->nbytes == len * sizeof(double) &&
           memcmp(v->data, x, len * sizeof(double)) == 0;
  if (v) Mat_VarFree(v);
  return ok;
}

int save_results(const char *path, int64_t n, const double *beta, const double *Fattr,
                 const double *Frep, double Z) {
  mat_t *f = Mat_CreateVer(path, NULL, MAT_FT_MAT73);
  if (!f) { fprintf(stderr, "cannot create %s\n", path); return -1; }
  int err = put(f, "beta", n, 1, beta) || put(f, "Fattr", 2, n, Fattr) ||
            put(f, "Frep", 2, n, Frep) || put(f, "Z", 1, 1, &Z);
  Mat_Close(f);
  if (err) { fprintf(stderr, "error writing %s\n", path); return -1; }

  f = Mat_Open(path, MAT_ACC_RDONLY);
  int ok = f && same(f, "beta", n, beta) && same(f, "Fattr", 2 * n, Fattr) &&
           same(f, "Frep", 2 * n, Frep) && same(f, "Z", 1, &Z);
  if (f) Mat_Close(f);
  if (!ok) { fprintf(stderr, "%s: read-back check failed\n", path); return -1; }
  return 0;
}

/* Διαβάζει τη μεταβλητή name (len δεκαδικοί) στο x. */
static int get(mat_t *f, const char *name, size_t len, double *x) {
  matvar_t *v = Mat_VarRead(f, name);
  int ok = v && v->data_type == MAT_T_DOUBLE && v->nbytes == len * sizeof(double);
  if (ok) memcpy(x, v->data, len * sizeof(double));
  if (v) Mat_VarFree(v);
  return ok;
}

int load_results(const char *path, int64_t n, double *beta, double *Fattr, double *Frep, double *Z) {
  mat_t *f = Mat_Open(path, MAT_ACC_RDONLY);
  if (!f) return -1;
  int ok = get(f, "beta", n, beta) && get(f, "Fattr", 2 * n, Fattr) &&
           get(f, "Frep", 2 * n, Frep) && get(f, "Z", 1, Z);
  Mat_Close(f);
  return ok ? 0 : -1;
}
