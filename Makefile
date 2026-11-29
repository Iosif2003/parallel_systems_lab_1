# Makefile της εργασίας.
#   make              -> ./tsne_seq, ./tsne_omp (το ίδιο πρόγραμμα, άλλος «μοιραστής δουλειάς»)
#                        και ./test_small (έλεγχοι στα μικρά παραδείγματα του οδηγού)
#   make results      -> τρέχει τους 3 γράφους με τη σειριακή και γράφει results/<graph>.mat + .log
#   make agree        -> τρέχει την OpenMP και ελέγχει ότι δίνει ίδια αποτελέσματα με τη σειριακή
#   ./tsne_omp data/k49_norm_10NN -p 4
CC      = clang
CFLAGS  = -O2 -Wall
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

# OpenMP: στο macOS ο clang της Apple θέλει τη libomp του Homebrew· στο Linux αρκεί το -fopenmp.
ifeq ($(shell uname -s),Darwin)
  LIBOMP     := $(shell brew --prefix libomp 2>/dev/null)
  OMP_CFLAGS  = -Xpreprocessor -fopenmp -I$(LIBOMP)/include
  OMP_LIBS    = -L$(LIBOMP)/lib -lomp
else
  OMP_CFLAGS  = -fopenmp
  OMP_LIBS    = -fopenmp
endif

KERN   = src/p.c src/attr.c src/rep_direct.c src/quadtree.c src/bh.c
MAIN   = src/main.c src/save.c starter/data.c
HDRS   = src/tsne.h src/par.h starter/data.h
GRAPHS = k49_norm_10NN com-Amazon coPapersDBLP

all: tsne_seq tsne_omp test_small

tsne_seq: $(MAIN) $(KERN) src/par_seq.c $(HDRS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_seq.c $(MATIO_LIBS) -lm

tsne_omp: $(MAIN) $(KERN) src/par_omp.c $(HDRS)
	$(CC) $(CFLAGS) $(OMP_CFLAGS) $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_omp.c \
	  $(MATIO_LIBS) $(OMP_LIBS) -lm

test_small: src/test_small.c $(KERN) src/par_seq.c $(HDRS)
	$(CC) $(CFLAGS) -o $@ src/test_small.c $(KERN) src/par_seq.c -lm

results: tsne_seq
	mkdir -p results
	for g in $(GRAPHS); do ./tsne_seq data/$$g --save -r 5 | tee results/$$g-seq.log || exit 1; done

agree: tsne_omp
	for g in $(GRAPHS); do ./tsne_omp data/$$g --agree | grep -E '^\[agree\]' || exit 1; done

clean:
	rm -f tsne tsne_seq tsne_omp test_small
.PHONY: all clean results agree
