# Makefile της εργασίας.
#   make              -> ./tsne_seq, ./tsne_omp, ./tsne_pth (το ίδιο πρόγραμμα, άλλος «μοιραστής δουλειάς»)
#                        και ./test_small (έλεγχοι στα μικρά παραδείγματα του οδηγού)
#   make results      -> τρέχει τους 3 γράφους με τη σειριακή και γράφει results/<graph>.mat + .log
#   make agree        -> τρέχει OpenMP και Pthreads και ελέγχει ότι δίνουν ίδια αποτελέσματα με τη σειριακή
#   make tsan         -> Pthreads με ThreadSanitizer στον k49: ψάχνει data races στους (κοινούς) πυρήνες
#                        (στο macOS 27 το ThreadSanitizer σκάει ακόμα και σε «hello world»: τρέξ' το σε Linux)
#   make tsne_cilk    -> η εκδοχή OpenCilk (θέλει τον clang του OpenCilk: make tsne_cilk CILKCC=/path/clang)
#   make cilksan      -> OpenCilk με Cilksan στον k49: ψάχνει races ανάμεσα σε παράλληλα κομμάτια
#   ./tsne_omp data/k49_norm_10NN -p 4
CC      = clang
CILKCC ?= $(firstword $(wildcard /opt/opencilk/bin/clang $(HOME)/opencilk/bin/clang) clang)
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

all: tsne_seq tsne_omp tsne_pth test_small

tsne_seq: $(MAIN) $(KERN) src/par_seq.c $(HDRS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_seq.c $(MATIO_LIBS) -lm

tsne_omp: $(MAIN) $(KERN) src/par_omp.c $(HDRS)
	$(CC) $(CFLAGS) $(OMP_CFLAGS) $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_omp.c \
	  $(MATIO_LIBS) $(OMP_LIBS) -lm

tsne_pth: $(MAIN) $(KERN) src/par_pthreads.c $(HDRS)
	$(CC) $(CFLAGS) -pthread $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_pthreads.c \
	  $(MATIO_LIBS) -pthread -lm

tsne_cilk: $(MAIN) $(KERN) src/par_cilk.c $(HDRS)
	$(CILKCC) $(CFLAGS) -fopencilk $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_cilk.c \
	  $(MATIO_LIBS) -fopencilk -lm

# Cilksan: ο ανιχνευτής του OpenCilk για «determinacy races» (δύο παράλληλα κομμάτια που
# αγγίζουν το ίδιο σημείο και το ένα γράφει).
tsne_cilksan: $(MAIN) $(KERN) src/par_cilk.c $(HDRS)
	$(CILKCC) -O1 -g -fopencilk -fsanitize=cilk $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_cilk.c \
	  $(MATIO_LIBS) -fopencilk -fsanitize=cilk -lm

cilksan: tsne_cilksan
	./tsne_cilksan data/k49_norm_10NN

# ThreadSanitizer: κάθε πρόσβαση στη μνήμη ελέγχεται την ώρα που τρέχει· αν δύο νήματα αγγίξουν
# το ίδιο σημείο χωρίς συγχρονισμό (και το ένα γράφει), τυπώνει "WARNING: ThreadSanitizer: data race".
tsne_pth_tsan: $(MAIN) $(KERN) src/par_pthreads.c $(HDRS)
	$(CC) -O1 -g -fsanitize=thread -pthread $(MATIO_CFLAGS) -o $@ $(MAIN) $(KERN) src/par_pthreads.c \
	  $(MATIO_LIBS) -pthread -lm

tsan: tsne_pth_tsan
	./tsne_pth_tsan data/k49_norm_10NN -p 4 --direct

test_small: src/test_small.c $(KERN) src/par_seq.c $(HDRS)
	$(CC) $(CFLAGS) -o $@ src/test_small.c $(KERN) src/par_seq.c -lm

results: tsne_seq
	mkdir -p results
	for g in $(GRAPHS); do ./tsne_seq data/$$g --save -r 5 | tee results/$$g-seq.log || exit 1; done

agree: tsne_omp tsne_pth
	for v in omp pth $(if $(wildcard tsne_cilk),cilk); do for g in $(GRAPHS); do \
	  ./tsne_$$v data/$$g --agree | grep -E '^\[agree\]' | sed "s/^/$$v /" || exit 1; done; done

clean:
	rm -f tsne tsne_seq tsne_omp tsne_pth tsne_pth_tsan tsne_cilk tsne_cilksan test_small
.PHONY: all clean results agree tsan cilksan
