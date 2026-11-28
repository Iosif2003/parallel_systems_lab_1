# Makefile της εργασίας.
#   make              -> ./tsne (το κύριο πρόγραμμα) και ./test_small (έλεγχοι στα μικρά παραδείγματα)
#   make results      -> τρέχει τους 3 γράφους και γράφει results/<graph>.mat και results/<graph>-seq.log
#   ./tsne data/k49_norm_10NN
CC      = gcc
CFLAGS  = -O2 -Wall
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

CORE   = src/p.c src/attr.c src/rep_direct.c src/quadtree.c src/bh.c
HDRS   = src/tsne.h starter/data.h
GRAPHS = k49_norm_10NN com-Amazon coPapersDBLP

all: tsne test_small

tsne: src/main.c src/save.c starter/data.c $(CORE) $(HDRS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ src/main.c src/save.c starter/data.c $(CORE) $(MATIO_LIBS) -lm

test_small: src/test_small.c $(CORE) $(HDRS)
	$(CC) $(CFLAGS) -o $@ src/test_small.c $(CORE) -lm

results: tsne
	mkdir -p results
	for g in $(GRAPHS); do ./tsne data/$$g --save -r 5 | tee results/$$g-seq.log || exit 1; done

clean:
	rm -f tsne test_small
.PHONY: all clean results
