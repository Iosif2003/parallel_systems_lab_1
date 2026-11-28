# Makefile της εργασίας.
#   make              -> ./tsne (το κύριο πρόγραμμα)
#   make test_small   -> ./test_small (έλεγχοι στα μικρά παραδείγματα του οδηγού)
#   ./tsne data/k49_norm_10NN
CC      = gcc
CFLAGS  = -O2 -Wall
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)

CORE = src/p.c src/attr.c src/rep_direct.c src/quadtree.c src/bh.c
HDRS = src/tsne.h starter/data.h

all: tsne test_small

tsne: src/main.c starter/data.c $(CORE) $(HDRS)
	$(CC) $(CFLAGS) $(MATIO_CFLAGS) -o $@ src/main.c starter/data.c $(CORE) $(MATIO_LIBS) -lm

test_small: src/test_small.c $(CORE) $(HDRS)
	$(CC) $(CFLAGS) -o $@ src/test_small.c $(CORE) -lm

clean:
	rm -f tsne test_small
.PHONY: all clean
