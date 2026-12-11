CC      = gcc
CFLAGS  ?= -O3 -fopenmp -march=native -ffast-math -funroll-loops -flto -std=gnu11 -Wall -Wextra
CFLAGS  += -Iinc -D_DEFAULT_SOURCE  # glibc: expose clock_gettime, M_PI under -std=c11
LDLIBS  := -lm

SRC     := $(wildcard src/*.c)
HDR     := $(wildcard inc/*.h)

# Every program is compiled together with all library sources and one stencil
# flag, so the stencil can never differ between files of the same program.

# Short names: `make`, `make tgv`, `make iv` all put the binaries in build/
all: tgv iv
tgv: build/tgv
iv:  build/iv

build/tgv: samples/tgv.c $(SRC) $(HDR) | build
	$(CC) $(CFLAGS) -DSTENCIL_D3Q19 -o $@ samples/tgv.c $(SRC) $(LDLIBS)

build/iv: samples/iv.c $(SRC) $(HDR) | build
	$(CC) $(CFLAGS) -DSTENCIL_D2Q9 -o $@ samples/iv.c $(SRC) $(LDLIBS)

build:
	mkdir -p build

clean:
	rm -rf build

.PHONY: all tgv iv clean
