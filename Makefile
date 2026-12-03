# Verum Kernel Verifier — pure C11, zero dependencies.
#
#   make        build the vkv driver and the test suite
#   make test   build and run the test suite
#   make clean  remove build artifacts

CC      ?= cc
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra -Iinclude -D_POSIX_C_SOURCE=199309L
LDFLAGS ?= -lm

CORE_SRCS = src/vkv_core.c src/vkv_verify.c
DEMO_SRCS = src/vkv_demo.c

all: bin/vkv bin/test_vkv

bin/vkv: $(CORE_SRCS) $(DEMO_SRCS) src/vkv_main.c include/vkv.h src/vkv_internal.h include/vkv_demo.h
	$(CC) $(CFLAGS) $(CORE_SRCS) $(DEMO_SRCS) src/vkv_main.c -o $@ $(LDFLAGS)

bin/test_vkv: $(CORE_SRCS) $(DEMO_SRCS) tests/test_vkv.c include/vkv.h src/vkv_internal.h include/vkv_demo.h
	$(CC) $(CFLAGS) $(CORE_SRCS) $(DEMO_SRCS) tests/test_vkv.c -o $@ $(LDFLAGS)

test: bin/test_vkv
	./bin/test_vkv

run: bin/vkv
	./bin/vkv

clean:
	rm -f bin/vkv bin/test_vkv

.PHONY: all test run clean
