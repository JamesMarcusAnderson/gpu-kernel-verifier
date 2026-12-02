# Verum Kernel Verifier — pure C11, zero dependencies.
#
#   make        build the vkv driver and the test suite
#   make test   build and run the test suite
#   make clean  remove build artifacts

CC      ?= cc
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra -Iinclude
LDFLAGS ?= -lm

CORE_SRCS = src/vkv_core.c src/vkv_verify.c

all: bin/vkv bin/test_vkv

bin/vkv: $(CORE_SRCS) src/vkv_main.c include/vkv.h src/vkv_internal.h
	$(CC) $(CFLAGS) $(CORE_SRCS) src/vkv_main.c -o $@ $(LDFLAGS)

bin/test_vkv: $(CORE_SRCS) tests/test_vkv.c include/vkv.h src/vkv_internal.h
	$(CC) $(CFLAGS) $(CORE_SRCS) tests/test_vkv.c -o $@ $(LDFLAGS)

test: bin/test_vkv
	./bin/test_vkv

run: bin/vkv
	./bin/vkv

clean:
	rm -f bin/vkv bin/test_vkv

.PHONY: all test run clean
