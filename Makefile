# Makefile — cross-compile avx_math kernel module for FreeBSD 14.4 amd64
#
# Directory layout:
#   src/     — .c source files
#   shim/    — version override (__FreeBSD_version fix)
#   link/    — junctions to FreeBSD kernel headers (machine, x86, i386)
#   build/   — all build artifacts (.o, .ko)
#   test/    — userspace test program
#

# ----- configuration -----
VM_ADDR  ?= localhost
VM_PORT  ?= 10022
VM_USER  ?= root
VM_DIR   ?= /root

PROJECT  := /d/fbsd/avx_math_module
SYSDIR   := /d/fbsd/fbsd_src/sys
CLANGINC := /c/msys64/usr/lib/clang/21/include

# ----- shell & path (MSYS2) -----
SHELL := /usr/bin/bash
.SHELLFLAGS := -c
export PATH := /usr/local/bin:/usr/bin:/bin:$(PATH)

# ----- toolchain -----
CC      := clang
CFLAGS  := \
	-target x86_64-unknown-freebsd14.4 \
	-D_KERNEL -DKLD_MODULE \
	-nostdinc \
	-isystem $(CLANGINC) \
	-I $(PROJECT)/shim \
	-I $(PROJECT)/link \
	-I $(SYSDIR) \
	-ffreestanding -mno-red-zone -fno-common -mcmodel=large \
	-mavx -mavx2 -mfma -mf16c \
	-O2 \
	-Wno-macro-redefined -Wno-pointer-sign -Wno-gnu-statement-expression

# ----- module -----
KMOD := avx_math
SRC  := src/$(KMOD).c
OBJ  := build/$(KMOD).o
KO   := build/$(KMOD).ko

all: $(KO)

$(OBJ): $(SRC) | build
	$(CC) $(CFLAGS) -c $(SRC) -o $(OBJ)

$(KO): $(OBJ)
	cp $(OBJ) $(KO)

build:
	mkdir -p build

.PHONY: clean

clean:
	rm -rf build
