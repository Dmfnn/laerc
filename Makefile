UNAME_M  := $(shell uname -m)
USE_CUDA ?= 0

ifeq ($(UNAME_M),aarch64)
  CXX  ?= clang++
  ARCH ?= -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),arm64)
  CXX  ?= clang++
  ARCH ?= -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),x86_64)
  CXX  ?= g++
  ARCH ?= -march=native
else
  CXX  ?= clang++
  ARCH ?=
endif

CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread -Isrc
LDFLAGS  ?= -pthread

NVCC      ?= nvcc
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= -gencode arch=compute_60,code=sm_60 \
             -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_80,code=compute_80
NVCCFLAGS ?= -O3 -std=c++17 -DNGRC_USE_CUDA -Isrc $(CUDA_ARCH)

SRC = src/main.cpp
HDR = $(wildcard src/*.hpp)
BIN = ngrc

ifeq ($(USE_CUDA),1)
$(BIN): main.o cuda_backend.o
	$(CXX) main.o cuda_backend.o -o $@ $(LDFLAGS) -L$(CUDA_HOME)/lib64 -lcudart -lcublas

main.o: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(ARCH) -DNGRC_USE_CUDA -c $(SRC) -o $@

cuda_backend.o: src/cuda_backend.cu $(HDR)
	$(NVCC) $(NVCCFLAGS) -c src/cuda_backend.cu -o $@
else
$(BIN): $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(ARCH) $(SRC) -o $@ $(LDFLAGS)
endif

.PHONY: cuda clean
cuda:
	$(MAKE) USE_CUDA=1

clean:
	rm -f $(BIN) main.o cuda_backend.o
