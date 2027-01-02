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

ifeq ($(USE_CUDA),1)
  GPU_CC := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. \r\n')
  ifneq ($(GPU_CC),)
    CUDA_ARCH ?= -gencode arch=compute_$(GPU_CC),code=sm_$(GPU_CC) -gencode arch=compute_$(GPU_CC),code=compute_$(GPU_CC)
  else
    CUDA_ARCH ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75
  endif
endif

NVCCFLAGS ?= -O3 -std=c++17 -DNGRC_USE_CUDA -Isrc -Xcompiler -pthread $(CUDA_ARCH)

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

UNIT_BIN = tests/unit_tests

$(UNIT_BIN): tests/unit_tests.cpp $(HDR)
	$(CXX) $(CXXFLAGS) $(ARCH) tests/unit_tests.cpp -o $@ $(LDFLAGS)

WEB_BIN      = gydra-web
WEB_HDR      = $(wildcard web/server/*/*.hpp) $(HDR)
WEB_FLAGS    = $(CXXFLAGS) $(ARCH) -Iweb/server
WEB_TEST_BIN = web/tests/web_tests

$(WEB_BIN): web/server/main.cpp $(WEB_HDR)
	$(CXX) $(WEB_FLAGS) web/server/main.cpp -o $@ $(LDFLAGS)

$(WEB_TEST_BIN): web/tests/web_tests.cpp $(WEB_HDR)
	$(CXX) $(WEB_FLAGS) web/tests/web_tests.cpp -o $@ $(LDFLAGS)

web: $(WEB_BIN)

test: $(BIN) $(UNIT_BIN) $(WEB_BIN) $(WEB_TEST_BIN)
	./$(UNIT_BIN)
	./$(WEB_TEST_BIN)
	sh tests/smoke.sh
	python3 tests/data_pipeline_tests.py

.PHONY: cuda clean test web
cuda:
	$(MAKE) USE_CUDA=1

clean:
	rm -f $(BIN) $(UNIT_BIN) $(WEB_BIN) $(WEB_TEST_BIN) main.o cuda_backend.o
