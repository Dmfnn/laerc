CXX      ?= clang++
UNAME_M  := $(shell uname -m)

ifeq ($(UNAME_M),aarch64)
  ARCH ?= -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),arm64)
  ARCH ?= -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),x86_64)
  ARCH ?= -march=native
else
  ARCH ?=
endif

CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread -Isrc
LDFLAGS  ?= -pthread

SRC = src/main.cpp
HDR = $(wildcard src/*.hpp)
BIN = ngrc

$(BIN): $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(ARCH) $(SRC) -o $@ $(LDFLAGS)

clean:
	rm -f $(BIN)
