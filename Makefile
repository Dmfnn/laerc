CXX      ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Isrc
ARCH     ?= -march=armv8.2-a+dotprod

SRC = src/main.cpp
BIN = ngrc

$(BIN): $(SRC)
	$(CXX) $(CXXFLAGS) $(ARCH) $(SRC) -o $@

clean:
	rm -f $(BIN)