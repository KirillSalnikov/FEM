CXX ?= g++
NVCC ?= nvcc
HOST ?= $(if $(shell command -v g++-12 2>/dev/null),g++-12,$(CXX))
ARCH ?= 86
CXXFLAGS ?= -O3 -Wall -Wextra
CPPFLAGS += -Isrc
NVFLAGS ?= -O3 -lineinfo
HEADERS := $(wildcard src/*.hpp src/*.cuh src/tmatrix/*.hpp src/tmatrix/*.cuh)
UNIT := $(patsubst tests/%.cpp,build/%,$(wildcard tests/test_*.cpp))
DEFAULT := $(if $(shell command -v $(NVCC) 2>/dev/null),cuda,cpu)

.PHONY: all cpu cuda test check-tools check-pairs check-gpu clean
all: $(DEFAULT)
cpu: bin/fem_cpu
	ln -sfn fem_cpu bin/fem
cuda: bin/fem_cuda
	ln -sfn fem_cuda bin/fem
bin build:
	mkdir -p $@
bin/fem_cpu: src/main.cpp $(HEADERS) Makefile | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fopenmp $< -o $@
bin/pole_jones: tools/pole_jones.cpp $(HEADERS) Makefile | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fopenmp $< -o $@
# Optional one-incidence Fourier-Bessel audit. Only this target needs FFTW.
bin/fem_pairs: tools/interference.cpp $(HEADERS) Makefile | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fopenmp $< -o $@ -lfftw3
bin/fem_cuda: src/main.cpp $(HEADERS) Makefile | bin
	$(NVCC) -x cu $(CPPFLAGS) $(NVFLAGS) -std=c++17 -arch=sm_$(ARCH) -ccbin $(HOST) -Xcompiler -fopenmp $< -o $@ -lcufft -lcublas
build/test_%: tests/test_%.cpp $(HEADERS) Makefile | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fopenmp $< -o $@
test: $(UNIT) bin/fem_cpu
	@set -e; for t in $(UNIT); do ./$$t; done
	OMP_NUM_THREADS=4 python3 tests/check.py ./bin/fem_cpu
check-tools: bin/fem_cpu
	python3 tests/check_matrix.py ./bin/fem_cpu
check-pairs: bin/fem_cpu bin/fem_pairs
	OMP_NUM_THREADS=2 python3 tests/check_pairs.py ./bin/fem_cpu ./bin/fem_pairs
check-gpu: bin/fem_cpu bin/fem_cuda
	OMP_NUM_THREADS=4 python3 tests/check.py ./bin/fem_cpu ./bin/fem_cuda
clean:
	rm -rf bin build
