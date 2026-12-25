CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fPIC -pthread
NVCC := nvcc
# sm_89 = Ada Lovelace (RTX 4060 Laptop). Override with CUDA_ARCH=sm_86 etc. if needed.
CUDA_ARCH ?= sm_89

.PHONY: all cpu cuda bench clean

all: cpu

cpu: libacquire_env.so

libacquire_env.so: acquire_env.cpp acquire_core.h
	$(CXX) $(CXXFLAGS) -shared acquire_env.cpp -o libacquire_env.so

cuda: libacquire_cuda.so acquire_cuda_bench

libacquire_cuda.so: acquire_cuda.cu acquire_core.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared acquire_cuda.cu -o libacquire_cuda.so

acquire_cuda_bench: acquire_cuda.cu acquire_core.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -DACQ_CUDA_MAIN acquire_cuda.cu -o acquire_cuda_bench

bench: cuda
	./acquire_cuda_bench 16384 4

clean:
	rm -f libacquire_env.so libacquire_cuda.so acquire_cuda_bench
