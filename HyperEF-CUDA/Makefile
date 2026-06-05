NVCC      = nvcc
ARCH      = -arch=sm_70
OPT       = -O3 --use_fast_math
NVCCFLAGS = $(ARCH) $(OPT) -std=c++17 --extended-lambda -Xcompiler -fopenmp
LIBS      = -lcusparse -lcublas -lcusolver -lgomp -lnvToolsExt

hyperef: hyperef.cu
	mkdir -p tmp && TMPDIR=$$(pwd)/tmp $(NVCC) $(NVCCFLAGS) -o $@ $< $(LIBS)

run: hyperef
	./hyperef data/sample.hgr 1.0 1 4

clean:
	rm -f hyperef
	rm -rf tmp

.PHONY: run clean
