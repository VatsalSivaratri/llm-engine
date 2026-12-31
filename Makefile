# make warp T=256   builds what it needs, then runs it
NVCC ?= nvcc
NCU  ?= ncu
T    ?= 256

KERNELS := $(patsubst kernels/%.cu,build/%,$(wildcard kernels/*.cu))

.PHONY: all data naive warp copy test sweep sanitize profile clean engine

all: $(KERNELS)

build/%_debug: kernels/%.cu
	@mkdir -p build
	$(NVCC) -lineinfo $< -o $@

build/%: kernels/%.cu
	@mkdir -p build
	$(NVCC) $< -o $@

data: build/W.bin
build/W.bin: scripts/make_data.py
	@mkdir -p build
	cd build && python3 ../scripts/make_data.py

naive: build/matvec_naive data
	cd build && ./matvec_naive && echo && python3 ../scripts/check.py

warp: build/matvec_warp data
	cd build && ./matvec_warp $(T) && python3 ../scripts/check.py

sweep: build/matvec_warp data
	cd build && for t in 32 64 128 256 512 1024; do echo "threads per block: $$t"; ./matvec_warp $$t; done

copy: build/copy
	cd build && ./copy 0 1 && ./copy 1 1

test: build/matvec_warp
	python3 scripts/test_shapes.py build/matvec_warp $(T)

sanitize: build/matvec_warp_debug data
	cd build && compute-sanitizer ./matvec_warp_debug $(T)

engine:
	mkdir -p build && nvcc -O2 engine/engine.cu -o build/engine

# Needs permission to read GPU counters. Works on Colab, not on Kaggle.
profile: build/matvec_warp data
	cd build && $(NCU) --launch-skip 1000 --launch-count 1 --clock-control none \
	    --section SpeedOfLight --section Occupancy --section WarpStateStats ./matvec_warp $(T)


clean:
	rm -rf build
