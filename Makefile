# SPDX-License-Identifier: Apache-2.0
# ModuQB2 top-level build: 4x Blackhole P300c + Zen 5 AVX-512 hybrid inference engine.

CXX ?= g++

RUNTIME_DIR := runtime/blackhole
FW_INC      := $(RUNTIME_DIR)/build/brisc_bh_gsq.inc
FW_SRCS     := $(RUNTIME_DIR)/src/bh_gsq_entry.S \
               $(RUNTIME_DIR)/src/brisc_bh_gsq.cpp \
               $(RUNTIME_DIR)/src/bh_gsq.ld \
               $(RUNTIME_DIR)/src/bh_gsq_abi.h \
               $(RUNTIME_DIR)/src/bh_gsq_kernels.sfpu \
               $(RUNTIME_DIR)/tools/sfpu.py

RUNTIME_CXXFLAGS := -O3 -std=gnu++20 -march=x86-64-v4 -ffp-contract=off \
                    -I$(RUNTIME_DIR)/src -I$(RUNTIME_DIR)/build

CXXFLAGS := -O3 -std=gnu++20 -march=native -fopenmp \
            -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations \
            -Iengine -Iengine/common -Iengine/host -Iengine/quant -Iengine/kv -Iengine/spec -Iengine/models \
            -I$(RUNTIME_DIR)/src -I$(RUNTIME_DIR)/build \
            -isystem third_party/ggml/include -isystem third_party/ggml/src

LDFLAGS := -lpthread -lm

GGML_CPU_LIB  := build/ggml/src/libggml-cpu.a
GGML_BASE_LIB := build/ggml/src/libggml-base.a
GGML_LIBS     := $(GGML_CPU_LIB) $(GGML_BASE_LIB)

RUNTIME_OBJS := build/bh_gsq_device.o build/bh_gsq_quant.o

COMMON_SRCS := engine/common/gguf.cpp \
               engine/common/tensor.cpp \
               engine/common/unicode.cpp \
               engine/common/sampling.cpp \
               engine/common/json.cpp

HOST_SRCS := engine/host/cpu_lane.cpp \
             engine/host/iq_tables.cpp

COMMON_OBJS := $(patsubst engine/common/%.cpp,build/obj/%.o,$(COMMON_SRCS))
HOST_OBJS   := $(patsubst engine/host/%.cpp,build/obj/%.o,$(HOST_SRCS))
ENGINE_OBJS := $(COMMON_OBJS) $(HOST_OBJS)
ENGINE_HDRS := $(wildcard engine/*.h engine/*/*.h)

DEPS := $(RUNTIME_OBJS:.o=.d) $(ENGINE_OBJS:.o=.d)

.PHONY: all firmware bench test clean

all: build/moduqb2 build/test-cpu-simd build/test-kv-engine build/test-tier-manager build/test-spec-engine build/test-x280-plane build/test-loop-graph build/test-m4-kv build/test-gsq-rco-v2 build/test-m6-topology-ttc

build:
	mkdir -p $@

build/obj:
	mkdir -p $@

# CPU-only ggml static libraries (single configure/build, parallel-safe under make -j)
$(GGML_CPU_LIB): third_party/ggml/CMakeLists.txt
	cmake -S third_party/ggml -B build/ggml $(if $(shell command -v ninja 2>/dev/null),-G Ninja,) \
	  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_NATIVE=ON \
	  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
	cmake --build build/ggml --target ggml-cpu ggml-base -j $$(nproc)

$(GGML_BASE_LIB): $(GGML_CPU_LIB)
	@test -f $@ || cmake --build build/ggml --target ggml-base -j $$(nproc)

# Blackhole BRISC firmware binary header
$(FW_INC): $(FW_SRCS)
	$(MAKE) -C $(RUNTIME_DIR) build/brisc_bh_gsq.inc

# Blackhole host runtime objects
build/bh_gsq_device.o: $(RUNTIME_DIR)/src/bh_gsq_device.cpp $(FW_INC) | build
	$(CXX) $(RUNTIME_CXXFLAGS) -MMD -MP -c -o $@ $<

build/bh_gsq_quant.o: $(RUNTIME_DIR)/src/bh_gsq_quant.cpp | build
	$(CXX) $(RUNTIME_CXXFLAGS) -MMD -MP -c -o $@ $<

# Engine common & host objects
build/obj/%.o: engine/common/%.cpp | build/obj
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<

build/obj/%.o: engine/host/%.cpp | build/obj
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<

# ModuQB2 hybrid TP=4 inference engine binary
build/moduqb2: engine/main.cpp $(ENGINE_HDRS) $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(FW_INC) | build
	$(CXX) $(CXXFLAGS) -o $@ engine/main.cpp $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(LDFLAGS)

# Device-free Zen 5 AVX-512 SIMD unit test & microbenchmark
build/test-cpu-simd: tests/test_cpu_simd.cpp engine/host/cpu_simd.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_cpu_simd.cpp $(LDFLAGS)

# Device-free unified kv-engine unit test & AVX-512 microbenchmark (kKvFp4, TaSQ-VQ8, PQ4 FastScan, PrefixStore)
build/test-kv-engine: tests/test_kv_engine.cpp engine/kv/kv_fp4.h engine/kv/tasq_indexer.h engine/kv/pq_cold_index.h engine/kv/prefix_store.h build/bh_gsq_quant.o | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_kv_engine.cpp build/bh_gsq_quant.o $(LDFLAGS)

# Device-free 3-tier expert residency & thermal pacer unit test (read-only sysfs probe)
build/test-tier-manager: tests/test_tier_manager.cpp engine/host/tier_manager.h engine/host/thermal_pacer.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_tier_manager.cpp $(LDFLAGS)

# Device-free M3.3 Universal Speculative Engine unit test (Comb Tree, PRICE, Top64, Chi2 Lossless T>0)
build/test-spec-engine: tests/test_spec_engine.cpp engine/spec/spec_api.h engine/spec/spec_tree.h engine/spec/lossless_verify.h engine/host/cpu_simd.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_spec_engine.cpp $(LDFLAGS)

# Device-free M3.2 SiFive X280 RVV 1.0 co-processor plane unit test (Q2Queue, 16-core mailbox sim, parity)
build/test-x280-plane: tests/test_x280_plane.cpp runtime/x280/x280_abi.h runtime/x280/x280_mailbox.h runtime/x280/x280_plane.h | build
	$(CXX) $(CXXFLAGS) -Iruntime/x280 -o $@ tests/test_x280_plane.cpp $(LDFLAGS)

# Device-free M4 LoopGraph IR & all 9 roster model specs unit test
build/test-loop-graph: tests/test_loop_graph.cpp engine/models/model_spec.h engine/models/roster_specs.h engine/models/loop_graph.h engine/kv/kv_arena.h build/obj/json.o | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_loop_graph.cpp build/obj/json.o $(LDFLAGS)

# Device-free M4 OptR INT2 & LoopVQ compressed KV engine unit test & AVX-512 bake-off
build/test-m4-kv: tests/test_m4_kv.cpp engine/kv/optr_kv.h engine/kv/loop_vq.h engine/kv/kv_fp4.h engine/host/cpu_simd.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_m4_kv.cpp $(LDFLAGS)

# Device-free M5.1 Blackhole-Native GSQ-RCO v2 unit test & bake-off (H32, LDLQ, TB1920, Asym RCO, MXFP4 Along-K)
build/test-gsq-rco-v2: tests/test_gsq_rco_v2.cpp engine/quant/gsq_rco_v2.h engine/quant/quant_api.h build/bh_gsq_quant.o | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_gsq_rco_v2.cpp build/bh_gsq_quant.o $(LDFLAGS)

# Device-free M6.2 Multi-Topology Planner (1x P150a, QB2 4x BH, 8x BH) & Extended TTC (Ouro, Huginn) unit test
build/test-m6-topology-ttc: tests/test_m6_topology_ttc.cpp engine/models/topology_ttc.h engine/models/loop_graph.h engine/models/roster_specs.h engine/models/model_spec.h engine/kv/kv_arena.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_m6_topology_ttc.cpp $(LDFLAGS)

# Device-free Live TaSQ-128 Two-Stage Sparse Indexer (18 B/row, 32K..1M) recall & latency suite
build/test-tasq-live: tests/test_tasq_live_indexer.cpp engine/kv/tasq_live_indexer.h engine/kv/kv_fp4.h engine/host/cpu_simd.h | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_tasq_live_indexer.cpp $(LDFLAGS)

# Device-free DS4.1 Continuous Batching (B=1..32) + M5 RcoAsym + SFPU SITU/ReLU2 + per-slot Top64 unit tests
build/test-ds41-cb: tests/test_ds41_cb_unit.cpp engine/kv/kv_fp4.h engine/host/cpu_simd.h engine/host/tp4_pool.h build/bh_gsq_quant.o | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_ds41_cb_unit.cpp build/bh_gsq_quant.o $(LDFLAGS)

# Device-free NemoChonk-Nano-95B (GDP Householder-3, 3-stream Wide Residual, ReLU2-clamp16, Indexer) math unit tests
build/test-nemochonk-math: tests/test_nemochonk_math.cpp engine/models/nemochonk_engine.h $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_nemochonk_math.cpp $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(LDFLAGS)

# Device-free Hy4.1-Flash (4-stream iHC, DDR5 Engram hash/gate, kpool=4 Indexer, Gated-MLA) math unit tests
build/test-hy41-math: tests/test_hy41_math.cpp engine/models/hy41_engine.h $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) | build
	$(CXX) $(CXXFLAGS) -o $@ tests/test_hy41_math.cpp $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(LDFLAGS)

# Wave 4A Inkling-2-Mini (26.4B, 24L->48 visits 12L x 3 Looped) 4-chip Blackhole silicon runner
build/bench-inkling2-silicon: tests/bench_inkling2_silicon.cpp engine/models/inkling2_adapter.h engine/models/loop_graph.h engine/models/roster_specs.h engine/kv/loop_vq.h $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(FW_INC) | build
	$(CXX) $(CXXFLAGS) -o $@ tests/bench_inkling2_silicon.cpp $(RUNTIME_OBJS) $(ENGINE_OBJS) $(GGML_LIBS) $(LDFLAGS)

firmware:
	$(MAKE) -C $(RUNTIME_DIR) all check
	$(MAKE) -C runtime/x280 all check

bench:
	$(MAKE) -C $(RUNTIME_DIR) build/bench-m5-silicon build/bench-erisc-ring build/bench-m5-cycles

test: build/test-cpu-simd build/test-kv-engine build/test-tier-manager build/test-spec-engine build/test-x280-plane build/test-loop-graph build/test-m4-kv build/test-gsq-rco-v2 build/test-m6-topology-ttc build/test-tasq-live build/test-ds41-cb build/test-nemochonk-math build/test-hy41-math
	$(MAKE) -C $(RUNTIME_DIR) test
	$(MAKE) -C runtime/x280 all check
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-cpu-simd
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-kv-engine
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-tasq-live
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-ds41-cb
	./build/test-tier-manager
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-spec-engine
	./build/test-x280-plane
	./build/test-loop-graph
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-m4-kv
	OMP_NUM_THREADS=8 GOMP_CPU_AFFINITY=0-7 OMP_WAIT_POLICY=ACTIVE ./build/test-gsq-rco-v2
	./build/test-m6-topology-ttc
	./build/test-nemochonk-math
	./build/test-hy41-math
	python3 tests/test_server.py
	python3 tests/test_eval_suite.py

clean:
	rm -rf build && $(MAKE) -C $(RUNTIME_DIR) clean

-include $(DEPS)
