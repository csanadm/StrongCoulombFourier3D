# pp_fsi_3d -- build and reproduce from the repository root.
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CPPFLAGS += -Iinclude
# OpenMP: multithreaded kernel precomputation, prepare_source() and binned evaluation
# (same results as serial). Build without it with `make OMPFLAGS=`.
OMPFLAGS ?= -fopenmp
PYTHON   ?= python3
BUILD    := build
# 1D code StrongCoulombFourier (https://github.com/csanadm/StrongCoulombFourier), needed only for `make checks`
SCF_DIR  ?= ../StrongCoulombFourier

# Minuit2 for the 3D fit example: ROOT's (root-config on PATH), or a standalone build given by
# MINUIT2_DIR (expects MINUIT2_DIR/include/Minuit2/*.h and MINUIT2_DIR/lib/libMinuit2.a or .so)
MINUIT2_DIR ?=
ROOT_CONFIG := $(shell command -v root-config 2>/dev/null)
ifneq ($(MINUIT2_DIR),)
  FIT_FLAGS := -I$(MINUIT2_DIR)/include
  FIT_LIBS  := -L$(MINUIT2_DIR)/lib -lMinuit2
else ifneq ($(ROOT_CONFIG),)
  FIT_FLAGS := $(shell root-config --cflags)
  FIT_LIBS  := $(shell root-config --libs) -lMinuit2
endif

PROGS  := $(BUILD)/test_pp3d $(BUILD)/test_w4_kernel $(BUILD)/test_binned $(BUILD)/run_validation_table $(BUILD)/pp3d_physics_study \
          $(BUILD)/make_example_data_3d
CHECKS := $(BUILD)/decomp $(BUILD)/avg_vs_1d $(BUILD)/sph1d $(BUILD)/i3cmp
HDR    := include/pp_fsi_3d.hpp

.PHONY: all test bench example_data fit3d fit_example study validate figures finiterange checks check_scf clean

all: $(PROGS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_pp3d: tests/test_pp3d.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/test_w4_kernel: tests/test_w4_kernel.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/test_binned: tests/test_binned.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/run_validation_table: paper/run_validation_table.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/pp3d_physics_study: paper/pp3d_physics_study.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/make_example_data_3d: examples/make_example_data_3d.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

# Method A vs B accuracy checks and timing benchmark; W4^(l) kernel of method B vs its two-dimensional form
test: $(BUILD)/test_pp3d $(BUILD)/test_w4_kernel
	./$(BUILD)/test_pp3d
	./$(BUILD)/test_w4_kernel

# PP3DBinnedEvaluator vs evaluate_lcms() on ~100k bins, and timing (1 thread and all threads)
bench: $(BUILD)/test_binned
	./$(BUILD)/test_binned

# ---------------------------------------------------------------- 3D fit example (Minuit2)
example_data: $(BUILD)/make_example_data_3d
	./$(BUILD)/make_example_data_3d $(BUILD)/example_pp3d.txt

$(BUILD)/fit3d_minuit2: examples/fit3d_minuit2.cpp $(HDR) | $(BUILD)
	@if [ -z "$(FIT_LIBS)" ]; then \
		echo "ERROR: fit3d_minuit2 needs Minuit2: put root-config on PATH, or set MINUIT2_DIR=<standalone Minuit2>"; \
		exit 1; \
	fi
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $(FIT_FLAGS) $< $(FIT_LIBS) -o $@

fit3d: $(BUILD)/fit3d_minuit2

fit_example: example_data $(BUILD)/fit3d_minuit2
	./$(BUILD)/fit3d_minuit2 examples/configs/pp3d.cfg

# ---------------------------------------------------------------- paper
# paper/data/*.csv (slices, approximations, cross terms) and the 3D fit test
study: $(BUILD)/pp3d_physics_study
	cd paper && ../$(BUILD)/pp3d_physics_study

# Independent coordinate-space validation (numpy, mpmath)
validate: $(BUILD)/run_validation_table
	cd paper && ../$(BUILD)/run_validation_table > data/validation_cpp.csv && $(PYTHON) validate_coord_table.py

# paper/figures/*.pdf, *.png (numpy, matplotlib)
figures:
	cd paper && $(PYTHON) plot_pp3d.py

# Exact 3D finite-range scan -> paper/data/fr_limits_3d.csv (numpy, scipy, mpmath)
finiterange:
	cd paper && $(PYTHON) finiterange_3d_scan.py

# Cross-checks behind the numbers of the paper (see paper/checks/README.md)
check_scf:
	@if [ ! -f "$(SCF_DIR)/include/fsi_calc.hpp" ]; then \
		echo "ERROR: make checks needs the 1D code: git clone https://github.com/csanadm/StrongCoulombFourier"; \
		echo "       next to this repository, or pass SCF_DIR=/path/to/StrongCoulombFourier"; \
		exit 1; \
	fi

$(BUILD)/decomp: paper/checks/decomp.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/avg_vs_1d: paper/checks/avg_vs_1d.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(CPPFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

$(BUILD)/sph1d: paper/checks/sph1d.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

$(BUILD)/i3cmp: paper/checks/i3cmp.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

checks: check_scf $(CHECKS)
	./$(BUILD)/decomp > paper/checks/decomp_output.txt
	./$(BUILD)/avg_vs_1d > paper/checks/avg_vs_1d_output.txt
	./$(BUILD)/sph1d
	./$(BUILD)/i3cmp

clean:
	rm -rf $(BUILD)
