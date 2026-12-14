# pp_fsi_3d -- build and reproduce from the repository root.
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CPPFLAGS += -Iinclude
PYTHON   ?= python3
BUILD    := build
# 1D code StrongCoulombFourier (https://github.com/csanadm/StrongCoulombFourier), needed only for `make checks`
SCF_DIR  ?= ../../pp_FSI/repo

PROGS  := $(BUILD)/test_pp3d $(BUILD)/run_validation_table $(BUILD)/pp3d_physics_study
CHECKS := $(BUILD)/decomp $(BUILD)/avg_vs_1d $(BUILD)/sph1d $(BUILD)/i3cmp
HDR    := include/pp_fsi_3d.hpp

.PHONY: all test study validate figures finiterange checks clean

all: $(PROGS)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_pp3d: tests/test_pp3d.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/run_validation_table: paper/run_validation_table.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/pp3d_physics_study: paper/pp3d_physics_study.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

# Method A vs B accuracy checks and timing benchmark
test: $(BUILD)/test_pp3d
	./$(BUILD)/test_pp3d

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
$(BUILD)/decomp: paper/checks/decomp.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@

$(BUILD)/avg_vs_1d: paper/checks/avg_vs_1d.cpp $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

$(BUILD)/sph1d: paper/checks/sph1d.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

$(BUILD)/i3cmp: paper/checks/i3cmp.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(SCF_DIR)/include $< $(SCF_DIR)/src/fsi_calc.cpp -o $@

checks: $(CHECKS)
	./$(BUILD)/decomp > paper/checks/decomp_output.txt
	./$(BUILD)/avg_vs_1d > paper/checks/avg_vs_1d_output.txt
	./$(BUILD)/sph1d
	./$(BUILD)/i3cmp

clean:
	rm -rf $(BUILD)
