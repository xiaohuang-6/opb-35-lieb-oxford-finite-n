CXX := g++
CXXFLAGS := -O3 -fopenmp -Wall -Wextra
SHFLAGS := -O3 -fopenmp -shared -fPIC -Wall -Wextra

all: libkant.so libkant60.so libkant60_v4.so libipm_adat.so adaptive_refine_v2 n2_clean_q128 n2_deboor_q128 lo_opt_v5 lo_turbo_sa_v6

libkant.so: kantorovich_core.cpp
	$(CXX) $(SHFLAGS) $< -o $@

libkant60.so: kant_n60_pricer.cpp
	$(CXX) $(SHFLAGS) $< -o $@

libkant60_v4.so: kant_n60_pricer_v4.cpp
	$(CXX) $(SHFLAGS) $< -o $@

libipm_adat.so: ipm_adat.cpp
	$(CXX) $(SHFLAGS) $< -o $@

adaptive_refine_v2: adaptive_refine_v2.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

n2_clean_q128: n2_clean_q128.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lquadmath -lm

n2_deboor_q128: n2_deboor_q128.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lquadmath -lm

lo_opt_v5: lo_opt_v5.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

lo_turbo_sa_v6: lo_turbo_sa_v6.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

clean:
	rm -f libkant.so libkant60.so libkant60_v4.so libipm_adat.so adaptive_refine_v2 n2_clean_q128 n2_deboor_q128 lo_opt_v5 lo_turbo_sa_v6
