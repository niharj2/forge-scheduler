placement.so: placement.cpp
	$(CXX) -std=c++20 -Wall -Wextra -O2 -shared -fPIC $< -o $@

.PHONY: test
test: placement.so
	python3 -m unittest -v
