CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
LDFLAGS ?=

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj
SAN_DIR := $(BUILD_DIR)/san

NN_OBJS := $(OBJ_DIR)/nn.o $(OBJ_DIR)/dataset.o $(OBJ_DIR)/main.o
TEST_OBJS := $(OBJ_DIR)/nn.o $(OBJ_DIR)/dataset.o $(OBJ_DIR)/test_main.o

SAN_FLAGS := -std=c++17 -O1 -g -fno-omit-frame-pointer -Wall -Wextra -Wpedantic \
             -fsanitize=address,undefined
SAN_NN := $(SAN_DIR)/nn
SAN_TEST := $(SAN_DIR)/test_nn
SAN_OBJS_NN := $(SAN_DIR)/nn.o $(SAN_DIR)/dataset.o $(SAN_DIR)/main.o
SAN_OBJS_TEST := $(SAN_DIR)/nn.o $(SAN_DIR)/dataset.o $(SAN_DIR)/test_main.o
SAN_ENV := ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1

.PHONY: all test test-san clean

all: nn

nn: $(NN_OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^

$(OBJ_DIR):
	@mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/%.o: src/%.cpp | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<

$(OBJ_DIR)/test_main.o: tests/test_main.cpp | $(OBJ_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c -o $@ $<

$(BUILD_DIR)/test_nn: $(TEST_OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^

test: nn $(BUILD_DIR)/test_nn
	./$(BUILD_DIR)/test_nn --data-dir data
	python3 tests/cli_test.py ./nn data

$(SAN_DIR):
	@mkdir -p $(SAN_DIR)

$(SAN_DIR)/nn.o: src/nn.cpp | $(SAN_DIR)
	$(CXX) $(SAN_FLAGS) -MMD -MP -c -o $@ $<

$(SAN_DIR)/dataset.o: src/dataset.cpp | $(SAN_DIR)
	$(CXX) $(SAN_FLAGS) -MMD -MP -c -o $@ $<

$(SAN_DIR)/main.o: src/main.cpp | $(SAN_DIR)
	$(CXX) $(SAN_FLAGS) -MMD -MP -c -o $@ $<

$(SAN_DIR)/test_main.o: tests/test_main.cpp | $(SAN_DIR)
	$(CXX) $(SAN_FLAGS) -MMD -MP -c -o $@ $<

$(SAN_NN): $(SAN_OBJS_NN)
	$(CXX) $(SAN_FLAGS) $(LDFLAGS) -o $@ $^

$(SAN_TEST): $(SAN_OBJS_TEST)
	$(CXX) $(SAN_FLAGS) $(LDFLAGS) -o $@ $^

test-san: $(SAN_TEST) $(SAN_NN)
	$(SAN_ENV) ./$(SAN_TEST) --data-dir data
	$(SAN_ENV) python3 tests/cli_test.py ./$(SAN_NN) data

clean:
	rm -rf $(BUILD_DIR) nn

-include $(NN_OBJS:.o=.d) $(OBJ_DIR)/test_main.d
-include $(SAN_DIR)/nn.d $(SAN_DIR)/dataset.d $(SAN_DIR)/main.d $(SAN_DIR)/test_main.d
