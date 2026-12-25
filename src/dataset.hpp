#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nn {

struct Dataset {
    std::string name;
    std::vector<std::string> feature_names;
    std::vector<std::string> class_names;
    std::vector<std::vector<double>> X;
    std::vector<int> labels;
    // True for single-output binary datasets (XOR): target is {0.0} or {1.0}.
    // False for multi-class datasets: target is a one-hot vector of num_classes().
    bool binary = false;

    int input_dim() const;
    int num_classes() const { return static_cast<int>(class_names.size()); }
    int output_dim() const { return binary ? 1 : num_classes(); }

    // One target vector per sample, matching output_dim().
    std::vector<std::vector<double>> targets() const;
    void validate() const;
};

struct DatasetPair {
    Dataset train;
    bool has_test = false;
    Dataset test;
};

struct DatasetSplit {
    Dataset train;
    Dataset val;
};

// Built-in XOR: inputs 00, 01, 10, 11; labels 0, 1, 1, 0.
Dataset load_xor_dataset();

// Generic CSV classification loader: header row, feature columns then label
// column (string or integer labels). Rejects malformed rows and non-finite data.
Dataset load_csv_dataset(const std::string& path);

// name = xor | iris | digits. iris is data_dir/iris.csv; digits uses
// data_dir/digits_train.csv and data_dir/digits_test.csv.
DatasetPair load_dataset(const std::string& name, const std::string& data_dir);

// Per-class stratified shuffle split (deterministic for a given seed).
DatasetSplit stratified_split(const Dataset& dataset, double val_fraction, uint64_t seed);

// Concatenates two datasets with identical metadata (e.g. train + test).
Dataset concatenate(const Dataset& a, const Dataset& b);

} // namespace nn
