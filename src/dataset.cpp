#include "dataset.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nn {

int Dataset::input_dim() const {
    return X.empty() ? 0 : static_cast<int>(X[0].size());
}

std::vector<std::vector<double>> Dataset::targets() const {
    const int k = num_classes();
    const int out_dim = output_dim();
    std::vector<std::vector<double>> result;
    result.reserve(labels.size());
    if (binary) {
        for (int label : labels) {
            if (label < 0 || label > 1) {
                throw std::runtime_error("dataset '" + name + "' contains invalid binary label");
            }
            result.push_back({static_cast<double>(label)});
        }
        return result;
    }
    for (int label : labels) {
        if (label < 0 || label >= k) {
            throw std::runtime_error("dataset '" + name + "' contains invalid class label");
        }
        std::vector<double> row(static_cast<size_t>(out_dim), 0.0);
        row[static_cast<size_t>(label)] = 1.0;
        result.push_back(std::move(row));
    }
    return result;
}

void Dataset::validate() const {
    if (class_names.size() < 2) {
        throw std::runtime_error("dataset '" + name + "' must define at least two classes");
    }
    if (binary && class_names.size() != 2) {
        throw std::runtime_error("binary dataset '" + name + "' must define exactly two classes");
    }
    if (X.size() != labels.size()) {
        throw std::runtime_error("dataset '" + name + "' has mismatched feature and label counts");
    }
    if (X.empty()) {
        throw std::runtime_error("dataset '" + name + "' is empty");
    }
    const size_t dim = X[0].size();
    if (dim == 0) {
        throw std::runtime_error("dataset '" + name + "' has no features");
    }
    if (!feature_names.empty() && feature_names.size() != dim) {
        throw std::runtime_error("dataset '" + name + "' feature names do not match feature count");
    }
    for (size_t n = 0; n < X.size(); ++n) {
        if (X[n].size() != dim) {
            throw std::runtime_error("dataset '" + name + "' has inconsistent feature dimensions");
        }
        for (double v : X[n]) {
            if (!std::isfinite(v)) {
                throw std::runtime_error("dataset '" + name + "' contains non-finite feature values");
            }
        }
        if (labels[n] < 0 || labels[n] >= num_classes()) {
            throw std::runtime_error("dataset '" + name + "' contains an out-of-range label");
        }
    }
    if (binary) {
        for (int label : labels) {
            if (label < 0 || label > 1) {
                throw std::runtime_error("binary dataset '" + name + "' labels must be 0 or 1");
            }
        }
    }
}

Dataset load_xor_dataset() {
    Dataset dataset;
    dataset.name = "xor";
    dataset.feature_names = {"x0", "x1"};
    dataset.class_names = {"0", "1"};
    dataset.binary = true;
    dataset.X = {
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0},
    };
    dataset.labels = {0, 1, 1, 0};
    dataset.validate();
    return dataset;
}

namespace {

std::string trim_copy(const std::string& text) {
    size_t start = 0;
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) {
        ++start;
    }
    size_t end = text.size();
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(start, end - start);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t comma = line.find(',', start);
        if (comma == std::string::npos) {
            fields.push_back(trim_copy(line.substr(start)));
            break;
        }
        fields.push_back(trim_copy(line.substr(start, comma - start)));
        start = comma + 1;
    }
    return fields;
}

double parse_csv_double(const std::string& token, const std::string& where) {
    if (token.empty()) {
        throw std::runtime_error(where + ": empty numeric field");
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw std::runtime_error(where + ": invalid or non-finite number '" + token + "'");
    }
    return value;
}

bool parse_integer_label(const std::string& token, long long& value) {
    if (token.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(token.c_str(), &end, 10);
    if (end == token.c_str() || *end != '\0' || errno == ERANGE) {
        return false;
    }
    value = parsed;
    return true;
}

void shuffle_vector(std::vector<int>& values, std::mt19937_64& rng) {
    for (size_t i = values.size(); i > 1; --i) {
        const size_t j = static_cast<size_t>(rng() % i);
        std::swap(values[i - 1], values[j]);
    }
}

Dataset make_subset(const Dataset& source, const std::vector<int>& indices, const std::string& suffix) {
    Dataset subset;
    subset.name = source.name + suffix;
    subset.feature_names = source.feature_names;
    subset.class_names = source.class_names;
    subset.binary = source.binary;
    subset.X.reserve(indices.size());
    subset.labels.reserve(indices.size());
    for (int index : indices) {
        subset.X.push_back(source.X[static_cast<size_t>(index)]);
        subset.labels.push_back(source.labels[static_cast<size_t>(index)]);
    }
    return subset;
}

} // namespace

Dataset load_csv_dataset(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open dataset file: '" + path + "'");
    }

    Dataset dataset;
    dataset.name = std::filesystem::path(path).stem().string();
    std::vector<std::string> raw_labels;
    std::string line;
    int line_number = 0;
    bool have_header = false;
    size_t feature_count = 0;

    while (std::getline(file, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (trim_copy(line).empty()) {
            continue;
        }
        const std::vector<std::string> fields = split_csv_line(line);
        const std::string where = path + ":" + std::to_string(line_number);
        if (!have_header) {
            if (fields.size() < 2) {
                throw std::runtime_error(where + ": CSV header must contain at least one feature and a label column");
            }
            feature_count = fields.size() - 1;
            dataset.feature_names.assign(fields.begin(), fields.begin() + static_cast<std::ptrdiff_t>(feature_count));
            for (const std::string& name : dataset.feature_names) {
                if (name.empty()) {
                    throw std::runtime_error(where + ": CSV header contains an empty column name");
                }
            }
            if (fields.back().empty()) {
                throw std::runtime_error(where + ": CSV header has an empty label column name");
            }
            have_header = true;
            continue;
        }
        if (fields.size() != feature_count + 1) {
            throw std::runtime_error(where + ": expected " + std::to_string(feature_count + 1) +
                                     " comma-separated fields, got " + std::to_string(fields.size()));
        }
        std::vector<double> features(feature_count);
        for (size_t i = 0; i < feature_count; ++i) {
            features[i] = parse_csv_double(fields[i], where + ": column " + std::to_string(i + 1));
        }
        const std::string& label = fields.back();
        if (label.empty()) {
            throw std::runtime_error(where + ": empty class label");
        }
        dataset.X.push_back(std::move(features));
        raw_labels.push_back(label);
    }
    if (file.bad()) {
        throw std::runtime_error("failed to read dataset file: '" + path + "'");
    }
    if (!have_header) {
        throw std::runtime_error(path + ": empty CSV file (missing header)");
    }
    if (dataset.X.empty()) {
        throw std::runtime_error(path + ": CSV file contains no data rows");
    }

    // Determine class names in a canonical order: numeric if every label is an
    // integer, otherwise lexicographic.
    std::set<std::string> unique_labels(raw_labels.begin(), raw_labels.end());
    std::vector<std::string> class_names(unique_labels.begin(), unique_labels.end());
    bool all_integers = true;
    for (const std::string& label : class_names) {
        long long parsed = 0;
        if (!parse_integer_label(label, parsed)) {
            all_integers = false;
            break;
        }
    }
    if (all_integers) {
        std::sort(class_names.begin(), class_names.end(), [](const std::string& a, const std::string& b) {
            long long va = 0;
            long long vb = 0;
            parse_integer_label(a, va);
            parse_integer_label(b, vb);
            if (va != vb) {
                return va < vb;
            }
            return a < b;
        });
    } else {
        std::sort(class_names.begin(), class_names.end());
    }
    if (class_names.size() < 2) {
        throw std::runtime_error(path + ": dataset must contain at least two classes");
    }
    dataset.class_names = class_names;
    dataset.binary = false;

    std::unordered_map<std::string, int> class_index;
    for (size_t i = 0; i < class_names.size(); ++i) {
        class_index[class_names[i]] = static_cast<int>(i);
    }
    dataset.labels.reserve(raw_labels.size());
    for (const std::string& label : raw_labels) {
        dataset.labels.push_back(class_index.at(label));
    }
    dataset.validate();
    return dataset;
}

DatasetPair load_dataset(const std::string& name, const std::string& data_dir) {
    DatasetPair pair;
    const std::filesystem::path directory(data_dir);
    if (name == "xor") {
        pair.train = load_xor_dataset();
        pair.has_test = false;
        return pair;
    }
    if (name == "iris") {
        pair.train = load_csv_dataset((directory / "iris.csv").string());
        pair.train.name = "iris";
        pair.has_test = false;
        return pair;
    }
    if (name == "digits") {
        pair.train = load_csv_dataset((directory / "digits_train.csv").string());
        pair.train.name = "digits_train";
        pair.test = load_csv_dataset((directory / "digits_test.csv").string());
        pair.test.name = "digits_test";
        if (pair.train.input_dim() != pair.test.input_dim()) {
            throw std::runtime_error("digits train/test feature dimensions do not match");
        }
        if (pair.train.class_names != pair.test.class_names) {
            throw std::runtime_error("digits train/test class labels do not match");
        }
        pair.has_test = true;
        return pair;
    }
    throw std::invalid_argument("unknown dataset '" + name + "' (expected xor, iris, or digits)");
}

DatasetSplit stratified_split(const Dataset& dataset, double val_fraction, uint64_t seed) {
    if (!std::isfinite(val_fraction) || !(val_fraction > 0.0) || !(val_fraction < 1.0)) {
        throw std::invalid_argument("validation fraction must be strictly between 0 and 1");
    }
    dataset.validate();

    std::vector<std::vector<int>> by_class(static_cast<size_t>(dataset.num_classes()));
    for (size_t i = 0; i < dataset.labels.size(); ++i) {
        by_class[static_cast<size_t>(dataset.labels[i])].push_back(static_cast<int>(i));
    }
    std::mt19937_64 rng(seed);
    std::vector<int> train_indices;
    std::vector<int> val_indices;
    for (auto& indices : by_class) {
        if (indices.empty()) {
            continue;
        }
        shuffle_vector(indices, rng);
        const size_t n = indices.size();
        size_t n_val = static_cast<size_t>(std::llround(static_cast<double>(n) * val_fraction));
        if (n >= 2) {
            n_val = std::max<size_t>(1, std::min<size_t>(n_val, n - 1));
        } else {
            n_val = 0;
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            if (i < n_val) {
                val_indices.push_back(indices[i]);
            } else {
                train_indices.push_back(indices[i]);
            }
        }
    }
    if (train_indices.empty() || val_indices.empty()) {
        throw std::invalid_argument("cannot create a non-empty stratified split from this dataset");
    }
    std::sort(train_indices.begin(), train_indices.end());
    std::sort(val_indices.begin(), val_indices.end());

    DatasetSplit split;
    split.train = make_subset(dataset, train_indices, " (train)");
    split.val = make_subset(dataset, val_indices, " (val)");
    split.train.validate();
    split.val.validate();
    return split;
}

Dataset concatenate(const Dataset& a, const Dataset& b) {
    if (a.input_dim() != b.input_dim()) {
        throw std::invalid_argument("cannot concatenate datasets with different feature dimensions");
    }
    if (a.class_names != b.class_names || a.binary != b.binary) {
        throw std::invalid_argument("cannot concatenate datasets with different class definitions");
    }
    Dataset result;
    result.name = a.name + "+" + b.name;
    result.feature_names = a.feature_names;
    result.class_names = a.class_names;
    result.binary = a.binary;
    result.X = a.X;
    result.X.insert(result.X.end(), b.X.begin(), b.X.end());
    result.labels = a.labels;
    result.labels.insert(result.labels.end(), b.labels.begin(), b.labels.end());
    if (!result.X.empty()) {
        result.validate();
    }
    return result;
}

} // namespace nn
