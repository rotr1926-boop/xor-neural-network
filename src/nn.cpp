#include "nn.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nn {

const char* activation_name(Activation activation) {
    switch (activation) {
        case Activation::Sigmoid: return "sigmoid";
        case Activation::Tanh: return "tanh";
        case Activation::Relu: return "relu";
    }
    return "unknown";
}

const char* output_type_name(OutputType output_type) {
    switch (output_type) {
        case OutputType::Sigmoid: return "sigmoid";
        case OutputType::Softmax: return "softmax";
    }
    return "unknown";
}

const char* loss_type_name(LossType loss_type) {
    switch (loss_type) {
        case LossType::MSE: return "mse";
        case LossType::CrossEntropy: return "cross-entropy";
    }
    return "unknown";
}

bool parse_activation(const std::string& text, Activation& out) {
    if (text == "sigmoid") {
        out = Activation::Sigmoid;
        return true;
    }
    if (text == "tanh") {
        out = Activation::Tanh;
        return true;
    }
    if (text == "relu") {
        out = Activation::Relu;
        return true;
    }
    return false;
}

bool parse_output_type(const std::string& text, OutputType& out) {
    if (text == "sigmoid") {
        out = OutputType::Sigmoid;
        return true;
    }
    if (text == "softmax") {
        out = OutputType::Softmax;
        return true;
    }
    return false;
}

bool parse_loss_type(const std::string& text, LossType& out) {
    if (text == "mse") {
        out = LossType::MSE;
        return true;
    }
    if (text == "cross-entropy" || text == "crossentropy" || text == "ce") {
        out = LossType::CrossEntropy;
        return true;
    }
    return false;
}

double sigmoid(double z) {
    if (z >= 0.0) {
        const double e = std::exp(-z);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(z);
    return e / (1.0 + e);
}

double log_softmax_at(const std::vector<double>& logits, int index) {
    if (logits.empty()) {
        throw std::invalid_argument("log_softmax_at called with empty logits");
    }
    if (index < 0 || index >= static_cast<int>(logits.size())) {
        throw std::out_of_range("log_softmax_at index out of range");
    }
    double max_value = logits[0];
    for (double v : logits) {
        if (v > max_value) {
            max_value = v;
        }
    }
    if (!std::isfinite(max_value)) {
        if (max_value == std::numeric_limits<double>::infinity()) {
            int infinite_count = 0;
            for (double v : logits) {
                if (v == max_value) {
                    ++infinite_count;
                }
            }
            return logits[index] == max_value ? -std::log(static_cast<double>(infinite_count))
                                             : -std::numeric_limits<double>::infinity();
        }
        // All logits are -inf: softmax is uniform.
        return -std::log(static_cast<double>(logits.size()));
    }
    double sum_exp = 0.0;
    for (double v : logits) {
        sum_exp += std::exp(v - max_value);
    }
    return (logits[index] - max_value) - std::log(sum_exp);
}

namespace {

constexpr int kMaxDimension = 1000000;
constexpr int kMaxWeightLayers = 64;
constexpr long long kMaxWeightCount = 50000000LL;

double uniform01(std::mt19937_64& rng) {
    // 53 random bits give a deterministic, platform-independent uniform double.
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
}

void shuffle_indices(std::vector<int>& indices, std::mt19937_64& rng) {
    for (size_t i = indices.size(); i > 1; --i) {
        const size_t j = static_cast<size_t>(rng() % i);
        std::swap(indices[i - 1], indices[j]);
    }
}

void softmax_stable(const std::vector<double>& z, std::vector<double>& out) {
    out.assign(z.size(), 0.0);
    int positive_infinities = 0;
    bool has_nan = false;
    double max_value = -std::numeric_limits<double>::infinity();
    for (double v : z) {
        if (std::isnan(v)) {
            has_nan = true;
            break;
        }
        if (v == std::numeric_limits<double>::infinity()) {
            ++positive_infinities;
        }
        if (v > max_value) {
            max_value = v;
        }
    }
    if (has_nan) {
        out.assign(z.size(), std::numeric_limits<double>::quiet_NaN());
        return;
    }
    if (positive_infinities > 0) {
        const double share = 1.0 / static_cast<double>(positive_infinities);
        for (size_t i = 0; i < z.size(); ++i) {
            if (z[i] == std::numeric_limits<double>::infinity()) {
                out[i] = share;
            }
        }
        return;
    }
    if (!std::isfinite(max_value)) {
        // All logits are -infinity; return a uniform distribution.
        out.assign(z.size(), 1.0 / static_cast<double>(z.size()));
        return;
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = std::exp(z[i] - max_value);
        sum_exp += out[i];
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        out.assign(z.size(), 1.0 / static_cast<double>(z.size()));
        return;
    }
    for (double& v : out) {
        v /= sum_exp;
    }
}

void apply_hidden_activation(Activation activation, double z, double& out) {
    switch (activation) {
        case Activation::Sigmoid: out = sigmoid(z); break;
        case Activation::Tanh: out = std::tanh(z); break;
        case Activation::Relu: out = z > 0.0 ? z : 0.0; break;
    }
}

double hidden_activation_derivative(Activation activation, double z, double a) {
    switch (activation) {
        case Activation::Sigmoid: return a * (1.0 - a);
        case Activation::Tanh: return 1.0 - a * a;
        case Activation::Relu: return z > 0.0 ? 1.0 : 0.0;
    }
    return 0.0;
}

void validate_target(const std::vector<double>& target, int expected_size) {
    if (static_cast<int>(target.size()) != expected_size) {
        throw std::invalid_argument("target vector has " + std::to_string(target.size()) +
                                    " values, expected output dimension " + std::to_string(expected_size));
    }
    for (double v : target) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("target vector contains a non-finite value");
        }
    }
}

std::string trim(const std::string& text) {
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

std::vector<std::string> split_whitespace(const std::string& text) {
    std::vector<std::string> tokens;
    std::istringstream stream(text);
    std::string token;
    while (stream >> token) {
        tokens.push_back(token);
    }
    return tokens;
}

int parse_int_token(const std::string& token, const std::string& context, long long min_value, long long max_value) {
    if (token.empty()) {
        throw std::runtime_error(context + ": empty integer token");
    }
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(token.c_str(), &end, 10);
    if (end == token.c_str() || *end != '\0' || errno == ERANGE || value < min_value || value > max_value) {
        throw std::runtime_error(context + ": invalid integer or out-of-range value '" + token + "'");
    }
    return static_cast<int>(value);
}

double parse_double_token(const std::string& token, const std::string& context) {
    if (token.empty()) {
        throw std::runtime_error(context + ": empty numeric token");
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
        throw std::runtime_error(context + ": invalid or non-finite number '" + token + "'");
    }
    return value;
}

} // namespace

MLP MLP::create(const std::vector<int>& layer_sizes,
                const std::vector<Activation>& hidden_activations,
                OutputType output_type,
                LossType loss_type,
                uint64_t seed) {
    if (layer_sizes.size() < 2) {
        throw std::invalid_argument("network requires at least an input and an output layer");
    }
    if (layer_sizes.size() > static_cast<size_t>(kMaxWeightLayers) + 1) {
        throw std::invalid_argument("network has too many layers (maximum " + std::to_string(kMaxWeightLayers) + ")");
    }
    long long total_weights = 0;
    for (int dim : layer_sizes) {
        if (dim < 1 || dim > kMaxDimension) {
            throw std::invalid_argument("layer dimensions must be between 1 and " + std::to_string(kMaxDimension));
        }
    }
    for (size_t i = 1; i < layer_sizes.size(); ++i) {
        total_weights += static_cast<long long>(layer_sizes[i - 1]) * layer_sizes[i];
        if (total_weights > kMaxWeightCount) {
            throw std::invalid_argument("network is too large (maximum " + std::to_string(kMaxWeightCount) + " weights)");
        }
    }
    const size_t hidden_count = layer_sizes.size() - 2;
    if (hidden_activations.size() != hidden_count) {
        throw std::invalid_argument("expected " + std::to_string(hidden_count) + " hidden activations, got " +
                                    std::to_string(hidden_activations.size()));
    }

    MLP net;
    net.input_dim_ = layer_sizes.front();
    net.output_type_ = output_type;
    net.loss_type_ = loss_type;
    net.layers_.resize(layer_sizes.size() - 1);

    std::mt19937_64 rng(seed);
    for (size_t l = 0; l < net.layers_.size(); ++l) {
        Layer& layer = net.layers_[l];
        layer.in_dim = layer_sizes[l];
        layer.out_dim = layer_sizes[l + 1];
        const bool is_hidden = l < hidden_count;
        layer.activation = is_hidden ? hidden_activations[l] : Activation::Sigmoid;
        double limit = 0.0;
        if (is_hidden && layer.activation == Activation::Relu) {
            limit = std::sqrt(6.0 / static_cast<double>(layer.in_dim)); // He uniform
        } else {
            limit = std::sqrt(6.0 / static_cast<double>(layer.in_dim + layer.out_dim)); // Xavier uniform
        }
        layer.weights.resize(static_cast<size_t>(layer.in_dim) * static_cast<size_t>(layer.out_dim));
        for (double& w : layer.weights) {
            w = (2.0 * uniform01(rng) - 1.0) * limit;
        }
        layer.biases.assign(static_cast<size_t>(layer.out_dim), 0.0);
    }
    return net;
}

int MLP::output_dim() const {
    return layers_.empty() ? 0 : layers_.back().out_dim;
}

void MLP::set_class_names(const std::vector<std::string>& names) {
    if (!names.empty()) {
        if (output_dim() == 1) {
            if (names.size() != 2) {
                throw std::invalid_argument("a single-output model needs exactly 2 class names");
            }
        } else if (static_cast<int>(names.size()) != output_dim()) {
            throw std::invalid_argument("expected " + std::to_string(output_dim()) + " class names, got " +
                                        std::to_string(names.size()));
        }
        for (const std::string& name : names) {
            if (name.empty()) {
                throw std::invalid_argument("class names must not be empty");
            }
            for (char c : name) {
                if (std::isspace(static_cast<unsigned char>(c))) {
                    throw std::invalid_argument("class names must not contain whitespace");
                }
            }
        }
        for (size_t i = 0; i < names.size(); ++i) {
            for (size_t j = i + 1; j < names.size(); ++j) {
                if (names[i] == names[j]) {
                    throw std::invalid_argument("class names must be unique");
                }
            }
        }
    }
    class_names_ = names;
}

void MLP::set_normalization(const std::vector<double>& mean, const std::vector<double>& stddev) {
    if (static_cast<int>(mean.size()) != input_dim_ || static_cast<int>(stddev.size()) != input_dim_) {
        throw std::invalid_argument("normalization vectors must match input dimension " + std::to_string(input_dim_));
    }
    for (int i = 0; i < input_dim_; ++i) {
        if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) || !(stddev[i] > 0.0)) {
            throw std::invalid_argument("normalization requires finite means and strictly positive finite stddevs");
        }
    }
    input_mean_ = mean;
    input_std_ = stddev;
}

void MLP::clear_normalization() {
    input_mean_.clear();
    input_std_.clear();
}

std::vector<double> MLP::normalize_input(const std::vector<double>& input) const {
    if (static_cast<int>(input.size()) != input_dim_) {
        throw std::invalid_argument("input vector has " + std::to_string(input.size()) +
                                    " values, expected " + std::to_string(input_dim_));
    }
    std::vector<double> normalized(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i])) {
            throw std::invalid_argument("input vector contains a non-finite value");
        }
        normalized[i] = has_normalization() ? (input[i] - input_mean_[i]) / input_std_[i] : input[i];
    }
    return normalized;
}

void MLP::forward_normalized(const std::vector<double>& x, Cache& cache) const {
    if (layers_.empty()) {
        throw std::logic_error("cannot run forward pass on an empty network");
    }
    const size_t layer_count = layers_.size();
    cache.z.assign(layer_count, {});
    cache.a.assign(layer_count + 1, {});
    cache.a[0] = x;

    for (size_t l = 0; l < layer_count; ++l) {
        const Layer& layer = layers_[l];
        cache.z[l].resize(static_cast<size_t>(layer.out_dim));
        for (int j = 0; j < layer.out_dim; ++j) {
            double sum = layer.biases[static_cast<size_t>(j)];
            const double* weights = layer.weights.data() + static_cast<size_t>(j) * layer.in_dim;
            for (int i = 0; i < layer.in_dim; ++i) {
                sum += weights[i] * cache.a[l][static_cast<size_t>(i)];
            }
            cache.z[l][static_cast<size_t>(j)] = sum;
        }
        cache.a[l + 1].resize(static_cast<size_t>(layer.out_dim));
        if (l + 1 == layer_count) {
            if (output_type_ == OutputType::Sigmoid) {
                for (int j = 0; j < layer.out_dim; ++j) {
                    cache.a[l + 1][static_cast<size_t>(j)] = sigmoid(cache.z[l][static_cast<size_t>(j)]);
                }
            } else {
                softmax_stable(cache.z[l], cache.a[l + 1]);
            }
        } else {
            for (int j = 0; j < layer.out_dim; ++j) {
                apply_hidden_activation(layer.activation, cache.z[l][static_cast<size_t>(j)],
                                        cache.a[l + 1][static_cast<size_t>(j)]);
            }
        }
    }
}

double MLP::compute_loss(const Cache& cache, const std::vector<double>& target) const {
    const std::vector<double>& output = cache.a.back();
    const std::vector<double>& logits = cache.z.back();
    const int k = output_dim();

    if (loss_type_ == LossType::MSE) {
        double sum_squared = 0.0;
        for (int j = 0; j < k; ++j) {
            const double diff = output[static_cast<size_t>(j)] - target[static_cast<size_t>(j)];
            sum_squared += diff * diff;
        }
        return sum_squared / (2.0 * static_cast<double>(k));
    }

    if (output_type_ == OutputType::Sigmoid) {
        // Stable binary cross-entropy from logits:
        // max(z, 0) - z*y + log(1 + exp(-|z|)).
        double sum = 0.0;
        for (int j = 0; j < k; ++j) {
            const double z = logits[static_cast<size_t>(j)];
            const double y = target[static_cast<size_t>(j)];
            const double softplus = (z > 0.0 ? z : 0.0) + std::log1p(std::exp(-std::fabs(z)));
            sum += softplus - z * y;
        }
        return sum;
    }

    // Softmax cross-entropy via log-sum-exp. Supports soft one-hot targets too.
    double max_logit = logits[0];
    for (double z : logits) {
        if (z > max_logit) {
            max_logit = z;
        }
    }
    if (!std::isfinite(max_logit)) {
        // Fall back to the scalar log_softmax definition for extreme logits.
        double sum = 0.0;
        for (int j = 0; j < k; ++j) {
            const double y = target[static_cast<size_t>(j)];
            if (y != 0.0) {
                sum -= y * log_softmax_at(logits, j);
            }
        }
        return sum;
    }
    double sum_exp = 0.0;
    for (double z : logits) {
        sum_exp += std::exp(z - max_logit);
    }
    const double log_sum_exp = max_logit + std::log(sum_exp);
    double sum_y = 0.0;
    double dot = 0.0;
    for (int j = 0; j < k; ++j) {
        const double y = target[static_cast<size_t>(j)];
        sum_y += y;
        dot += y * logits[static_cast<size_t>(j)];
    }
    return sum_y * log_sum_exp - dot;
}

double MLP::backward_accumulate(const Cache& cache,
                                const std::vector<double>& target,
                                std::vector<std::vector<double>>* weight_grads,
                                std::vector<std::vector<double>>* bias_grads) const {
    const size_t layer_count = layers_.size();
    const std::vector<double>& output = cache.a.back();
    const int k = output_dim();

    std::vector<double> delta(static_cast<size_t>(k));
    const double inv_k = 1.0 / static_cast<double>(k);

    if (output_type_ == OutputType::Sigmoid) {
        if (loss_type_ == LossType::CrossEntropy) {
            for (int j = 0; j < k; ++j) {
                delta[static_cast<size_t>(j)] = output[static_cast<size_t>(j)] - target[static_cast<size_t>(j)];
            }
        } else {
            for (int j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(j);
                const double grad_a = (output[idx] - target[idx]) * inv_k;
                delta[idx] = grad_a * output[idx] * (1.0 - output[idx]);
            }
        }
    } else {
        if (loss_type_ == LossType::CrossEntropy) {
            double sum_y = 0.0;
            for (double y : target) {
                sum_y += y;
            }
            for (int j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(j);
                delta[idx] = sum_y * output[idx] - target[idx];
            }
        } else {
            std::vector<double> grad_a(static_cast<size_t>(k));
            double dot = 0.0;
            for (int j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(j);
                grad_a[idx] = (output[idx] - target[idx]) * inv_k;
                dot += output[idx] * grad_a[idx];
            }
            for (int j = 0; j < k; ++j) {
                const size_t idx = static_cast<size_t>(j);
                delta[idx] = output[idx] * (grad_a[idx] - dot);
            }
        }
    }

    const double loss_value = compute_loss(cache, target);

    std::vector<double> delta_prev;
    for (size_t l = layer_count; l-- > 0;) {
        const Layer& layer = layers_[l];
        const std::vector<double>& a_prev = cache.a[l];
        std::vector<double>& gw = (*weight_grads)[l];
        std::vector<double>& gb = (*bias_grads)[l];

        for (int j = 0; j < layer.out_dim; ++j) {
            const double dj = delta[static_cast<size_t>(j)];
            gb[static_cast<size_t>(j)] += dj;
            double* w_grad = gw.data() + static_cast<size_t>(j) * layer.in_dim;
            for (int i = 0; i < layer.in_dim; ++i) {
                w_grad[i] += dj * a_prev[static_cast<size_t>(i)];
            }
        }

        if (l > 0) {
            delta_prev.assign(static_cast<size_t>(layer.in_dim), 0.0);
            for (int j = 0; j < layer.out_dim; ++j) {
                const double dj = delta[static_cast<size_t>(j)];
                const double* weights = layer.weights.data() + static_cast<size_t>(j) * layer.in_dim;
                for (int i = 0; i < layer.in_dim; ++i) {
                    delta_prev[static_cast<size_t>(i)] += weights[i] * dj;
                }
            }
            const Layer& previous = layers_[l - 1];
            for (int i = 0; i < layer.in_dim; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const double deriv = hidden_activation_derivative(previous.activation,
                                                                  cache.z[l - 1][idx],
                                                                  cache.a[l][idx]);
                delta_prev[idx] *= deriv;
            }
            delta.swap(delta_prev);
        }
    }
    return loss_value;
}

std::vector<double> MLP::predict_probabilities(const std::vector<double>& input) const {
    const std::vector<double> normalized = normalize_input(input);
    Cache cache;
    forward_normalized(normalized, cache);
    return cache.a.back();
}

int MLP::argmax(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("argmax called with empty vector");
    }
    size_t best = 0;
    for (size_t i = 1; i < values.size(); ++i) {
        if (values[i] > values[best]) {
            best = i;
        }
    }
    return static_cast<int>(best);
}

int MLP::predict_class(const std::vector<double>& input) const {
    const std::vector<double> probabilities = predict_probabilities(input);
    if (output_type_ == OutputType::Sigmoid && probabilities.size() == 1) {
        return probabilities[0] >= 0.5 ? 1 : 0;
    }
    return argmax(probabilities);
}

double MLP::loss(const std::vector<double>& input, const std::vector<double>& target) const {
    validate_target(target, output_dim());
    const std::vector<double> normalized = normalize_input(input);
    Cache cache;
    forward_normalized(normalized, cache);
    return compute_loss(cache, target);
}

SampleGradients MLP::gradient(const std::vector<double>& input, const std::vector<double>& target) const {
    validate_target(target, output_dim());
    const std::vector<double> normalized = normalize_input(input);
    Cache cache;
    forward_normalized(normalized, cache);

    SampleGradients result;
    result.weight_grads.resize(layers_.size());
    result.bias_grads.resize(layers_.size());
    for (size_t l = 0; l < layers_.size(); ++l) {
        result.weight_grads[l].assign(layers_[l].weights.size(), 0.0);
        result.bias_grads[l].assign(layers_[l].biases.size(), 0.0);
    }
    result.loss = backward_accumulate(cache, target, &result.weight_grads, &result.bias_grads);
    return result;
}

EpochMetrics MLP::evaluate(const std::vector<std::vector<double>>& X,
                           const std::vector<std::vector<double>>& Y) const {
    if (X.size() != Y.size()) {
        throw std::invalid_argument("X and Y must contain the same number of samples");
    }
    EpochMetrics metrics;
    if (X.empty()) {
        return metrics;
    }
    double total_loss = 0.0;
    size_t correct = 0;
    std::vector<double> normalized;
    Cache cache;
    for (size_t n = 0; n < X.size(); ++n) {
        validate_target(Y[n], output_dim());
        normalized = normalize_input(X[n]);
        forward_normalized(normalized, cache);
        total_loss += compute_loss(cache, Y[n]);
        const std::vector<double>& output = cache.a.back();
        int prediction = 0;
        if (output_type_ == OutputType::Sigmoid && output.size() == 1) {
            prediction = output[0] >= 0.5 ? 1 : 0;
        } else {
            prediction = argmax(output);
        }
        int actual = 0;
        if (Y[n].size() == 1) {
            actual = Y[n][0] >= 0.5 ? 1 : 0;
        } else {
            actual = argmax(Y[n]);
        }
        if (prediction == actual) {
            ++correct;
        }
    }
    metrics.loss = total_loss / static_cast<double>(X.size());
    metrics.correct = static_cast<int>(correct);
    metrics.total = static_cast<int>(X.size());
    return metrics;
}

void compute_standardization(const std::vector<std::vector<double>>& X,
                             std::vector<double>& mean,
                             std::vector<double>& stddev) {
    if (X.empty()) {
        throw std::invalid_argument("cannot compute standardization on an empty dataset");
    }
    const size_t dim = X[0].size();
    mean.assign(dim, 0.0);
    stddev.assign(dim, 0.0);
    for (const auto& row : X) {
        if (row.size() != dim) {
            throw std::invalid_argument("all rows must have the same number of features");
        }
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(row[i])) {
                throw std::invalid_argument("features must be finite");
            }
            mean[i] += row[i];
        }
    }
    const double n = static_cast<double>(X.size());
    for (double& m : mean) {
        m /= n;
    }
    for (const auto& row : X) {
        for (size_t i = 0; i < dim; ++i) {
            const double diff = row[i] - mean[i];
            stddev[i] += diff * diff;
        }
    }
    for (double& s : stddev) {
        s = std::sqrt(s / n);
        if (s < 1e-12) {
            s = 1.0;
        }
    }
}

TrainingHistory train(MLP& net,
                      const std::vector<std::vector<double>>& train_X,
                      const std::vector<std::vector<double>>& train_Y,
                      const std::vector<std::vector<double>>* val_X,
                      const std::vector<std::vector<double>>* val_Y,
                      const TrainConfig& config,
                      const EpochCallback& on_epoch) {
    if (net.num_layers() == 0) {
        throw std::invalid_argument("cannot train an empty network");
    }
    if (train_X.empty()) {
        throw std::invalid_argument("training dataset is empty");
    }
    if (train_X.size() != train_Y.size()) {
        throw std::invalid_argument("training X and Y must have the same number of samples");
    }
    if ((val_X == nullptr) != (val_Y == nullptr)) {
        throw std::invalid_argument("validation X and Y must both be provided or both be null");
    }
    if (val_X != nullptr && val_X->size() != val_Y->size()) {
        throw std::invalid_argument("validation X and Y must have the same number of samples");
    }
    if (config.epochs < 0) {
        throw std::invalid_argument("epochs must be non-negative");
    }
    if (!std::isfinite(config.learning_rate) || !(config.learning_rate > 0.0)) {
        throw std::invalid_argument("learning rate must be finite and positive");
    }
    if (!std::isfinite(config.momentum) || config.momentum < 0.0 || config.momentum >= 1.0) {
        throw std::invalid_argument("momentum must be in [0, 1)");
    }
    if (!std::isfinite(config.l2) || config.l2 < 0.0) {
        throw std::invalid_argument("L2 regularization must be finite and non-negative");
    }
    if (config.batch_size < 1) {
        throw std::invalid_argument("batch size must be at least 1");
    }
    for (const auto& target : train_Y) {
        validate_target(target, net.output_dim());
    }
    if (val_Y != nullptr) {
        for (const auto& target : *val_Y) {
            validate_target(target, net.output_dim());
        }
    }

    const size_t sample_count = train_X.size();
    const size_t layer_count = net.num_layers();

    std::vector<std::vector<double>> velocity_w(layer_count);
    std::vector<std::vector<double>> velocity_b(layer_count);
    std::vector<std::vector<double>> batch_gw(layer_count);
    std::vector<std::vector<double>> batch_gb(layer_count);
    for (size_t l = 0; l < layer_count; ++l) {
        const Layer& layer = net.layers()[l];
        const size_t w_count = layer.weights.size();
        const size_t b_count = layer.biases.size();
        velocity_w[l].assign(w_count, 0.0);
        velocity_b[l].assign(b_count, 0.0);
        batch_gw[l].assign(w_count, 0.0);
        batch_gb[l].assign(b_count, 0.0);
    }

    TrainingHistory history;
    history.has_validation = val_X != nullptr;
    if (val_X != nullptr) {
        history.val_loss.reserve(static_cast<size_t>(config.epochs));
        history.val_accuracy.reserve(static_cast<size_t>(config.epochs));
    }
    history.train_loss.reserve(static_cast<size_t>(config.epochs));
    history.train_accuracy.reserve(static_cast<size_t>(config.epochs));

    std::vector<int> order(sample_count);
    for (size_t i = 0; i < sample_count; ++i) {
        order[i] = static_cast<int>(i);
    }
    std::mt19937_64 shuffle_rng(config.seed ^ 0x9E3779B97F4A7C15ULL);

    for (int epoch = 1; epoch <= config.epochs; ++epoch) {
        if (config.shuffle) {
            shuffle_indices(order, shuffle_rng);
        }
        for (size_t batch_start = 0; batch_start < sample_count;
             batch_start += static_cast<size_t>(config.batch_size)) {
            const size_t batch_end = std::min(sample_count,
                                              batch_start + static_cast<size_t>(config.batch_size));
            const size_t batch_count = batch_end - batch_start;
            for (size_t l = 0; l < layer_count; ++l) {
                std::fill(batch_gw[l].begin(), batch_gw[l].end(), 0.0);
                std::fill(batch_gb[l].begin(), batch_gb[l].end(), 0.0);
            }
            for (size_t p = batch_start; p < batch_end; ++p) {
                const size_t index = static_cast<size_t>(order[p]);
                const SampleGradients sample = net.gradient(train_X[index], train_Y[index]);
                for (size_t l = 0; l < layer_count; ++l) {
                    for (size_t k = 0; k < batch_gw[l].size(); ++k) {
                        batch_gw[l][k] += sample.weight_grads[l][k];
                    }
                    for (size_t k = 0; k < batch_gb[l].size(); ++k) {
                        batch_gb[l][k] += sample.bias_grads[l][k];
                    }
                }
            }
            const double inv_batch = 1.0 / static_cast<double>(batch_count);
            for (size_t l = 0; l < layer_count; ++l) {
                Layer& layer = net.layers()[l];
                for (size_t k = 0; k < layer.weights.size(); ++k) {
                    const double grad = batch_gw[l][k] * inv_batch + config.l2 * layer.weights[k];
                    const double v = config.momentum * velocity_w[l][k] - config.learning_rate * grad;
                    velocity_w[l][k] = v;
                    layer.weights[k] += v;
                    if (!std::isfinite(layer.weights[k])) {
                        throw std::runtime_error("training diverged: non-finite weight (try a smaller learning rate)");
                    }
                }
                for (size_t k = 0; k < layer.biases.size(); ++k) {
                    const double grad = batch_gb[l][k] * inv_batch;
                    const double v = config.momentum * velocity_b[l][k] - config.learning_rate * grad;
                    velocity_b[l][k] = v;
                    layer.biases[k] += v;
                    if (!std::isfinite(layer.biases[k])) {
                        throw std::runtime_error("training diverged: non-finite bias (try a smaller learning rate)");
                    }
                }
            }
        }

        const EpochMetrics train_metrics = net.evaluate(train_X, train_Y);
        EpochMetrics val_metrics;
        const EpochMetrics* val_ptr = nullptr;
        if (val_X != nullptr) {
            val_metrics = net.evaluate(*val_X, *val_Y);
            val_ptr = &val_metrics;
            history.val_loss.push_back(val_metrics.loss);
            history.val_accuracy.push_back(val_metrics.accuracy());
        }
        history.train_loss.push_back(train_metrics.loss);
        history.train_accuracy.push_back(train_metrics.accuracy());
        history.epochs_run = epoch;
        if (on_epoch) {
            on_epoch(epoch, train_metrics, val_ptr);
        }
    }
    return history;
}

void MLP::save(const std::string& path) const {
    if (layers_.empty()) {
        throw std::runtime_error("cannot save an empty network");
    }
    if (static_cast<int>(layers_.front().in_dim) != input_dim_) {
        throw std::runtime_error("network input dimension is inconsistent");
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);

    out << "xor-nn model v1\n";
    out << "input_dim " << input_dim_ << '\n';
    out << "output_type " << output_type_name(output_type_) << '\n';
    out << "loss " << loss_type_name(loss_type_) << '\n';

    out << "layers " << layers_.size();
    out << ' ' << input_dim_;
    for (const Layer& layer : layers_) {
        out << ' ' << layer.out_dim;
    }
    out << '\n';

    out << "hidden_activations " << (layers_.size() - 1);
    for (size_t l = 0; l + 1 < layers_.size(); ++l) {
        out << ' ' << activation_name(layers_[l].activation);
    }
    out << '\n';

    out << "class_names " << class_names_.size();
    for (const std::string& name : class_names_) {
        out << ' ' << name;
    }
    out << '\n';

    if (has_normalization()) {
        out << "normalization standard\n";
        out << "norm_mean";
        for (double value : input_mean_) {
            out << ' ' << value;
        }
        out << '\n';
        out << "norm_std";
        for (double value : input_std_) {
            out << ' ' << value;
        }
        out << '\n';
    } else {
        out << "normalization none\n";
    }

    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer& layer = layers_[l];
        if (static_cast<int>(layer.weights.size()) != layer.in_dim * layer.out_dim ||
            static_cast<int>(layer.biases.size()) != layer.out_dim) {
            throw std::runtime_error("layer " + std::to_string(l) + " has inconsistent parameter shapes");
        }
        out << "layer " << l << ' ' << layer.in_dim << ' ' << layer.out_dim << '\n';
        out << "weights " << layer.weights.size();
        for (double value : layer.weights) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("refusing to save model containing non-finite weights");
            }
            out << ' ' << value;
        }
        out << '\n';
        out << "biases " << layer.biases.size();
        for (double value : layer.biases) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("refusing to save model containing non-finite biases");
            }
            out << ' ' << value;
        }
        out << '\n';
    }
    for (double value : input_mean_) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("refusing to save model containing non-finite normalization");
        }
    }
    for (double value : input_std_) {
        if (!std::isfinite(value) || !(value > 0.0)) {
            throw std::runtime_error("refusing to save model containing invalid normalization");
        }
    }
    out << "end\n";

    const std::string content = out.str();
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("failed to open model file for writing: '" + path + "'");
    }
    file.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!file) {
        throw std::runtime_error("failed to write model file: '" + path + "'");
    }
    file.flush();
    if (!file) {
        throw std::runtime_error("failed to flush model file: '" + path + "'");
    }
}

MLP MLP::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open model file: '" + path + "'");
    }

    std::vector<std::pair<int, std::string>> lines;
    std::string raw;
    int line_number = 0;
    while (std::getline(in, raw)) {
        ++line_number;
        if (!raw.empty() && raw.back() == '\r') {
            raw.pop_back();
        }
        const std::string trimmed = trim(raw);
        if (!trimmed.empty()) {
            lines.emplace_back(line_number, trimmed);
        }
    }
    if (in.bad()) {
        throw std::runtime_error("failed to read model file: '" + path + "'");
    }
    if (lines.empty()) {
        throw std::runtime_error(path + ": empty model file");
    }

    size_t position = 0;
    auto fail = [&path](int ln, const std::string& message) {
        throw std::runtime_error(path + ":" + std::to_string(ln) + ": " + message);
    };
    auto next_line = [&](const std::string& what) -> const std::pair<int, std::string>& {
        if (position >= lines.size()) {
            throw std::runtime_error(path + ": unexpected end of file while reading " + what);
        }
        return lines[position++];
    };
    auto context = [&path](int ln) { return path + ":" + std::to_string(ln); };

    {
        const auto& line = next_line("header");
        if (line.second != "xor-nn model v1") {
            fail(line.first, "bad magic or unsupported format (expected 'xor-nn model v1')");
        }
    }

    int input_dim = 0;
    OutputType output_type = OutputType::Sigmoid;
    LossType loss_type = LossType::MSE;
    std::vector<int> layer_sizes;
    std::vector<Activation> hidden_activations;
    std::vector<std::string> class_names;
    bool has_normalization = false;
    std::vector<double> norm_mean;
    std::vector<double> norm_std;

    {
        const auto& line = next_line("input_dim");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() != 2 || tokens[0] != "input_dim") {
            fail(line.first, "expected 'input_dim <value>'");
        }
        try {
            input_dim = parse_int_token(tokens[1], context(line.first) + ": input_dim", 1, kMaxDimension);
        } catch (const std::exception& e) {
            fail(line.first, e.what());
        }
    }
    {
        const auto& line = next_line("output_type");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() != 2 || tokens[0] != "output_type") {
            fail(line.first, "expected 'output_type sigmoid|softmax'");
        }
        if (!parse_output_type(tokens[1], output_type)) {
            fail(line.first, "unknown output_type '" + tokens[1] + "' (expected sigmoid or softmax)");
        }
    }
    {
        const auto& line = next_line("loss");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() != 2 || tokens[0] != "loss") {
            fail(line.first, "expected 'loss mse|cross-entropy'");
        }
        if (!parse_loss_type(tokens[1], loss_type)) {
            fail(line.first, "unknown loss '" + tokens[1] + "' (expected mse or cross-entropy)");
        }
    }

    int weight_layers = 0;
    {
        const auto& line = next_line("layers");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() < 4 || tokens[0] != "layers") {
            fail(line.first, "expected 'layers <count> <sizes...>'");
        }
        long long count = 0;
        try {
            count = parse_int_token(tokens[1], context(line.first) + ": layers", 1, kMaxWeightLayers);
        } catch (const std::exception& e) {
            fail(line.first, e.what());
        }
        weight_layers = static_cast<int>(count);
        if (tokens.size() != static_cast<size_t>(weight_layers) + 3) {
            fail(line.first, "layers line declares " + std::to_string(weight_layers) +
                                 " weight layers but lists " + std::to_string(tokens.size() - 2) + " sizes");
        }
        layer_sizes.resize(static_cast<size_t>(weight_layers) + 1);
        for (size_t i = 0; i < layer_sizes.size(); ++i) {
            try {
                layer_sizes[i] = parse_int_token(tokens[2 + i], context(line.first) + ": layer size",
                                                 1, kMaxDimension);
            } catch (const std::exception& e) {
                fail(line.first, e.what());
            }
        }
        if (layer_sizes.front() != input_dim) {
            fail(line.first, "first layer size does not match input_dim");
        }
        long long total_weights = 0;
        for (size_t i = 1; i < layer_sizes.size(); ++i) {
            total_weights += static_cast<long long>(layer_sizes[i - 1]) * layer_sizes[i];
            if (total_weights > kMaxWeightCount) {
                fail(line.first, "network weight count is too large");
            }
        }
    }
    {
        const auto& line = next_line("hidden_activations");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() < 2 || tokens[0] != "hidden_activations") {
            fail(line.first, "expected 'hidden_activations <count> <names...>'");
        }
        long long count = 0;
        try {
            count = parse_int_token(tokens[1], context(line.first) + ": hidden_activations", 0, kMaxWeightLayers);
        } catch (const std::exception& e) {
            fail(line.first, e.what());
        }
        if (count != weight_layers - 1) {
            fail(line.first, "hidden activation count must be " + std::to_string(weight_layers - 1));
        }
        if (tokens.size() != static_cast<size_t>(count) + 2) {
            fail(line.first, "hidden_activations count does not match number of names");
        }
        hidden_activations.resize(static_cast<size_t>(count));
        for (size_t i = 0; i < hidden_activations.size(); ++i) {
            if (!parse_activation(tokens[2 + i], hidden_activations[i])) {
                fail(line.first, "unknown hidden activation '" + tokens[2 + i] + "'");
            }
        }
    }
    {
        const auto& line = next_line("class_names");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() < 2 || tokens[0] != "class_names") {
            fail(line.first, "expected 'class_names <count> <names...>'");
        }
        long long count = 0;
        try {
            count = parse_int_token(tokens[1], context(line.first) + ": class_names", 0, 1000);
        } catch (const std::exception& e) {
            fail(line.first, e.what());
        }
        if (tokens.size() != static_cast<size_t>(count) + 2) {
            fail(line.first, "class_names count does not match number of names");
        }
        class_names.assign(tokens.begin() + 2, tokens.end());
    }
    {
        const auto& line = next_line("normalization");
        const auto tokens = split_whitespace(line.second);
        if (tokens.size() != 2 || tokens[0] != "normalization") {
            fail(line.first, "expected 'normalization none|standard'");
        }
        if (tokens[1] == "standard") {
            has_normalization = true;
        } else if (tokens[1] == "none") {
            has_normalization = false;
        } else {
            fail(line.first, "unknown normalization '" + tokens[1] + "' (expected none or standard)");
        }
        if (has_normalization) {
            auto parse_vector = [&](const std::string& key, std::vector<double>& target) {
                const auto& vec_line = next_line(key);
                const auto vec_tokens = split_whitespace(vec_line.second);
                if (static_cast<int>(vec_tokens.size()) != input_dim + 1 || vec_tokens[0] != key) {
                    fail(vec_line.first, "expected '" + key + "' with " + std::to_string(input_dim) + " values");
                }
                target.resize(static_cast<size_t>(input_dim));
                for (int i = 0; i < input_dim; ++i) {
                    try {
                        target[static_cast<size_t>(i)] =
                            parse_double_token(vec_tokens[static_cast<size_t>(i) + 1],
                                               context(vec_line.first) + ": " + key);
                    } catch (const std::exception& e) {
                        fail(vec_line.first, e.what());
                    }
                }
            };
            parse_vector("norm_mean", norm_mean);
            parse_vector("norm_std", norm_std);
            for (int i = 0; i < input_dim; ++i) {
                if (!(norm_std[static_cast<size_t>(i)] > 0.0)) {
                    fail(line.first, "normalization stddevs must be strictly positive");
                }
            }
        }
    }

    std::vector<Layer> layers(static_cast<size_t>(weight_layers));
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& layer = layers[l];
        {
            const auto& line = next_line("layer descriptor");
            const auto tokens = split_whitespace(line.second);
            if (tokens.size() != 4 || tokens[0] != "layer") {
                fail(line.first, "expected 'layer <index> <in_dim> <out_dim>'");
            }
            int index = -1;
            int in_dim = 0;
            int out_dim = 0;
            try {
                index = parse_int_token(tokens[1], context(line.first) + ": layer index", 0, kMaxWeightLayers);
                in_dim = parse_int_token(tokens[2], context(line.first) + ": layer in_dim", 1, kMaxDimension);
                out_dim = parse_int_token(tokens[3], context(line.first) + ": layer out_dim", 1, kMaxDimension);
            } catch (const std::exception& e) {
                fail(line.first, e.what());
            }
            if (index != static_cast<int>(l)) {
                fail(line.first, "layer index out of order (expected " + std::to_string(l) + ")");
            }
            if (in_dim != layer_sizes[l] || out_dim != layer_sizes[l + 1]) {
                fail(line.first, "layer dimensions do not match the declared architecture");
            }
            layer.in_dim = in_dim;
            layer.out_dim = out_dim;
            const bool is_hidden = l + 1 < layers.size();
            layer.activation = is_hidden ? hidden_activations[l] : Activation::Sigmoid;
        }
        {
            const auto& line = next_line("weights");
            const auto tokens = split_whitespace(line.second);
            if (tokens.size() < 2 || tokens[0] != "weights") {
                fail(line.first, "expected 'weights <count> <values...>'");
            }
            long long count = 0;
            try {
                count = parse_int_token(tokens[1], context(line.first) + ": weights count", 0, kMaxWeightCount);
            } catch (const std::exception& e) {
                fail(line.first, e.what());
            }
            const long long expected = static_cast<long long>(layer.in_dim) * layer.out_dim;
            if (count != expected) {
                fail(line.first, "weights count " + std::to_string(count) + " does not match expected " +
                                     std::to_string(expected));
            }
            if (tokens.size() != static_cast<size_t>(count) + 2) {
                fail(line.first, "weights value count does not match declared count");
            }
            layer.weights.resize(static_cast<size_t>(count));
            for (size_t k = 0; k < layer.weights.size(); ++k) {
                try {
                    layer.weights[k] = parse_double_token(tokens[k + 2], context(line.first) + ": weight");
                } catch (const std::exception& e) {
                    fail(line.first, e.what());
                }
            }
        }
        {
            const auto& line = next_line("biases");
            const auto tokens = split_whitespace(line.second);
            if (tokens.size() < 2 || tokens[0] != "biases") {
                fail(line.first, "expected 'biases <count> <values...>'");
            }
            long long count = 0;
            try {
                count = parse_int_token(tokens[1], context(line.first) + ": biases count", 0, kMaxWeightCount);
            } catch (const std::exception& e) {
                fail(line.first, e.what());
            }
            if (count != layer.out_dim) {
                fail(line.first, "biases count " + std::to_string(count) + " does not match expected " +
                                     std::to_string(layer.out_dim));
            }
            if (tokens.size() != static_cast<size_t>(count) + 2) {
                fail(line.first, "biases value count does not match declared count");
            }
            layer.biases.resize(static_cast<size_t>(count));
            for (size_t k = 0; k < layer.biases.size(); ++k) {
                try {
                    layer.biases[k] = parse_double_token(tokens[k + 2], context(line.first) + ": bias");
                } catch (const std::exception& e) {
                    fail(line.first, e.what());
                }
            }
        }
    }

    {
        const auto& line = next_line("end");
        if (line.second != "end") {
            fail(line.first, "expected 'end'");
        }
        if (position != lines.size()) {
            fail(lines[position].first, "unexpected content after 'end'");
        }
    }

    MLP net;
    net.input_dim_ = input_dim;
    net.output_type_ = output_type;
    net.loss_type_ = loss_type;
    net.layers_ = std::move(layers);
    if (has_normalization) {
        try {
            net.set_normalization(norm_mean, norm_std);
        } catch (const std::exception& e) {
            throw std::runtime_error(path + ": " + e.what());
        }
    } else {
        net.clear_normalization();
    }
    try {
        net.set_class_names(class_names);
    } catch (const std::exception& e) {
        throw std::runtime_error(path + ": " + e.what());
    }
    return net;
}

} // namespace nn
