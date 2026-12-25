#include "../src/dataset.hpp"
#include "../src/nn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

std::vector<TestCase>& test_registry() {
    static std::vector<TestCase> registry;
    return registry;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        test_registry().push_back({name, std::move(fn)});
    }
};

struct Failure {
    std::string test;
    std::string file;
    int line;
    std::string message;
};

std::string g_current_test;
std::vector<Failure> g_failures;
int g_checks = 0;
std::string g_data_dir = "data";
std::string g_tmp_dir = "build/test_tmp";
int g_tmp_counter = 0;

void record_failure(const char* file, int line, const std::string& message) {
    g_failures.push_back({g_current_test, file, line, message});
}

#define TEST(name)                                                                 \
    static void name();                                                           \
    static const Registrar registrar_##name(#name, name);                        \
    static void name()

#define CHECK(condition)                                                          \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(condition)) {                                                       \
            record_failure(__FILE__, __LINE__, "CHECK failed: " #condition);      \
        }                                                                         \
    } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                                   \
    do {                                                                          \
        ++g_checks;                                                               \
        const double check_actual = static_cast<double>(actual);                  \
        const double check_expected = static_cast<double>(expected);              \
        const double check_tolerance = static_cast<double>(tolerance);            \
        if (!(std::fabs(check_actual - check_expected) <= check_tolerance)) {     \
            std::ostringstream check_oss;                                         \
            check_oss << "CHECK_NEAR failed: " #actual " = " << check_actual      \
                      << ", expected " << check_expected << " +/- " << check_tolerance; \
            record_failure(__FILE__, __LINE__, check_oss.str());                  \
        }                                                                         \
    } while (0)

#define CHECK_EQ(actual, expected)                                                \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!((actual) == (expected))) {                                          \
            std::ostringstream check_oss;                                         \
            check_oss << "CHECK_EQ failed: " #actual " = " << (actual)            \
                      << ", expected " << (expected);                             \
            record_failure(__FILE__, __LINE__, check_oss.str());                  \
        }                                                                         \
    } while (0)

template <typename Fn>
bool throws_exception(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

#define CHECK_THROWS(expr)                                                        \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!throws_exception([&]() { expr; })) {                                 \
            record_failure(__FILE__, __LINE__, "expected exception: " #expr);     \
        }                                                                         \
    } while (0)

std::string temp_path(const std::string& stem) {
    ++g_tmp_counter;
    return g_tmp_dir + "/" + stem + "_" + std::to_string(::getpid()) + "_" +
           std::to_string(g_tmp_counter) + ".tmp";
}

void write_file(const std::string& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("test helper failed to write " + path);
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("test helper failed to read " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& line : lines) {
        out += line;
        out += '\n';
    }
    return out;
}

void check_weight_exact(const nn::MLP& a, const nn::MLP& b) {
    CHECK_EQ(a.input_dim(), b.input_dim());
    CHECK_EQ(a.output_dim(), b.output_dim());
    CHECK_EQ(a.num_layers(), b.num_layers());
    CHECK(a.output_type() == b.output_type());
    CHECK(a.loss_type() == b.loss_type());
    CHECK(a.class_names() == b.class_names());
    CHECK_EQ(a.has_normalization(), b.has_normalization());
    CHECK_EQ(a.layers().size(), b.layers().size());
    if (a.layers().size() != b.layers().size()) {
        return;
    }
    for (size_t l = 0; l < a.layers().size(); ++l) {
        const nn::Layer& la = a.layers()[l];
        const nn::Layer& lb = b.layers()[l];
        CHECK_EQ(la.in_dim, lb.in_dim);
        CHECK_EQ(la.out_dim, lb.out_dim);
        CHECK(la.activation == lb.activation);
        CHECK_EQ(la.weights.size(), lb.weights.size());
        CHECK_EQ(la.biases.size(), lb.biases.size());
        if (la.weights.size() == lb.weights.size()) {
            for (size_t k = 0; k < la.weights.size(); ++k) {
                CHECK(la.weights[k] == lb.weights[k]);
            }
        }
        if (la.biases.size() == lb.biases.size()) {
            for (size_t k = 0; k < la.biases.size(); ++k) {
                CHECK(la.biases[k] == lb.biases[k]);
            }
        }
    }
    if (a.has_normalization() && b.has_normalization()) {
        CHECK(a.input_mean() == b.input_mean());
        CHECK(a.input_std() == b.input_std());
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(test_activation_and_numeric_helpers) {
    CHECK_EQ(std::string(nn::activation_name(nn::Activation::Sigmoid)), "sigmoid");
    CHECK_EQ(std::string(nn::activation_name(nn::Activation::Tanh)), "tanh");
    CHECK_EQ(std::string(nn::activation_name(nn::Activation::Relu)), "relu");
    CHECK_EQ(std::string(nn::output_type_name(nn::OutputType::Sigmoid)), "sigmoid");
    CHECK_EQ(std::string(nn::output_type_name(nn::OutputType::Softmax)), "softmax");
    CHECK_EQ(std::string(nn::loss_type_name(nn::LossType::MSE)), "mse");
    CHECK_EQ(std::string(nn::loss_type_name(nn::LossType::CrossEntropy)), "cross-entropy");

    nn::Activation activation = nn::Activation::Sigmoid;
    CHECK(nn::parse_activation("tanh", activation) && activation == nn::Activation::Tanh);
    CHECK(!nn::parse_activation("gelu", activation));
    nn::OutputType output_type = nn::OutputType::Sigmoid;
    CHECK(nn::parse_output_type("softmax", output_type) && output_type == nn::OutputType::Softmax);
    CHECK(!nn::parse_output_type("linear", output_type));
    nn::LossType loss_type = nn::LossType::MSE;
    CHECK(nn::parse_loss_type("cross-entropy", loss_type) && loss_type == nn::LossType::CrossEntropy);
    CHECK(nn::parse_loss_type("ce", loss_type));
    CHECK(!nn::parse_loss_type("hinge", loss_type));

    CHECK_NEAR(nn::sigmoid(0.0), 0.5, 1e-15);
    CHECK_NEAR(nn::sigmoid(1000.0), 1.0, 0.0);
    CHECK_NEAR(nn::sigmoid(-1000.0), 0.0, 0.0);
    CHECK(std::isfinite(nn::sigmoid(1000.0)));
    CHECK(std::isfinite(nn::sigmoid(-1000.0)));
    CHECK_NEAR(nn::sigmoid(2.0), 1.0 / (1.0 + std::exp(-2.0)), 1e-15);

    const std::vector<double> logits = {1000.0, 1000.0, 1000.0};
    CHECK_NEAR(nn::log_softmax_at(logits, 1), -std::log(3.0), 1e-12);
    const std::vector<double> skewed = {900.0, -900.0, 0.0};
    CHECK(std::isfinite(nn::log_softmax_at(skewed, 1)));
    CHECK_NEAR(nn::log_softmax_at(skewed, 0), -std::log1p(std::exp(-900.0)), 1e-12);
    CHECK_THROWS(nn::log_softmax_at({}, 0));
    CHECK_THROWS(nn::log_softmax_at({1.0, 2.0}, 2));
}

TEST(test_initialization_is_deterministic_and_bounded) {
    const std::vector<int> sizes = {3, 6, 5, 2};
    const std::vector<nn::Activation> activations = {nn::Activation::Relu, nn::Activation::Tanh};
    const nn::MLP a = nn::MLP::create(sizes, activations, nn::OutputType::Softmax,
                                      nn::LossType::CrossEntropy, 12345);
    const nn::MLP b = nn::MLP::create(sizes, activations, nn::OutputType::Softmax,
                                      nn::LossType::CrossEntropy, 12345);
    const nn::MLP c = nn::MLP::create(sizes, activations, nn::OutputType::Softmax,
                                      nn::LossType::CrossEntropy, 12346);
    check_weight_exact(a, b);
    bool differs = false;
    for (size_t l = 0; l < a.layers().size(); ++l) {
        for (size_t k = 0; k < a.layers()[l].weights.size(); ++k) {
            if (a.layers()[l].weights[k] != c.layers()[l].weights[k]) {
                differs = true;
            }
        }
    }
    CHECK(differs);
    CHECK_EQ(a.input_dim(), 3);
    CHECK_EQ(a.output_dim(), 2);
    CHECK_EQ(a.num_layers(), 3);
    CHECK_EQ(a.num_hidden_layers(), 2);

    for (size_t l = 0; l < a.layers().size(); ++l) {
        const nn::Layer& layer = a.layers()[l];
        const bool is_hidden = l < activations.size();
        double limit = 0.0;
        if (is_hidden && layer.activation == nn::Activation::Relu) {
            limit = std::sqrt(6.0 / layer.in_dim);
        } else {
            limit = std::sqrt(6.0 / (layer.in_dim + layer.out_dim));
        }
        for (double w : layer.weights) {
            CHECK(std::isfinite(w));
            CHECK(std::fabs(w) <= limit + 1e-12);
        }
        for (double bias : layer.biases) {
            CHECK(bias == 0.0);
        }
    }

    CHECK_THROWS(nn::MLP::create({2}, {}, nn::OutputType::Sigmoid, nn::LossType::MSE, 1));
    CHECK_THROWS(nn::MLP::create({0, 2, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                 nn::LossType::MSE, 1));
    CHECK_THROWS(nn::MLP::create({2, 3, 1}, {}, nn::OutputType::Sigmoid, nn::LossType::MSE, 1));
    CHECK_THROWS(nn::MLP::create({2, 3, 1}, {nn::Activation::Sigmoid, nn::Activation::Tanh},
                                 nn::OutputType::Sigmoid, nn::LossType::MSE, 1));
    CHECK_THROWS(nn::MLP::create({1000000, 1000000}, {}, nn::OutputType::Sigmoid, nn::LossType::MSE, 1));
}

TEST(test_forward_loss_and_simple_gradient) {
    // Single sigmoid output with zero weights and bias: output is always 0.5.
    nn::MLP net = nn::MLP::create({2, 1}, {}, nn::OutputType::Sigmoid, nn::LossType::MSE, 7);
    net.layers()[0].weights.assign(2, 0.0);
    net.layers()[0].biases.assign(1, 0.0);
    const std::vector<double> x = {1.5, -2.0};
    const std::vector<double> probs = net.predict_probabilities(x);
    CHECK_EQ(probs.size(), 1u);
    CHECK_NEAR(probs[0], 0.5, 1e-15);
    CHECK_NEAR(net.loss(x, {1.0}), 0.125, 1e-15);
    CHECK_NEAR(net.loss(x, {0.0}), 0.125, 1e-15);
    nn::SampleGradients grads = net.gradient(x, {1.0});
    CHECK_NEAR(grads.loss, 0.125, 1e-15);
    CHECK_NEAR(grads.bias_grads[0][0], -0.125, 1e-15);
    CHECK_EQ(grads.weight_grads[0].size(), 2u);
    CHECK_NEAR(grads.weight_grads[0][0], -0.125 * 1.5, 1e-15);
    CHECK_NEAR(grads.weight_grads[0][1], -0.125 * -2.0, 1e-15);
    CHECK_EQ(net.predict_class(x), 1);

    nn::MLP ce_net = nn::MLP::create({2, 1}, {}, nn::OutputType::Sigmoid, nn::LossType::CrossEntropy, 7);
    ce_net.layers()[0].weights.assign(2, 0.0);
    ce_net.layers()[0].biases.assign(1, 0.0);
    CHECK_NEAR(ce_net.loss(x, {1.0}), std::log(2.0), 1e-15);
    nn::SampleGradients ce_grads = ce_net.gradient(x, {1.0});
    CHECK_NEAR(ce_grads.bias_grads[0][0], -0.5, 1e-15);

    // Two-class softmax with fixed biases.
    nn::MLP softmax_net = nn::MLP::create({1, 2}, {}, nn::OutputType::Softmax,
                                          nn::LossType::CrossEntropy, 7);
    softmax_net.layers()[0].weights.assign(2, 0.0);
    softmax_net.layers()[0].biases = {1.0, 0.0};
    const std::vector<double> sm = softmax_net.predict_probabilities({42.0});
    CHECK_NEAR(sm[0], std::exp(1.0) / (std::exp(1.0) + 1.0), 1e-15);
    CHECK_NEAR(sm[0] + sm[1], 1.0, 1e-15);
    CHECK_NEAR(softmax_net.loss({0.0}, {1.0, 0.0}), std::log1p(std::exp(-1.0)), 1e-15);
    CHECK(softmax_net.predict_class({0.0}) == 0);
    CHECK_EQ(nn::MLP::argmax({0.1, 0.7, 0.2}), 1);
}

void check_numerical_gradients(const std::vector<int>& layer_sizes,
                               const std::vector<nn::Activation>& hidden_activations,
                               nn::OutputType output_type,
                               nn::LossType loss_type,
                               const std::vector<double>& input,
                               const std::vector<double>& target,
                               uint64_t seed) {
    nn::MLP net = nn::MLP::create(layer_sizes, hidden_activations, output_type, loss_type, seed);
    const nn::SampleGradients analytic = net.gradient(input, target);
    CHECK_NEAR(analytic.loss, net.loss(input, target), 1e-12);
    const double eps = 1e-6;
    double max_abs_error = 0.0;
    for (size_t l = 0; l < net.layers().size(); ++l) {
        CHECK_EQ(analytic.weight_grads[l].size(), net.layers()[l].weights.size());
        for (size_t k = 0; k < net.layers()[l].weights.size(); ++k) {
            nn::MLP plus = net;
            nn::MLP minus = net;
            plus.layers()[l].weights[k] += eps;
            minus.layers()[l].weights[k] -= eps;
            const double numeric = (plus.loss(input, target) - minus.loss(input, target)) / (2.0 * eps);
            const double analytic_value = analytic.weight_grads[l][k];
            const double tolerance = 2e-5 + 2e-4 * std::max(std::fabs(numeric), std::fabs(analytic_value));
            if (!(std::fabs(numeric - analytic_value) <= tolerance)) {
                std::ostringstream message;
                message << "weight gradient mismatch layer " << l << " index " << k
                        << ": analytic=" << analytic_value << " numeric=" << numeric
                        << " tolerance=" << tolerance;
                record_failure(__FILE__, __LINE__, message.str());
            }
            max_abs_error = std::max(max_abs_error, std::fabs(numeric - analytic_value));
            ++g_checks;
        }
        CHECK_EQ(analytic.bias_grads[l].size(), net.layers()[l].biases.size());
        for (size_t k = 0; k < net.layers()[l].biases.size(); ++k) {
            nn::MLP plus = net;
            nn::MLP minus = net;
            plus.layers()[l].biases[k] += eps;
            minus.layers()[l].biases[k] -= eps;
            const double numeric = (plus.loss(input, target) - minus.loss(input, target)) / (2.0 * eps);
            const double analytic_value = analytic.bias_grads[l][k];
            const double tolerance = 2e-5 + 2e-4 * std::max(std::fabs(numeric), std::fabs(analytic_value));
            if (!(std::fabs(numeric - analytic_value) <= tolerance)) {
                std::ostringstream message;
                message << "bias gradient mismatch layer " << l << " index " << k
                        << ": analytic=" << analytic_value << " numeric=" << numeric
                        << " tolerance=" << tolerance;
                record_failure(__FILE__, __LINE__, message.str());
            }
            max_abs_error = std::max(max_abs_error, std::fabs(numeric - analytic_value));
            ++g_checks;
        }
    }
    CHECK(max_abs_error < 1e-4);
}

TEST(test_numerical_gradient_checks) {
    const std::vector<double> input3 = {0.3, -0.2, 0.6};
    const std::vector<nn::Activation> activations = {
        nn::Activation::Sigmoid, nn::Activation::Tanh, nn::Activation::Relu};
    uint64_t seed = 100;
    for (nn::Activation hidden : activations) {
        // Two hidden layers, binary sigmoid output: MSE and cross-entropy.
        check_numerical_gradients({3, 5, 4, 1}, {hidden, hidden}, nn::OutputType::Sigmoid,
                                  nn::LossType::MSE, input3, {0.7}, seed++);
        check_numerical_gradients({3, 5, 4, 1}, {hidden, hidden}, nn::OutputType::Sigmoid,
                                  nn::LossType::CrossEntropy, input3, {1.0}, seed++);
        // Two hidden layers, softmax output: MSE and cross-entropy.
        check_numerical_gradients({3, 5, 4, 3}, {hidden, hidden}, nn::OutputType::Softmax,
                                  nn::LossType::MSE, input3, {0.2, 0.5, 0.3}, seed++);
        check_numerical_gradients({3, 5, 4, 3}, {hidden, hidden}, nn::OutputType::Softmax,
                                  nn::LossType::CrossEntropy, input3, {0.0, 1.0, 0.0}, seed++);
    }
    // Mixed hidden activations and a single hidden layer.
    check_numerical_gradients({3, 4, 3, 3}, {nn::Activation::Tanh, nn::Activation::Relu},
                              nn::OutputType::Softmax, nn::LossType::CrossEntropy,
                              input3, {1.0, 0.0, 0.0}, seed++);
    // Direct input-to-output networks (no hidden layers).
    check_numerical_gradients({3, 3}, {}, nn::OutputType::Softmax, nn::LossType::MSE,
                              input3, {0.1, 0.2, 0.7}, seed++);
    check_numerical_gradients({3, 3}, {}, nn::OutputType::Softmax, nn::LossType::CrossEntropy,
                              input3, {0.0, 1.0, 0.0}, seed++);
    check_numerical_gradients({3, 1}, {}, nn::OutputType::Sigmoid, nn::LossType::CrossEntropy,
                              input3, {0.0}, seed++);

    // Normalization must be used consistently in forward/loss/gradients.
    nn::MLP net = nn::MLP::create({3, 4, 3}, {nn::Activation::Tanh}, nn::OutputType::Softmax,
                                  nn::LossType::CrossEntropy, seed++);
    net.set_normalization({0.1, -0.3, 0.5}, {0.7, 1.3, 2.0});
    double eps = 1e-6;
    const std::vector<double> target = {0.0, 0.0, 1.0};
    const nn::SampleGradients analytic = net.gradient(input3, target);
    nn::MLP plus = net;
    nn::MLP minus = net;
    plus.layers()[0].weights[0] += eps;
    minus.layers()[0].weights[0] -= eps;
    double numeric = (plus.loss(input3, target) - minus.loss(input3, target)) / (2.0 * eps);
    CHECK_NEAR(numeric, analytic.weight_grads[0][0], 1e-5);

    CHECK_THROWS(net.gradient({1.0, 2.0}, target));
    CHECK_THROWS(net.gradient({1.0, 2.0, std::numeric_limits<double>::quiet_NaN()}, target));
    CHECK_THROWS(net.gradient(input3, {1.0}));
    CHECK_THROWS(net.predict_probabilities({1.0, 2.0}));
    CHECK_THROWS(net.predict_probabilities({1.0, 2.0, std::numeric_limits<double>::infinity()}));
    CHECK_THROWS(net.set_normalization({0.0, 0.0}, {1.0, 1.0}));
    CHECK_THROWS(net.set_normalization({0.0, 0.0, 0.0}, {1.0, 0.0, 1.0}));
    CHECK_THROWS(net.set_class_names({"a", "b"}));
    CHECK_THROWS(net.set_class_names({"a", "b", "a"}));
    CHECK_THROWS(net.set_class_names({"a b", "c", "d"}));
}

TEST(test_numerical_stability) {
    // Sigmoid with extreme logits stays finite.
    nn::MLP sig = nn::MLP::create({2, 1}, {}, nn::OutputType::Sigmoid, nn::LossType::CrossEntropy, 1);
    sig.layers()[0].weights.assign(2, 0.0);
    sig.layers()[0].biases = {1000.0};
    std::vector<double> probs = sig.predict_probabilities({0.0, 0.0});
    CHECK_NEAR(probs[0], 1.0, 0.0);
    CHECK(std::isfinite(sig.loss({0.0, 0.0}, {0.0})));
    nn::SampleGradients g = sig.gradient({0.0, 0.0}, {0.0});
    CHECK(std::isfinite(g.loss));
    CHECK(std::isfinite(g.bias_grads[0][0]));
    CHECK_NEAR(g.bias_grads[0][0], 1.0, 1e-12);
    sig.layers()[0].biases = {-1000.0};
    probs = sig.predict_probabilities({0.0, 0.0});
    CHECK_NEAR(probs[0], 0.0, 0.0);
    CHECK(std::isfinite(sig.loss({0.0, 0.0}, {1.0})));
    g = sig.gradient({0.0, 0.0}, {1.0});
    CHECK(std::isfinite(g.loss));
    CHECK_NEAR(g.bias_grads[0][0], -1.0, 1e-12);

    // Softmax with large finite logits and ties.
    nn::MLP sm = nn::MLP::create({2, 3}, {}, nn::OutputType::Softmax, nn::LossType::CrossEntropy, 2);
    sm.layers()[0].weights.assign(6, 0.0);
    sm.layers()[0].biases = {1000.0, 1000.0, 1000.0};
    probs = sm.predict_probabilities({0.0, 0.0});
    for (double p : probs) {
        CHECK(std::isfinite(p));
        CHECK_NEAR(p, 1.0 / 3.0, 1e-12);
    }
    CHECK_NEAR(sm.loss({0.0, 0.0}, {1.0, 0.0, 0.0}), std::log(3.0), 1e-12);
    g = sm.gradient({0.0, 0.0}, {1.0, 0.0, 0.0});
    for (double v : g.bias_grads[0]) {
        CHECK(std::isfinite(v));
    }
    sm.layers()[0].biases = {1000.0, 999.0, -1000.0};
    probs = sm.predict_probabilities({0.0, 0.0});
    CHECK_NEAR(probs[0] + probs[1] + probs[2], 1.0, 1e-12);
    CHECK(probs[0] > probs[1] && probs[1] > probs[2]);
    CHECK(std::isfinite(sm.loss({0.0, 0.0}, {0.0, 0.0, 1.0})));
    g = sm.gradient({0.0, 0.0}, {0.0, 0.0, 1.0});
    for (double v : g.bias_grads[0]) {
        CHECK(std::isfinite(v));
    }

    // Infinite logits are handled without NaN (softmax assigns uniform mass
    // among tied +inf logits).
    nn::MLP inf_net = nn::MLP::create({1, 2}, {}, nn::OutputType::Softmax, nn::LossType::CrossEntropy, 3);
    inf_net.layers()[0].weights.assign(2, 0.0);
    inf_net.layers()[0].biases = {std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::infinity()};
    probs = inf_net.predict_probabilities({0.0});
    CHECK_NEAR(probs[0], 0.5, 1e-12);
    CHECK_NEAR(probs[1], 0.5, 1e-12);
    CHECK(std::isfinite(inf_net.loss({0.0}, {1.0, 0.0})));
    CHECK_NEAR(inf_net.loss({0.0}, {1.0, 0.0}), std::log(2.0), 1e-12);
}

TEST(test_training_xor_and_determinism) {
    const nn::Dataset xor_data = nn::load_xor_dataset();
    const std::vector<std::vector<double>> targets = xor_data.targets();
    for (uint64_t seed : {0ULL, 1ULL, 7ULL, 42ULL}) {
        nn::MLP net = nn::MLP::create({2, 4, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                      nn::LossType::MSE, seed);
        nn::TrainConfig config;
        config.epochs = 3000;
        config.learning_rate = 0.5;
        config.momentum = 0.9;
        config.l2 = 0.0;
        config.batch_size = 4;
        config.seed = seed;
        nn::TrainingHistory history = nn::train(net, xor_data.X, targets, nullptr, nullptr, config);
        CHECK_EQ(history.epochs_run, 3000);
        CHECK_EQ(history.train_loss.size(), 3000u);
        CHECK(!history.has_validation);
        const nn::EpochMetrics metrics = net.evaluate(xor_data.X, targets);
        CHECK_EQ(metrics.correct, 4);
        CHECK_EQ(metrics.total, 4);
        CHECK_NEAR(metrics.accuracy(), 1.0, 0.0);
        CHECK(metrics.loss < 0.05);
        for (size_t i = 0; i < xor_data.X.size(); ++i) {
            CHECK_EQ(net.predict_class(xor_data.X[i]), xor_data.labels[i]);
        }
    }

    // Same seed => identical weights and predictions; different training runs
    // must not depend on global RNG state.
    auto train_xor = [&](uint64_t seed) {
        nn::MLP net = nn::MLP::create({2, 4, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                      nn::LossType::MSE, seed);
        nn::TrainConfig config;
        config.epochs = 300;
        config.learning_rate = 0.5;
        config.momentum = 0.9;
        config.batch_size = 2;
        config.seed = seed;
        nn::train(net, xor_data.X, targets, nullptr, nullptr, config);
        return net;
    };
    const nn::MLP first = train_xor(11);
    const nn::MLP second = train_xor(11);
    check_weight_exact(first, second);
    const nn::MLP third = train_xor(12);
    CHECK(!(first.layers()[0].weights == third.layers()[0].weights));

    // XOR also trains with cross-entropy (and a deeper tanh network).
    nn::MLP deeper = nn::MLP::create({2, 6, 4, 1}, {nn::Activation::Tanh, nn::Activation::Tanh},
                                     nn::OutputType::Sigmoid, nn::LossType::CrossEntropy, 42);
    nn::TrainConfig deeper_config;
    deeper_config.epochs = 1500;
    deeper_config.learning_rate = 0.1;
    deeper_config.momentum = 0.9;
    deeper_config.batch_size = 4;
    deeper_config.seed = 42;
    nn::train(deeper, xor_data.X, targets, nullptr, nullptr, deeper_config);
    CHECK_EQ(deeper.evaluate(xor_data.X, targets).correct, 4);

    // Validation callback receives metrics and history records them.
    nn::MLP tracked = nn::MLP::create({2, 4, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                      nn::LossType::MSE, 3);
    nn::TrainConfig short_config;
    short_config.epochs = 5;
    short_config.learning_rate = 0.1;
    short_config.batch_size = 4;
    short_config.seed = 3;
    int callback_calls = 0;
    nn::EpochCallback callback = [&](int epoch, const nn::EpochMetrics& train_metrics,
                                     const nn::EpochMetrics* val_metrics) {
        ++callback_calls;
        CHECK(epoch >= 1 && epoch <= 5);
        CHECK_EQ(train_metrics.total, 4);
        CHECK(val_metrics != nullptr);
        CHECK_EQ(val_metrics->total, 4);
    };
    nn::TrainingHistory tracked_history = nn::train(tracked, xor_data.X, targets, &xor_data.X, &targets,
                                                    short_config, callback);
    CHECK_EQ(callback_calls, 5);
    CHECK(tracked_history.has_validation);
    CHECK_EQ(tracked_history.val_loss.size(), 5u);
    CHECK_EQ(tracked_history.val_accuracy.size(), 5u);

    // Training config validation.
    nn::MLP valid = nn::MLP::create({2, 4, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                    nn::LossType::MSE, 1);
    nn::TrainConfig bad;
    bad.epochs = -1;
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, nullptr, nullptr, bad));
    bad = nn::TrainConfig();
    bad.learning_rate = 0.0;
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, nullptr, nullptr, bad));
    bad = nn::TrainConfig();
    bad.momentum = 1.0;
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, nullptr, nullptr, bad));
    bad = nn::TrainConfig();
    bad.l2 = -1.0;
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, nullptr, nullptr, bad));
    bad = nn::TrainConfig();
    bad.batch_size = 0;
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, nullptr, nullptr, bad));
    CHECK_THROWS(nn::train(valid, {}, {}, nullptr, nullptr, nn::TrainConfig{}));
    CHECK_THROWS(nn::train(valid, xor_data.X, {targets[0]}, nullptr, nullptr, nn::TrainConfig{}));
    CHECK_THROWS(nn::train(valid, xor_data.X, targets, &xor_data.X, nullptr, nn::TrainConfig{}));
    std::vector<std::vector<double>> bad_targets = targets;
    bad_targets[0] = {0.0, 1.0};
    CHECK_THROWS(nn::train(valid, xor_data.X, bad_targets, nullptr, nullptr, nn::TrainConfig{}));
}

TEST(test_serialization_roundtrip) {
    nn::MLP net = nn::MLP::create({4, 7, 5, 3}, {nn::Activation::Tanh, nn::Activation::Relu},
                                  nn::OutputType::Softmax, nn::LossType::CrossEntropy, 99);
    net.set_normalization({0.125, -0.5, 3.0, 1e-3}, {0.5, 2.0, 1.25, 4.0});
    net.set_class_names({"alpha", "beta", "gamma"});
    const std::string path = temp_path("roundtrip");
    net.save(path);
    const nn::MLP loaded = nn::MLP::load(path);
    check_weight_exact(net, loaded);
    const std::vector<std::vector<double>> inputs = {
        {0.1, 0.2, 0.3, 0.4},
        {-1.0, 5.5, 0.0, 2.25},
    };
    for (const auto& x : inputs) {
        const std::vector<double> p1 = net.predict_probabilities(x);
        const std::vector<double> p2 = loaded.predict_probabilities(x);
        CHECK(p1 == p2);
    }
    const std::string second_path = temp_path("roundtrip_again");
    loaded.save(second_path);
    CHECK_EQ(read_file(path), read_file(second_path));

    // Binary model with class names, no normalization.
    nn::MLP binary = nn::MLP::create({2, 3, 1}, {nn::Activation::Sigmoid}, nn::OutputType::Sigmoid,
                                     nn::LossType::MSE, 5);
    binary.set_class_names({"negative", "positive"});
    const std::string binary_path = temp_path("binary");
    binary.save(binary_path);
    const nn::MLP binary_loaded = nn::MLP::load(binary_path);
    check_weight_exact(binary, binary_loaded);
    CHECK(binary.predict_probabilities({0.2, 0.8}) == binary_loaded.predict_probabilities({0.2, 0.8}));

    // Direct input-to-output model with no hidden layers and no class names.
    nn::MLP direct = nn::MLP::create({3, 2}, {}, nn::OutputType::Softmax, nn::LossType::MSE, 8);
    const std::string direct_path = temp_path("direct");
    direct.save(direct_path);
    check_weight_exact(direct, nn::MLP::load(direct_path));

    // Non-finite weights cannot be saved.
    nn::MLP broken = net;
    broken.layers()[0].weights[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(broken.save(temp_path("broken_save")));
    CHECK_THROWS(nn::MLP::load(temp_path("does_not_exist")));
}

TEST(test_serialization_rejects_malformed_files) {
    const std::vector<std::string> valid = {
        "xor-nn model v1",
        "input_dim 2",
        "output_type sigmoid",
        "loss mse",
        "layers 2 2 3 1",
        "hidden_activations 1 tanh",
        "class_names 0",
        "normalization none",
        "layer 0 2 3",
        "weights 6 0.1 0.2 0.3 0.4 0.5 0.6",
        "biases 3 0.1 0.2 0.3",
        "layer 1 3 1",
        "weights 3 0.7 0.8 0.9",
        "biases 1 0.4",
        "end",
    };
    const std::string base_path = temp_path("malformed_base");
    write_file(base_path, join_lines(valid));
    const nn::MLP base = nn::MLP::load(base_path);
    CHECK_EQ(base.num_layers(), 2);
    const double expected_h0 = std::tanh(0.1 * 1.0 + 0.2 * 2.0 + 0.1);
    const double expected_h1 = std::tanh(0.3 * 1.0 + 0.4 * 2.0 + 0.2);
    const double expected_h2 = std::tanh(0.5 * 1.0 + 0.6 * 2.0 + 0.3);
    const double expected_logit = 0.7 * expected_h0 + 0.8 * expected_h1 + 0.9 * expected_h2 + 0.4;
    CHECK_NEAR(base.predict_probabilities({1.0, 2.0})[0], nn::sigmoid(expected_logit), 1e-12);

    auto rejects = [&](const std::vector<std::string>& lines, const std::string& label) {
        const std::string path = temp_path("malformed_" + label);
        write_file(path, join_lines(lines));
        ++g_checks;
        if (!throws_exception([&]() { (void)nn::MLP::load(path); })) {
            record_failure(__FILE__, __LINE__, "malformed model accepted: " + label);
        }
    };
    auto mutate = [&](size_t line_index, const std::string& replacement, const std::string& label) {
        std::vector<std::string> copy = valid;
        copy[line_index] = replacement;
        rejects(copy, label);
    };

    {
        const std::string path = temp_path("malformed_empty");
        write_file(path, "");
        CHECK_THROWS(nn::MLP::load(path));
        write_file(path, "   \n\n\t\n");
        CHECK_THROWS(nn::MLP::load(path));
    }

    mutate(0, "xor-nn model v2", "bad_version");
    mutate(0, "not-a-model", "bad_magic");
    mutate(0, "xor-nn model v1 extra", "bad_header_extra");
    mutate(1, "input_dim 0", "zero_input_dim");
    mutate(1, "input_dim two", "nonnumeric_input_dim");
    mutate(1, "input_dim 3", "input_dim_mismatch");
    mutate(2, "output_type softmaxx", "bad_output_type");
    // Softmax with one output is structurally valid; verify it loads.
    {
        const std::string path = temp_path("valid_softmax_one");
        std::vector<std::string> copy = valid;
        copy[2] = "output_type softmax";
        write_file(path, join_lines(copy));
        CHECK(throws_exception([&]() { (void)nn::MLP::load(path); }) == false);
    }
    mutate(3, "loss hinge", "bad_loss");
    mutate(4, "layers 2 2 3", "layers_missing_size");
    mutate(4, "layers 3 2 3 1 1", "layers_extra_size");
    mutate(4, "layers 0 2", "layers_zero_count");
    mutate(4, "layers 100 2 1", "layers_huge_count");
    mutate(4, "layers 2 2 3 0", "layers_zero_dim");
    mutate(4, "layers 2 2 1000000 1", "layers_dim_ok_but_layer_line_mismatch");
    mutate(4, "layers 2 2000000 3 1", "layers_dim_too_large");
    mutate(4, "layers 2 1000000 1000000 1", "layers_too_many_weights");
    mutate(5, "hidden_activations 0", "hidden_count_wrong");
    mutate(5, "hidden_activations 1 gelu", "hidden_unknown");
    mutate(5, "hidden_activations 1 tanh extra", "hidden_extra_token");
    mutate(6, "class_names 3 a b c", "class_names_wrong_for_binary");
    mutate(6, "class_names 2 0", "class_names_missing");
    mutate(6, "class_names 2 same same", "class_names_duplicate");
    mutate(6, "class_names 0 extra", "class_names_extra");
    mutate(7, "normalization sometimes", "normalization_unknown");
    mutate(7, "normalization standard", "normalization_missing_vectors");
    mutate(8, "layer 1 2 3", "layer_index_wrong");
    mutate(8, "layer 0 2 4", "layer_dims_mismatch");
    mutate(8, "layer 0 2", "layer_extra_missing");
    mutate(9, "weights 5 0.1 0.2 0.3 0.4 0.5", "weights_count_wrong");
    mutate(9, "weights 6 0.1 0.2 0.3 0.4 0.5 0.6 0.7", "weights_extra_value");
    mutate(9, "weights 6 0.1 0.2 0.3 0.4 0.5 nan", "weights_nan");
    mutate(9, "weights 6 0.1 0.2 0.3 0.4 0.5 inf", "weights_inf");
    mutate(9, "weights 6 0.1 0.2 0.3 0.4 0.5 abc", "weights_nonnumeric");
    mutate(10, "biases 3 0.1 0.2", "biases_count_wrong");
    mutate(10, "biases 4 0.1 0.2 0.3 0.4", "biases_extra");
    mutate(11, "bogus line", "unknown_line");
    mutate(14, "done", "missing_end");
    mutate(13, "biases 1 0.4 garbage", "trailing_token_on_line");
    {
        std::vector<std::string> copy = valid;
        copy.push_back("trailing");
        rejects(copy, "content_after_end");
    }
    {
        std::vector<std::string> copy = valid;
        copy[14] = "end";
        copy.push_back("end");
        rejects(copy, "second_end");
    }
    {
        std::vector<std::string> copy(valid.begin(), valid.begin() + 9);
        rejects(copy, "truncated_mid_layer");
    }
    {
        std::vector<std::string> copy(valid.begin(), valid.end() - 1);
        rejects(copy, "truncated_no_end");
    }

    // Normalization validation.
    const std::vector<std::string> norm_valid = {
        "xor-nn model v1",
        "input_dim 2",
        "output_type sigmoid",
        "loss mse",
        "layers 1 2 1",
        "hidden_activations 0",
        "class_names 2 0 1",
        "normalization standard",
        "norm_mean 0 0",
        "norm_std 1 1",
        "layer 0 2 1",
        "weights 2 0 0",
        "biases 1 0",
        "end",
    };
    {
        const std::string path = temp_path("norm_valid");
        write_file(path, join_lines(norm_valid));
        const nn::MLP norm = nn::MLP::load(path);
        CHECK(norm.has_normalization());
        CHECK_NEAR(norm.predict_probabilities({1.0, 2.0})[0], 0.5, 1e-15);
        const std::string path2 = temp_path("norm_valid_saved");
        norm.save(path2);
        check_weight_exact(norm, nn::MLP::load(path2));
    }
    auto rejects_norm = [&](size_t idx, const std::string& replacement, const std::string& label) {
        std::vector<std::string> copy = norm_valid;
        copy[idx] = replacement;
        rejects(copy, label);
    };
    rejects_norm(7, "normalization none", "norm_none_with_vectors");
    rejects_norm(8, "norm_mean 0", "norm_mean_missing");
    rejects_norm(8, "norm_mean 0 abc", "norm_mean_nonnumeric");
    rejects_norm(9, "norm_std 1 0", "norm_std_zero");
    rejects_norm(9, "norm_std 1 -1", "norm_std_negative");
    rejects_norm(9, "norm_std 1 1 extra", "norm_std_extra");
    rejects_norm(9, "norm_std 1 inf", "norm_std_inf");
    {
        std::vector<std::string> copy = norm_valid;
        copy.erase(copy.begin() + 8);
        rejects(copy, "norm_missing_mean_line");
    }
}

TEST(test_dataset_loaders) {
    // XOR
    const nn::Dataset xor_data = nn::load_xor_dataset();
    CHECK_EQ(xor_data.input_dim(), 2);
    CHECK_EQ(xor_data.output_dim(), 1);
    CHECK_EQ(xor_data.num_classes(), 2);
    CHECK(xor_data.binary);
    CHECK_EQ(xor_data.X.size(), 4u);
    CHECK(xor_data.labels == std::vector<int>({0, 1, 1, 0}));
    const auto xor_targets = xor_data.targets();
    CHECK_EQ(xor_targets.size(), 4u);
    CHECK_NEAR(xor_targets[0][0], 0.0, 0.0);
    CHECK_NEAR(xor_targets[1][0], 1.0, 0.0);
    xor_data.validate();

    // Iris
    nn::DatasetPair iris_pair = nn::load_dataset("iris", g_data_dir);
    CHECK(!iris_pair.has_test);
    const nn::Dataset& iris = iris_pair.train;
    CHECK_EQ(iris.X.size(), 150u);
    CHECK_EQ(iris.input_dim(), 4);
    CHECK_EQ(iris.num_classes(), 3);
    CHECK_EQ(iris.output_dim(), 3);
    CHECK(!iris.binary);
    CHECK(iris.class_names == std::vector<std::string>({"setosa", "versicolor", "virginica"}));
    CHECK_EQ(iris.feature_names.size(), 4u);
    CHECK_EQ(iris.labels.size(), 150u);
    std::vector<int> iris_counts(3, 0);
    for (int label : iris.labels) {
        ++iris_counts[static_cast<size_t>(label)];
    }
    CHECK(iris_counts == std::vector<int>({50, 50, 50}));
    const std::vector<double> expected_means = {5.843333, 3.054000, 3.758667, 1.198667};
    for (size_t col = 0; col < 4; ++col) {
        double sum = 0.0;
        for (const auto& row : iris.X) {
            sum += row[col];
        }
        CHECK_NEAR(sum / 150.0, expected_means[col], 1e-3);
    }
    CHECK(iris.X[0] == std::vector<double>({5.1, 3.5, 1.4, 0.2}));
    CHECK_EQ(iris.labels[0], 0);
    CHECK(iris.X[149] == std::vector<double>({5.9, 3.0, 5.1, 1.8}));
    CHECK_EQ(iris.labels[149], 2);
    const auto iris_targets = iris.targets();
    CHECK_EQ(iris_targets.size(), 150u);
    CHECK_EQ(iris_targets[0].size(), 3u);
    CHECK_NEAR(iris_targets[0][0], 1.0, 0.0);
    CHECK_NEAR(iris_targets[0][1], 0.0, 0.0);
    iris.validate();

    // Digits
    nn::DatasetPair digits_pair = nn::load_dataset("digits", g_data_dir);
    CHECK(digits_pair.has_test);
    const nn::Dataset& digits_train = digits_pair.train;
    const nn::Dataset& digits_test = digits_pair.test;
    CHECK_EQ(digits_train.X.size(), 1200u);
    CHECK_EQ(digits_test.X.size(), 400u);
    CHECK_EQ(digits_train.input_dim(), 64);
    CHECK_EQ(digits_test.input_dim(), 64);
    CHECK_EQ(digits_train.num_classes(), 10);
    CHECK(digits_train.class_names == std::vector<std::string>(
                                         {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}));
    CHECK(digits_train.class_names == digits_test.class_names);
    std::vector<int> train_counts(10, 0);
    std::vector<int> test_counts(10, 0);
    for (int label : digits_train.labels) {
        ++train_counts[static_cast<size_t>(label)];
    }
    for (int label : digits_test.labels) {
        ++test_counts[static_cast<size_t>(label)];
    }
    CHECK(train_counts == std::vector<int>(10, 120));
    CHECK(test_counts == std::vector<int>(10, 40));
    for (const auto& row : digits_train.X) {
        CHECK_EQ(row.size(), 64u);
        for (double v : row) {
            CHECK(v >= 0.0 && v <= 16.0);
            CHECK_NEAR(v, std::floor(v), 0.0);
        }
    }
    for (const auto& row : digits_test.X) {
        for (double v : row) {
            CHECK(v >= 0.0 && v <= 16.0);
        }
    }
    const nn::Dataset all_digits = nn::concatenate(digits_train, digits_test);
    CHECK_EQ(all_digits.X.size(), 1600u);
    CHECK_EQ(all_digits.labels.size(), 1600u);
    all_digits.validate();
    CHECK_THROWS(nn::concatenate(digits_train, iris));

    CHECK_THROWS(nn::load_dataset("mnist", g_data_dir));
    CHECK_THROWS(nn::load_dataset("iris", g_tmp_dir + "/missing_dir"));
}

TEST(test_csv_loader_and_errors) {
    auto write_csv = [&](const std::string& name, const std::string& content) {
        const std::string path = temp_path(name);
        write_file(path, content);
        return path;
    };

    // Integer labels are sorted numerically, not lexicographically.
    const std::string int_csv = write_csv(
        "int_labels",
        "f0,f1,label\n1.0,2.0,10\n3.0,4.0,2\n5.0,6.0,2\n");
    const nn::Dataset int_data = nn::load_csv_dataset(int_csv);
    CHECK(int_data.class_names == std::vector<std::string>({"2", "10"}));
    CHECK(int_data.labels == std::vector<int>({1, 0, 0}));
    CHECK_EQ(int_data.input_dim(), 2);
    CHECK_EQ(int_data.output_dim(), 2);
    CHECK(int_data.feature_names == std::vector<std::string>({"f0", "f1"}));
    CHECK(!int_data.binary);

    // String labels are sorted lexicographically and mapped to classes.
    const std::string str_csv = write_csv(
        "str_labels",
        "x,label\n1.0,beta\n2.0,alpha\n3.0,gamma\n");
    const nn::Dataset str_data = nn::load_csv_dataset(str_csv);
    CHECK(str_data.class_names == std::vector<std::string>({"alpha", "beta", "gamma"}));
    CHECK(str_data.labels == std::vector<int>({1, 0, 2}));
    const auto str_targets = str_data.targets();
    CHECK_NEAR(str_targets[0][1], 1.0, 0.0);
    CHECK_NEAR(str_targets[1][0], 1.0, 0.0);

    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_empty", "")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_header_only", "a,b,label\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_missing_field", "a,b,label\n1,2\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_extra_field", "a,b,label\n1,2,3,4\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_non_numeric", "a,b,label\n1,abc,0\n2,3,1\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_nan", "a,b,label\n1,nan,0\n2,3,1\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_inf", "a,b,label\n1,inf,0\n2,3,1\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_empty_label", "a,b,label\n1,2,\n3,4,0\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_one_class", "a,label\n1,x\n2,x\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_one_column", "label\nx\ny\n")));
    CHECK_THROWS(nn::load_csv_dataset(write_csv("csv_empty_header_name", "a,,label\n1,2,x\n3,4,y\n")));
    CHECK_THROWS(nn::load_csv_dataset(temp_path("no_such_csv")));

    // Leading/trailing spaces and CRLF line endings are tolerated.
    const std::string spaced_csv = write_csv(
        "spaced",
        "a, b, label\r\n 1.5 , -2 , yes \r\n 3 , 4 , no \r\n\r\n");
    const nn::Dataset spaced = nn::load_csv_dataset(spaced_csv);
    CHECK_EQ(spaced.X.size(), 2u);
    CHECK(spaced.X[0] == std::vector<double>({1.5, -2.0}));
    CHECK(spaced.class_names == std::vector<std::string>({"no", "yes"}));
    CHECK(spaced.labels == std::vector<int>({1, 0}));
}

TEST(test_stratified_split) {
    const nn::Dataset iris = nn::load_dataset("iris", g_data_dir).train;
    const nn::DatasetSplit split = nn::stratified_split(iris, 0.2, 42);
    CHECK_EQ(split.train.X.size(), 120u);
    CHECK_EQ(split.val.X.size(), 30u);
    std::vector<int> train_counts(3, 0);
    std::vector<int> val_counts(3, 0);
    for (int label : split.train.labels) {
        ++train_counts[static_cast<size_t>(label)];
    }
    for (int label : split.val.labels) {
        ++val_counts[static_cast<size_t>(label)];
    }
    CHECK(train_counts == std::vector<int>({40, 40, 40}));
    CHECK(val_counts == std::vector<int>({10, 10, 10}));
    CHECK(split.train.input_dim() == 4);
    CHECK(split.train.class_names == iris.class_names);
    CHECK(!split.train.binary);
    CHECK(split.train.feature_names == iris.feature_names);
    split.train.validate();
    split.val.validate();

    const nn::DatasetSplit same = nn::stratified_split(iris, 0.2, 42);
    CHECK(same.train.X == split.train.X);
    CHECK(same.train.labels == split.train.labels);
    CHECK(same.val.X == split.val.X);
    CHECK(same.val.labels == split.val.labels);
    const nn::DatasetSplit other = nn::stratified_split(iris, 0.2, 43);
    CHECK(other.val.X.size() == 30u);
    CHECK(!(other.val.X == split.val.X));

    const nn::DatasetPair digits = nn::load_dataset("digits", g_data_dir);
    const nn::DatasetSplit digit_split = nn::stratified_split(digits.train, 0.2, 7);
    CHECK_EQ(digit_split.train.X.size(), 960u);
    CHECK_EQ(digit_split.val.X.size(), 240u);
    std::vector<int> digit_val_counts(10, 0);
    for (int label : digit_split.val.labels) {
        ++digit_val_counts[static_cast<size_t>(label)];
    }
    CHECK(digit_val_counts == std::vector<int>(10, 24));

    CHECK_THROWS(nn::stratified_split(iris, 0.0, 1));
    CHECK_THROWS(nn::stratified_split(iris, 1.0, 1));
    CHECK_THROWS(nn::stratified_split(iris, -0.2, 1));
    CHECK_THROWS(nn::stratified_split(iris, 1.5, 1));
    CHECK_THROWS(nn::stratified_split(iris, std::numeric_limits<double>::quiet_NaN(), 1));
}

TEST(test_training_iris_accuracy) {
    const nn::DatasetPair pair = nn::load_dataset("iris", g_data_dir);
    const nn::DatasetSplit split = nn::stratified_split(pair.train, 0.2, 42);
    const std::vector<std::vector<double>> train_targets = split.train.targets();
    const std::vector<std::vector<double>> val_targets = split.val.targets();

    nn::MLP net = nn::MLP::create({4, 8, 3}, {nn::Activation::Tanh}, nn::OutputType::Softmax,
                                  nn::LossType::CrossEntropy, 42);
    net.set_class_names(split.train.class_names);
    std::vector<double> mean;
    std::vector<double> stddev;
    nn::compute_standardization(split.train.X, mean, stddev);
    net.set_normalization(mean, stddev);

    nn::TrainConfig config;
    config.epochs = 200;
    config.learning_rate = 0.05;
    config.momentum = 0.9;
    config.l2 = 1e-4;
    config.batch_size = 8;
    config.seed = 42;
    nn::TrainingHistory history = nn::train(net, split.train.X, train_targets, &split.val.X,
                                            &val_targets, config);
    CHECK_EQ(history.epochs_run, 200);
    CHECK(history.has_validation);
    const nn::EpochMetrics val_metrics = net.evaluate(split.val.X, val_targets);
    const nn::EpochMetrics train_metrics = net.evaluate(split.train.X, train_targets);
    CHECK_NEAR(val_metrics.accuracy(), history.val_accuracy.back(), 1e-15);
    CHECK(val_metrics.accuracy() >= 0.90);
    CHECK(train_metrics.accuracy() >= 0.90);
    CHECK_EQ(val_metrics.total, 30);
    CHECK(std::isfinite(val_metrics.loss));
}

TEST(test_training_digits_accuracy) {
    const nn::DatasetPair pair = nn::load_dataset("digits", g_data_dir);
    const std::vector<std::vector<double>> train_targets = pair.train.targets();
    const std::vector<std::vector<double>> test_targets = pair.test.targets();

    nn::MLP net = nn::MLP::create({64, 48, 10}, {nn::Activation::Relu}, nn::OutputType::Softmax,
                                  nn::LossType::CrossEntropy, 42);
    net.set_class_names(pair.train.class_names);
    std::vector<double> mean;
    std::vector<double> stddev;
    nn::compute_standardization(pair.train.X, mean, stddev);
    net.set_normalization(mean, stddev);

    nn::TrainConfig config;
    config.epochs = 40;
    config.learning_rate = 0.05;
    config.momentum = 0.9;
    config.l2 = 1e-4;
    config.batch_size = 32;
    config.seed = 42;
    nn::train(net, pair.train.X, train_targets, nullptr, nullptr, config);
    const nn::EpochMetrics test_metrics = net.evaluate(pair.test.X, test_targets);
    CHECK(test_metrics.accuracy() >= 0.88);
    CHECK_EQ(test_metrics.total, 400);
    CHECK(std::isfinite(test_metrics.loss));
}

void run_all_tests() {
    int passed = 0;
    for (const TestCase& test : test_registry()) {
        g_current_test = test.name;
        const size_t failures_before = g_failures.size();
        try {
            test.fn();
        } catch (const std::exception& error) {
            record_failure(__FILE__, __LINE__, std::string("uncaught exception: ") + error.what());
        } catch (...) {
            record_failure(__FILE__, __LINE__, "uncaught unknown exception");
        }
        if (g_failures.size() == failures_before) {
            std::cout << "[PASS] " << test.name << '\n';
            ++passed;
        } else {
            std::cout << "[FAIL] " << test.name << " (" << (g_failures.size() - failures_before)
                      << " check failure(s))\n";
        }
    }
    if (!g_failures.empty()) {
        std::cout << "\nFailures:\n";
        for (const Failure& failure : g_failures) {
            std::cout << "  " << failure.test << " @ " << failure.file << ':' << failure.line
                      << ": " << failure.message << '\n';
        }
    }
    std::cout << "\nSummary: " << passed << "/" << test_registry().size() << " tests passed, "
              << g_checks << " checks, " << g_failures.size() << " failure(s)\n";
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) {
            g_data_dir = argv[++i];
        } else if (arg.rfind("--data-dir=", 0) == 0) {
            g_data_dir = arg.substr(11);
        } else {
            std::cerr << "usage: test_nn [--data-dir DIR]\n";
            return 2;
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(g_tmp_dir, ec);
    std::filesystem::create_directories(g_tmp_dir, ec);
    if (ec) {
        std::cerr << "failed to create temp directory " << g_tmp_dir << ": " << ec.message() << '\n';
        return 1;
    }
    run_all_tests();
    std::filesystem::remove_all(g_tmp_dir, ec);
    return g_failures.empty() ? 0 : 1;
}
