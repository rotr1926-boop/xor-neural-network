#include "dataset.hpp"
#include "nn.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CliError : std::runtime_error {
    int exit_code;
    explicit CliError(const std::string& message, int code = 1)
        : std::runtime_error(message), exit_code(code) {}
};

[[noreturn]] void usage_error(const std::string& message) {
    throw CliError(message, 2);
}

struct ParsedOptions {
    std::map<std::string, std::string> values;
    std::set<std::string> flags;

    bool has_value(const std::string& key) const { return values.find(key) != values.end(); }
    bool has_flag(const std::string& key) const { return flags.find(key) != flags.end(); }
    const std::string& value(const std::string& key) const { return values.at(key); }
};

ParsedOptions parse_options(int argc, char** argv, int start,
                            const std::set<std::string>& value_options,
                            const std::set<std::string>& flag_options) {
    ParsedOptions options;
    for (int i = start; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0 || arg.size() == 2) {
            usage_error("unexpected argument '" + arg + "' (options start with --)");
        }
        std::string key = arg.substr(2);
        std::string value;
        bool has_inline_value = false;
        const size_t equals = key.find('=');
        if (equals != std::string::npos) {
            value = key.substr(equals + 1);
            key = key.substr(0, equals);
            has_inline_value = true;
        }
        if (flag_options.count(key) != 0) {
            if (has_inline_value) {
                usage_error("option '--" + key + "' does not take a value");
            }
            if (options.flags.count(key) != 0) {
                usage_error("option '--" + key + "' specified more than once");
            }
            options.flags.insert(key);
        } else if (value_options.count(key) != 0) {
            if (!has_inline_value) {
                if (i + 1 >= argc) {
                    usage_error("option '--" + key + "' requires a value");
                }
                value = argv[++i];
            }
            if (options.values.count(key) != 0) {
                usage_error("option '--" + key + "' specified more than once");
            }
            options.values[key] = value;
        } else {
            usage_error("unknown option '--" + key + "'");
        }
    }
    return options;
}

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

int parse_int_value(const std::string& text, const std::string& option, long long min_value, long long max_value) {
    if (text.empty()) {
        usage_error("invalid value for --" + option + ": empty value");
    }
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE || value < min_value || value > max_value) {
        usage_error("invalid value for --" + option + ": '" + text + "' (expected integer in range [" +
                    std::to_string(min_value) + ", " + std::to_string(max_value) + "])");
    }
    return static_cast<int>(value);
}

double parse_double_value(const std::string& text, const std::string& option) {
    if (text.empty()) {
        usage_error("invalid value for --" + option + ": empty value");
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        usage_error("invalid value for --" + option + ": '" + text + "' (expected a finite number)");
    }
    return value;
}

uint64_t parse_seed_value(const std::string& text) {
    if (text.empty()) {
        usage_error("invalid value for --seed: empty value");
    }
    for (char c : text) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            usage_error("invalid value for --seed: '" + text + "' (expected a non-negative integer)");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0') {
        usage_error("invalid value for --seed: '" + text + "' (out of range)");
    }
    return static_cast<uint64_t>(value);
}

std::vector<std::string> split_commas(const std::string& text, const std::string& option) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        const std::string part = trim_copy(text.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (part.empty()) {
            usage_error("invalid value for --" + option + ": '" + text + "' contains an empty item");
        }
        parts.push_back(part);
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return parts;
}

std::vector<int> parse_layers_value(const std::string& text) {
    const std::vector<std::string> parts = split_commas(text, "layers");
    std::vector<int> layers;
    layers.reserve(parts.size());
    for (const std::string& part : parts) {
        layers.push_back(parse_int_value(part, "layers", 1, 1000000));
    }
    return layers;
}

std::string require_nonempty(const std::string& value, const std::string& option) {
    if (value.empty()) {
        usage_error("option '--" + option + "' requires a non-empty value");
    }
    return value;
}

void validate_dataset_name(const std::string& name) {
    if (name != "xor" && name != "iris" && name != "digits") {
        usage_error("invalid value for --dataset: '" + name + "' (expected xor, iris, or digits)");
    }
}

enum class Normalize { None, Standard };

struct DatasetDefaults {
    std::vector<int> layers;
    nn::Activation activation;
    nn::OutputType output;
    nn::LossType loss;
    double learning_rate;
    double momentum;
    double l2;
    int epochs;
    int batch_size;
    double val_split;
    Normalize normalize;
};

DatasetDefaults defaults_for(const std::string& dataset) {
    if (dataset == "xor") {
        return DatasetDefaults{{2, 4, 1}, nn::Activation::Sigmoid, nn::OutputType::Sigmoid, nn::LossType::MSE,
                               0.5, 0.9, 0.0, 3000, 4, 0.0, Normalize::None};
    }
    if (dataset == "iris") {
        return DatasetDefaults{{4, 8, 3}, nn::Activation::Tanh, nn::OutputType::Softmax, nn::LossType::CrossEntropy,
                               0.05, 0.9, 1e-4, 200, 8, 0.2, Normalize::Standard};
    }
    // digits
    return DatasetDefaults{{64, 48, 10}, nn::Activation::Relu, nn::OutputType::Softmax, nn::LossType::CrossEntropy,
                           0.05, 0.9, 1e-4, 40, 32, 0.0, Normalize::Standard};
}

struct TrainingSetup {
    std::vector<int> layer_sizes;
    std::vector<nn::Activation> hidden_activations;
    nn::OutputType output_type;
    nn::LossType loss_type;
    Normalize normalize;
    nn::TrainConfig train_config;
    double val_split;
    bool quiet;
    int log_every;
};

TrainingSetup resolve_training_setup(const ParsedOptions& options,
                                     const DatasetDefaults& defaults,
                                     const nn::Dataset& dataset,
                                     const std::string& dataset_name) {
    TrainingSetup setup;
    setup.layer_sizes = defaults.layers;
    if (options.has_value("layers")) {
        setup.layer_sizes = parse_layers_value(require_nonempty(options.value("layers"), "layers"));
    }
    if (setup.layer_sizes.size() < 2) {
        usage_error("--layers requires at least two sizes (input and output)");
    }
    if (setup.layer_sizes.front() != dataset.input_dim()) {
        usage_error("first layer size " + std::to_string(setup.layer_sizes.front()) +
                    " does not match input dimension " + std::to_string(dataset.input_dim()) +
                    " of dataset '" + dataset_name + "'");
    }
    if (setup.layer_sizes.back() != dataset.output_dim()) {
        std::string expected = std::to_string(dataset.output_dim());
        if (!dataset.binary) {
            expected += " (one per class: " + std::to_string(dataset.num_classes()) + " classes)";
        } else {
            expected += " (single sigmoid output for binary dataset)";
        }
        usage_error("last layer size " + std::to_string(setup.layer_sizes.back()) +
                    " does not match expected output dimension " + expected);
    }
    const int hidden_count = static_cast<int>(setup.layer_sizes.size()) - 2;
    if (hidden_count == 0) {
        if (options.has_value("activation")) {
            usage_error("--activation is not applicable to a network with no hidden layers");
        }
        setup.hidden_activations.clear();
    } else if (options.has_value("activation")) {
        const std::vector<std::string> tokens =
            split_commas(require_nonempty(options.value("activation"), "activation"), "activation");
        std::vector<nn::Activation> parsed;
        for (const std::string& token : tokens) {
            nn::Activation activation;
            if (!nn::parse_activation(token, activation)) {
                usage_error("invalid value for --activation: '" + token + "' (expected sigmoid, tanh, or relu)");
            }
            parsed.push_back(activation);
        }
        if (parsed.size() == 1) {
            setup.hidden_activations.assign(static_cast<size_t>(hidden_count), parsed[0]);
        } else if (static_cast<int>(parsed.size()) == hidden_count) {
            setup.hidden_activations = std::move(parsed);
        } else {
            usage_error("--activation lists " + std::to_string(parsed.size()) +
                        " activations but the architecture has " + std::to_string(hidden_count) +
                        " hidden layer(s)");
        }
    } else {
        setup.hidden_activations.assign(static_cast<size_t>(hidden_count), defaults.activation);
    }

    nn::OutputType output_type = defaults.output;
    if (options.has_value("output")) {
        const std::string& text = options.value("output");
        if (!nn::parse_output_type(text, output_type)) {
            usage_error("invalid value for --output: '" + text + "' (expected sigmoid or softmax)");
        }
    }
    if (dataset.output_dim() == 1) {
        if (output_type != nn::OutputType::Sigmoid) {
            usage_error("dataset '" + dataset_name + "' is binary; --output must be sigmoid");
        }
    } else if (output_type != nn::OutputType::Softmax) {
        usage_error("dataset '" + dataset_name + "' has " + std::to_string(dataset.num_classes()) +
                    " classes; --output must be softmax");
    }
    setup.output_type = output_type;

    nn::LossType loss_type = defaults.loss;
    if (options.has_value("loss")) {
        const std::string& text = options.value("loss");
        if (!nn::parse_loss_type(text, loss_type)) {
            usage_error("invalid value for --loss: '" + text + "' (expected mse or cross-entropy)");
        }
    }
    setup.loss_type = loss_type;

    Normalize normalize = defaults.normalize;
    if (options.has_value("normalize")) {
        const std::string& text = options.value("normalize");
        if (text == "none") {
            normalize = Normalize::None;
        } else if (text == "standard") {
            normalize = Normalize::Standard;
        } else {
            usage_error("invalid value for --normalize: '" + text + "' (expected none or standard)");
        }
    }
    setup.normalize = normalize;

    double val_split = defaults.val_split;
    if (options.has_value("val-split")) {
        val_split = parse_double_value(options.value("val-split"), "val-split");
        if (!(val_split >= 0.0 && val_split < 1.0)) {
            usage_error("invalid value for --val-split: '" + options.value("val-split") +
                        "' (expected a fraction in [0, 1))");
        }
    }
    setup.val_split = val_split;

    setup.train_config.epochs = defaults.epochs;
    if (options.has_value("epochs")) {
        setup.train_config.epochs = parse_int_value(options.value("epochs"), "epochs", 1, 1000000);
    }
    setup.train_config.learning_rate = defaults.learning_rate;
    if (options.has_value("lr")) {
        setup.train_config.learning_rate = parse_double_value(options.value("lr"), "lr");
        if (!(setup.train_config.learning_rate > 0.0)) {
            usage_error("invalid value for --lr: '" + options.value("lr") + "' (expected a number > 0)");
        }
    }
    setup.train_config.momentum = defaults.momentum;
    if (options.has_value("momentum")) {
        setup.train_config.momentum = parse_double_value(options.value("momentum"), "momentum");
        if (!(setup.train_config.momentum >= 0.0 && setup.train_config.momentum < 1.0)) {
            usage_error("invalid value for --momentum: '" + options.value("momentum") +
                        "' (expected a number in [0, 1))");
        }
    }
    setup.train_config.l2 = defaults.l2;
    if (options.has_value("l2")) {
        setup.train_config.l2 = parse_double_value(options.value("l2"), "l2");
        if (!(setup.train_config.l2 >= 0.0)) {
            usage_error("invalid value for --l2: '" + options.value("l2") + "' (expected a number >= 0)");
        }
    }
    setup.train_config.batch_size = defaults.batch_size;
    if (options.has_value("batch-size")) {
        setup.train_config.batch_size = parse_int_value(options.value("batch-size"), "batch-size", 1, 1000000);
    }
    setup.train_config.seed = 42;
    if (options.has_value("seed")) {
        setup.train_config.seed = parse_seed_value(options.value("seed"));
    }
    setup.train_config.shuffle = true;
    setup.quiet = options.has_flag("quiet");
    const int default_log = std::max(1, setup.train_config.epochs / 10);
    setup.log_every = default_log;
    if (options.has_value("log-every")) {
        setup.log_every = parse_int_value(options.value("log-every"), "log-every", 1, 1000000);
    }
    return setup;
}

nn::MLP build_network(const TrainingSetup& setup,
                      const nn::Dataset& dataset,
                      const std::vector<std::vector<double>>& train_X) {
    nn::MLP net = nn::MLP::create(setup.layer_sizes, setup.hidden_activations, setup.output_type,
                                  setup.loss_type, setup.train_config.seed);
    net.set_class_names(dataset.class_names);
    if (setup.normalize == Normalize::Standard) {
        std::vector<double> mean;
        std::vector<double> stddev;
        nn::compute_standardization(train_X, mean, stddev);
        net.set_normalization(mean, stddev);
    }
    return net;
}

std::string join_ints(const std::vector<int>& values) {
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ',';
        }
        out << values[i];
    }
    return out.str();
}

std::string join_activations(const std::vector<nn::Activation>& values) {
    if (values.empty()) {
        return "none";
    }
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out << ',';
        }
        out << nn::activation_name(values[i]);
    }
    return out.str();
}

std::string normalize_label(Normalize normalize) {
    return normalize == Normalize::Standard ? "standard" : "none";
}

void print_metrics_line(const std::string& label, const nn::EpochMetrics& metrics) {
    std::cout << label << ": loss=" << std::setprecision(6) << metrics.loss
              << " accuracy=" << std::setprecision(6) << metrics.accuracy()
              << " (" << metrics.correct << "/" << metrics.total << ")\n";
}

void print_epoch_line(int epoch, int total_epochs, const nn::EpochMetrics& train_metrics,
                      const nn::EpochMetrics* val_metrics, const std::string& val_label) {
    std::cout << "Epoch " << epoch << "/" << total_epochs
              << " train_loss=" << std::setprecision(6) << train_metrics.loss
              << " train_acc=" << std::setprecision(6) << train_metrics.accuracy();
    if (val_metrics != nullptr) {
        const std::string prefix = (val_label == "test") ? "test" : "val";
        std::cout << ' ' << prefix << "_loss=" << std::setprecision(6) << val_metrics->loss
                  << ' ' << prefix << "_acc=" << std::setprecision(6) << val_metrics->accuracy();
    }
    std::cout << '\n';
}

std::vector<double> parse_feature_vector(const std::string& text, const std::string& context) {
    const std::string trimmed = trim_copy(text);
    if (trimmed.empty()) {
        throw std::runtime_error(context + ": empty input vector");
    }
    std::vector<double> values;
    auto parse_number = [&](const std::string& token) {
        if (token.empty()) {
            throw std::runtime_error(context + ": empty number in input");
        }
        errno = 0;
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) {
            throw std::runtime_error(context + ": invalid number '" + token + "'");
        }
        values.push_back(value);
    };
    if (trimmed.find(',') != std::string::npos) {
        size_t start = 0;
        while (true) {
            const size_t comma = trimmed.find(',', start);
            const std::string part = trim_copy(trimmed.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (part.empty()) {
                throw std::runtime_error(context + ": empty value in comma-separated input");
            }
            parse_number(part);
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
    } else {
        std::istringstream stream(trimmed);
        std::string token;
        while (stream >> token) {
            parse_number(token);
        }
    }
    if (values.empty()) {
        throw std::runtime_error(context + ": no numbers found in input vector");
    }
    return values;
}

void print_global_help(std::ostream& out) {
    out <<
        "nn - from-scratch feedforward neural network toolkit (C++17)\n"
        "\n"
        "Usage:\n"
        "  nn <command> [options]\n"
        "\n"
        "Commands:\n"
        "  train     Train a network on xor, iris, or digits\n"
        "  eval      Evaluate a saved model on a dataset\n"
        "  predict   Predict with a saved model from --input or stdin\n"
        "  xor       Train and print the XOR truth table demo\n"
        "  help      Show help (also 'nn <command> --help')\n"
        "\n"
        "Examples:\n"
        "  nn xor\n"
        "  nn train --dataset xor --layers 2,4,1 --epochs 3000 --save xor.nn\n"
        "  nn train --dataset iris --data-dir data --save iris.nn\n"
        "  nn eval --load iris.nn --dataset iris --split val --val-split 0.2 --seed 42\n"
        "  nn predict --load iris.nn --input \"5.1,3.5,1.4,0.2\"\n"
        "  printf \"0,0\\n1,0\\n\" | nn predict --load xor.nn\n";
}

void print_train_help(std::ostream& out) {
    out <<
        "Usage: nn train --dataset <xor|iris|digits> [options]\n"
        "\n"
        "Trains a fully connected MLP with mini-batch SGD, momentum, and optional\n"
        "L2 regularization. Prints per-epoch metrics and final accuracy/loss.\n"
        "\n"
        "Options:\n"
        "  --dataset NAME        xor, iris, or digits (required)\n"
        "  --data-dir DIR        dataset directory (default: data)\n"
        "  --layers LIST         comma-separated layer sizes, e.g. 4,16,16,3\n"
        "                        defaults: xor 2,4,1 | iris 4,8,3 | digits 64,48,10\n"
        "  --activation ACT      sigmoid, tanh, relu, or a comma list per hidden layer\n"
        "                        defaults: xor sigmoid | iris tanh | digits relu\n"
        "  --output TYPE         sigmoid (binary) or softmax (multiclass); validated\n"
        "                        against the dataset (default: dataset-appropriate)\n"
        "  --loss TYPE           mse or cross-entropy (default: xor mse, others cross-entropy)\n"
        "  --normalize MODE      none or standard (default: standard for iris/digits)\n"
        "  --epochs N            number of epochs (defaults: xor 3000 | iris 200 | digits 40)\n"
        "  --lr F                learning rate (defaults: xor 0.5 | iris/digits 0.05)\n"
        "  --batch-size N        mini-batch size (defaults: xor 4 | iris 8 | digits 32)\n"
        "  --momentum F          momentum in [0, 1) (default: 0.9)\n"
        "  --l2 F                L2 weight decay >= 0 (defaults: xor 0 | iris/digits 1e-4)\n"
        "  --seed N              random seed for init, shuffling, and validation split (default: 42)\n"
        "  --val-split F         stratified validation fraction in [0, 1)\n"
        "                        defaults: xor 0 | iris 0.2 | digits 0\n"
        "                        (digits evaluates on data/digits_test.csv when val-split is 0)\n"
        "  --log-every N         progress logging interval in epochs (default: epochs/10)\n"
        "  --quiet               suppress per-epoch progress lines (final summary still printed)\n"
        "  --save FILE           save the trained model (text format, version 1)\n"
        "  --help                show this help\n";
}

void print_eval_help(std::ostream& out) {
    out <<
        "Usage: nn eval --load FILE --dataset <xor|iris|digits> [options]\n"
        "\n"
        "Evaluates a saved model and prints average loss and accuracy.\n"
        "\n"
        "Options:\n"
        "  --load FILE           model file to load (required)\n"
        "  --dataset NAME        xor, iris, or digits (required)\n"
        "  --data-dir DIR        dataset directory (default: data)\n"
        "  --split SPLIT         all, val, train, or test\n"
        "                        (default: digits -> test, others -> all)\n"
        "                        all:   all available rows (train + test for digits)\n"
        "                        train: the dataset's training file\n"
        "                        val:   held-out part of the training file via stratified split\n"
        "                        test:  predefined test file (digits only)\n"
        "  --val-split F         stratified validation fraction for --split val (default: 0.2)\n"
        "  --seed N              seed for --split val (default: 42)\n"
        "  --help                show this help\n";
}

void print_predict_help(std::ostream& out) {
    out <<
        "Usage: nn predict --load FILE [--input \"x1,x2,...\"]\n"
        "\n"
        "Runs the saved model on one input vector from --input, or one vector per\n"
        "non-empty line on stdin (comma- or whitespace-separated numbers).\n"
        "Binary models print:  class=<0|1> probability=<p>\n"
        "Multiclass models print: class=<index> [name=<label>] confidence=<p>\n"
        "\n"
        "Options:\n"
        "  --load FILE           model file to load (required)\n"
        "  --input VECTOR        input features, e.g. \"5.1,3.5,1.4,0.2\"\n"
        "  --help                show this help\n";
}

void print_xor_help(std::ostream& out) {
    out <<
        "Usage: nn xor [options]\n"
        "\n"
        "Trains the classic 2-input XOR network with sigmoid/MSE defaults and prints\n"
        "the full truth table with predicted outputs. Exits non-zero if not 4/4.\n"
        "\n"
        "Options:\n"
        "  --layers LIST         layer sizes (default: 2,4,1)\n"
        "  --activation ACT      hidden activation (default: sigmoid)\n"
        "  --loss TYPE           mse or cross-entropy (default: mse)\n"
        "  --normalize MODE      none or standard (default: none)\n"
        "  --epochs N            epochs (default: 3000)\n"
        "  --lr F                learning rate (default: 0.5)\n"
        "  --batch-size N        mini-batch size (default: 4)\n"
        "  --momentum F          momentum in [0, 1) (default: 0.9)\n"
        "  --l2 F                L2 weight decay >= 0 (default: 0)\n"
        "  --seed N              random seed (default: 42)\n"
        "  --log-every N         print progress every N epochs (default: no progress)\n"
        "  --quiet               suppress progress even if --log-every is set\n"
        "  --save FILE           save the trained model\n"
        "  --help                show this help\n";
}

void print_command_help(const std::string& command, std::ostream& out) {
    if (command == "train") {
        print_train_help(out);
    } else if (command == "eval") {
        print_eval_help(out);
    } else if (command == "predict") {
        print_predict_help(out);
    } else if (command == "xor") {
        print_xor_help(out);
    } else {
        usage_error("unknown command '" + command + "'");
    }
}

int cmd_train(int argc, char** argv) {
    const std::set<std::string> value_options = {
        "dataset", "data-dir", "layers", "activation", "output", "loss", "normalize",
        "epochs", "lr", "batch-size", "momentum", "l2", "seed", "val-split",
        "log-every", "save"};
    const std::set<std::string> flag_options = {"quiet"};
    const ParsedOptions options = parse_options(argc, argv, 2, value_options, flag_options);

    if (!options.has_value("dataset")) {
        usage_error("--dataset is required (xor, iris, or digits)");
    }
    const std::string& dataset_name = options.value("dataset");
    validate_dataset_name(dataset_name);
    const std::string data_dir = options.has_value("data-dir")
                                     ? require_nonempty(options.value("data-dir"), "data-dir")
                                     : "data";
    const std::string save_path = options.has_value("save")
                                      ? require_nonempty(options.value("save"), "save")
                                      : "";

    nn::DatasetPair pair = nn::load_dataset(dataset_name, data_dir);
    pair.train.validate();
    if (pair.has_test) {
        pair.test.validate();
    }
    const DatasetDefaults defaults = defaults_for(dataset_name);
    const TrainingSetup setup = resolve_training_setup(options, defaults, pair.train, dataset_name);

    nn::Dataset train_set;
    nn::Dataset val_set;
    bool has_val = false;
    std::string val_label;
    if (setup.val_split > 0.0) {
        nn::DatasetSplit split = nn::stratified_split(pair.train, setup.val_split, setup.train_config.seed);
        train_set = std::move(split.train);
        val_set = std::move(split.val);
        has_val = true;
        val_label = "validation";
    } else {
        train_set = pair.train;
        if (pair.has_test) {
            val_set = pair.test;
            has_val = true;
            val_label = "test";
        }
    }

    const std::vector<std::vector<double>> train_targets = train_set.targets();
    const std::vector<std::vector<double>> val_targets =
        has_val ? val_set.targets() : std::vector<std::vector<double>>{};

    nn::MLP net = build_network(setup, train_set, train_set.X);

    std::cout << "Dataset: " << dataset_name << " (" << train_set.X.size() << " training samples";
    if (has_val) {
        std::cout << ", " << val_set.X.size() << ' ' << val_label << " samples";
    }
    std::cout << ", " << train_set.input_dim() << " inputs, " << train_set.num_classes() << " classes)\n";
    std::cout << "Model: layers=" << join_ints(setup.layer_sizes)
              << " activations=" << join_activations(setup.hidden_activations)
              << " output=" << nn::output_type_name(setup.output_type)
              << " loss=" << nn::loss_type_name(setup.loss_type)
              << " normalize=" << normalize_label(setup.normalize) << '\n';
    std::cout << "Hyperparameters: epochs=" << setup.train_config.epochs
              << " lr=" << setup.train_config.learning_rate
              << " batch_size=" << setup.train_config.batch_size
              << " momentum=" << setup.train_config.momentum
              << " l2=" << setup.train_config.l2
              << " seed=" << setup.train_config.seed
              << " val_split=" << setup.val_split << '\n';

    nn::EpochCallback callback;
    if (!setup.quiet) {
        const int log_every = setup.log_every;
        const int total_epochs = setup.train_config.epochs;
        callback = [log_every, total_epochs, &val_label](int epoch, const nn::EpochMetrics& train_metrics,
                                                         const nn::EpochMetrics* val_metrics) {
            if (epoch != 1 && epoch != total_epochs && (epoch - 1) % log_every != 0) {
                return;
            }
            print_epoch_line(epoch, total_epochs, train_metrics, val_metrics, val_label);
        };
    }

    nn::train(net, train_set.X, train_targets,
              has_val ? &val_set.X : nullptr,
              has_val ? &val_targets : nullptr,
              setup.train_config, callback);

    const nn::EpochMetrics train_metrics = net.evaluate(train_set.X, train_targets);
    print_metrics_line("Final train", train_metrics);
    if (has_val) {
        const nn::EpochMetrics val_metrics = net.evaluate(val_set.X, val_targets);
        print_metrics_line(val_label == "test" ? "Final test" : "Final validation", val_metrics);
    }
    if (pair.has_test && val_label != "test") {
        const std::vector<std::vector<double>> test_targets = pair.test.targets();
        const nn::EpochMetrics test_metrics = net.evaluate(pair.test.X, test_targets);
        print_metrics_line("Final test", test_metrics);
    }
    if (!save_path.empty()) {
        net.save(save_path);
        std::cout << "Saved model to " << save_path << '\n';
    }
    return 0;
}

int cmd_eval(int argc, char** argv) {
    const std::set<std::string> value_options = {"load", "dataset", "data-dir", "split", "val-split", "seed"};
    const ParsedOptions options = parse_options(argc, argv, 2, value_options, {});

    if (!options.has_value("load")) {
        usage_error("--load is required");
    }
    if (!options.has_value("dataset")) {
        usage_error("--dataset is required (xor, iris, or digits)");
    }
    const std::string load_path = require_nonempty(options.value("load"), "load");
    const std::string dataset_name = options.value("dataset");
    validate_dataset_name(dataset_name);
    const std::string data_dir = options.has_value("data-dir")
                                     ? require_nonempty(options.value("data-dir"), "data-dir")
                                     : "data";

    std::string split = (dataset_name == "digits") ? "test" : "all";
    if (options.has_value("split")) {
        split = options.value("split");
        if (split != "all" && split != "train" && split != "val" && split != "test") {
            usage_error("invalid value for --split: '" + split + "' (expected all, train, val, or test)");
        }
    }
    if (options.has_value("val-split") && split != "val") {
        usage_error("--val-split is only valid with --split val");
    }
    if (options.has_value("seed") && split != "val") {
        usage_error("--seed is only valid with --split val");
    }

    nn::MLP net = nn::MLP::load(load_path);
    nn::DatasetPair pair = nn::load_dataset(dataset_name, data_dir);
    pair.train.validate();
    if (pair.has_test) {
        pair.test.validate();
    }

    nn::Dataset eval_set;
    std::string split_label;
    if (split == "all") {
        eval_set = pair.has_test ? nn::concatenate(pair.train, pair.test) : pair.train;
        split_label = "all";
    } else if (split == "train") {
        eval_set = pair.train;
        split_label = "train";
    } else if (split == "test") {
        if (!pair.has_test) {
            usage_error("dataset '" + dataset_name + "' has no predefined test split; use --split all or --split val");
        }
        eval_set = pair.test;
        split_label = "test";
    } else {
        const double val_fraction = options.has_value("val-split")
                                        ? parse_double_value(options.value("val-split"), "val-split")
                                        : 0.2;
        if (!(val_fraction > 0.0 && val_fraction < 1.0)) {
            usage_error("invalid value for --val-split: expected a fraction in (0, 1)");
        }
        const uint64_t seed = options.has_value("seed") ? parse_seed_value(options.value("seed")) : 42;
        nn::DatasetSplit split_data = nn::stratified_split(pair.train, val_fraction, seed);
        eval_set = std::move(split_data.val);
        split_label = "val";
    }

    if (net.input_dim() != eval_set.input_dim()) {
        throw std::runtime_error("model expects " + std::to_string(net.input_dim()) +
                                 " input features but dataset '" + dataset_name + "' has " +
                                 std::to_string(eval_set.input_dim()));
    }
    if (net.output_dim() != eval_set.output_dim()) {
        throw std::runtime_error("model has output dimension " + std::to_string(net.output_dim()) +
                                 " but dataset '" + dataset_name + "' expects " +
                                 std::to_string(eval_set.output_dim()));
    }
    const std::vector<std::vector<double>> targets = eval_set.targets();
    const nn::EpochMetrics metrics = net.evaluate(eval_set.X, targets);
    std::cout << "Evaluation: dataset=" << dataset_name << " split=" << split_label
              << " samples=" << metrics.total << '\n';
    std::cout << "loss=" << std::setprecision(6) << metrics.loss << '\n';
    std::cout << "accuracy=" << std::setprecision(6) << metrics.accuracy()
              << " (" << metrics.correct << "/" << metrics.total << ")\n";
    return 0;
}

int cmd_predict(int argc, char** argv) {
    const std::set<std::string> value_options = {"load", "input"};
    const ParsedOptions options = parse_options(argc, argv, 2, value_options, {});

    if (!options.has_value("load")) {
        usage_error("--load is required");
    }
    const std::string load_path = require_nonempty(options.value("load"), "load");
    const nn::MLP net = nn::MLP::load(load_path);

    std::vector<std::pair<std::string, std::string>> inputs;
    if (options.has_value("input")) {
        const std::string input = require_nonempty(options.value("input"), "input");
        inputs.emplace_back(input, "--input");
    } else {
        std::string line;
        int line_number = 0;
        while (std::getline(std::cin, line)) {
            ++line_number;
            if (trim_copy(line).empty()) {
                continue;
            }
            inputs.emplace_back(line, "stdin line " + std::to_string(line_number));
        }
        if (inputs.empty()) {
            throw std::runtime_error("no input vectors provided (use --input or pipe lines on stdin)");
        }
    }

    for (const auto& entry : inputs) {
        const std::vector<double> features = parse_feature_vector(entry.first, entry.second);
        if (static_cast<int>(features.size()) != net.input_dim()) {
            throw std::runtime_error(entry.second + ": input vector has " + std::to_string(features.size()) +
                                     " values but model expects " + std::to_string(net.input_dim()));
        }
        const std::vector<double> probabilities = net.predict_probabilities(features);
        if (net.output_type() == nn::OutputType::Sigmoid && probabilities.size() == 1) {
            const double probability = probabilities[0];
            const int predicted = probability >= 0.5 ? 1 : 0;
            std::cout << "class=" << predicted << " probability=" << std::fixed << std::setprecision(6)
                      << probability << '\n';
        } else {
            const int predicted = nn::MLP::argmax(probabilities);
            const double confidence = probabilities[static_cast<size_t>(predicted)];
            std::cout << "class=" << predicted;
            if (net.class_names().size() == probabilities.size()) {
                std::cout << " name=" << net.class_names()[static_cast<size_t>(predicted)];
            }
            std::cout << (net.output_type() == nn::OutputType::Softmax ? " confidence=" : " probability=")
                      << std::fixed << std::setprecision(6) << confidence << '\n';
        }
    }
    return 0;
}

int cmd_xor(int argc, char** argv) {
    const std::set<std::string> value_options = {
        "layers", "activation", "loss", "normalize", "epochs", "lr", "batch-size",
        "momentum", "l2", "seed", "log-every", "save"};
    const std::set<std::string> flag_options = {"quiet"};
    const ParsedOptions options = parse_options(argc, argv, 2, value_options, flag_options);
    const std::string save_path = options.has_value("save")
                                      ? require_nonempty(options.value("save"), "save")
                                      : "";

    const nn::Dataset dataset = nn::load_xor_dataset();
    const DatasetDefaults defaults = defaults_for("xor");
    const TrainingSetup setup = resolve_training_setup(options, defaults, dataset, "xor");
    const std::vector<std::vector<double>> targets = dataset.targets();

    nn::MLP net = build_network(setup, dataset, dataset.X);

    nn::EpochCallback callback;
    if (options.has_value("log-every") && !setup.quiet) {
        const int log_every = setup.log_every;
        const int total_epochs = setup.train_config.epochs;
        callback = [log_every, total_epochs](int epoch, const nn::EpochMetrics& train_metrics,
                                             const nn::EpochMetrics* val_metrics) {
            if (epoch != 1 && epoch != total_epochs && (epoch - 1) % log_every != 0) {
                return;
            }
            print_epoch_line(epoch, total_epochs, train_metrics, val_metrics, "");
        };
    }

    nn::train(net, dataset.X, targets, nullptr, nullptr, setup.train_config, callback);

    std::cout << "XOR demo: layers=" << join_ints(setup.layer_sizes)
              << " activations=" << join_activations(setup.hidden_activations)
              << " output=" << nn::output_type_name(setup.output_type)
              << " loss=" << nn::loss_type_name(setup.loss_type)
              << " lr=" << setup.train_config.learning_rate
              << " momentum=" << setup.train_config.momentum
              << " epochs=" << setup.train_config.epochs
              << " seed=" << setup.train_config.seed << '\n';
    std::cout << "input   target  output    prediction\n";
    int correct = 0;
    const double threshold = 0.5;
    for (size_t i = 0; i < dataset.X.size(); ++i) {
        const std::vector<double> probabilities = net.predict_probabilities(dataset.X[i]);
        const double probability = probabilities[0];
        const int predicted = probability >= threshold ? 1 : 0;
        const int target = dataset.labels[i];
        if (predicted == target) {
            ++correct;
        }
        std::cout << static_cast<int>(dataset.X[i][0]) << ' ' << static_cast<int>(dataset.X[i][1])
                  << "      " << target << "       " << std::fixed << std::setprecision(6) << probability
                  << "  " << predicted << '\n';
    }
    std::cout << "Accuracy: " << correct << "/" << dataset.X.size() << '\n';
    if (!save_path.empty()) {
        net.save(save_path);
        std::cout << "Saved model to " << save_path << '\n';
    }
    if (correct != static_cast<int>(dataset.X.size())) {
        throw CliError("XOR demo did not solve all 4 cases; try more epochs or a different seed", 1);
    }
    return 0;
}

int run(int argc, char** argv) {
    if (argc < 2) {
        print_global_help(std::cout);
        return 0;
    }
    const std::string command = argv[1];
    if (command == "--help" || command == "-h") {
        print_global_help(std::cout);
        return 0;
    }
    if (command == "help") {
        if (argc >= 3) {
            const std::string topic = argv[2];
            if (topic == "train" || topic == "eval" || topic == "predict" || topic == "xor") {
                print_command_help(topic, std::cout);
                return 0;
            }
            usage_error("unknown help topic '" + topic + "'");
        }
        print_global_help(std::cout);
        return 0;
    }
    if (command != "train" && command != "eval" && command != "predict" && command != "xor") {
        throw CliError("unknown command '" + command + "'", 2);
    }
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_command_help(command, std::cout);
            return 0;
        }
    }
    if (command == "train") {
        return cmd_train(argc, argv);
    }
    if (command == "eval") {
        return cmd_eval(argc, argv);
    }
    if (command == "predict") {
        return cmd_predict(argc, argv);
    }
    return cmd_xor(argc, argv);
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const CliError& error) {
        std::cerr << "error: " << error.what() << '\n';
        if (error.exit_code == 2) {
            std::cerr << "Run 'nn --help' or 'nn <command> --help' for usage.\n";
        }
        return error.exit_code;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
