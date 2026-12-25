#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace nn {

enum class Activation { Sigmoid, Tanh, Relu };
enum class OutputType { Sigmoid, Softmax };
enum class LossType { MSE, CrossEntropy };

const char* activation_name(Activation activation);
const char* output_type_name(OutputType output_type);
const char* loss_type_name(LossType loss_type);

bool parse_activation(const std::string& text, Activation& out);
bool parse_output_type(const std::string& text, OutputType& out);
bool parse_loss_type(const std::string& text, LossType& out);

struct Layer {
    int in_dim = 0;
    int out_dim = 0;
    // Hidden layers use this activation. Ignored for the output layer, whose
    // activation is determined by MLP::output_type().
    Activation activation = Activation::Sigmoid;
    // Row-major [out_dim][in_dim]: weights[neuron * in_dim + input].
    std::vector<double> weights;
    std::vector<double> biases;
};

struct EpochMetrics {
    double loss = 0.0;
    int correct = 0;
    int total = 0;

    double accuracy() const {
        return total > 0 ? static_cast<double>(correct) / static_cast<double>(total) : 0.0;
    }
};

struct TrainConfig {
    int epochs = 100;
    double learning_rate = 0.1;
    double momentum = 0.0;
    double l2 = 0.0;
    int batch_size = 1;
    uint64_t seed = 42;
    bool shuffle = true;
};

struct SampleGradients {
    double loss = 0.0;
    std::vector<std::vector<double>> weight_grads;
    std::vector<std::vector<double>> bias_grads;
};

struct TrainingHistory {
    std::vector<double> train_loss;
    std::vector<double> train_accuracy;
    std::vector<double> val_loss;
    std::vector<double> val_accuracy;
    bool has_validation = false;
    int epochs_run = 0;
};

using EpochCallback = std::function<void(int epoch, const EpochMetrics& train, const EpochMetrics* val)>;

class MLP {
public:
    MLP() = default;

    // Creates a network with `layer_sizes` = {input, hidden..., output}.
    // `hidden_activations` must have layer_sizes.size() - 2 entries.
    // Hidden layers with ReLU use He uniform initialization; all other layers
    // (including the output layer) use Xavier/Glorot uniform initialization.
    static MLP create(const std::vector<int>& layer_sizes,
                      const std::vector<Activation>& hidden_activations,
                      OutputType output_type,
                      LossType loss_type,
                      uint64_t seed);

    int input_dim() const { return input_dim_; }
    int output_dim() const;
    int num_layers() const { return static_cast<int>(layers_.size()); }
    int num_hidden_layers() const { return layers_.empty() ? 0 : static_cast<int>(layers_.size()) - 1; }

    const std::vector<Layer>& layers() const { return layers_; }
    std::vector<Layer>& layers() { return layers_; }

    OutputType output_type() const { return output_type_; }
    LossType loss_type() const { return loss_type_; }

    // Optional class labels for readable predictions. For a single-output
    // sigmoid model this must contain 2 labels; otherwise it must match the
    // output dimension. Labels must be non-empty and contain no whitespace.
    void set_class_names(const std::vector<std::string>& names);
    const std::vector<std::string>& class_names() const { return class_names_; }

    // Optional input normalization: x_norm = (x - mean) / std.
    void set_normalization(const std::vector<double>& mean, const std::vector<double>& stddev);
    void clear_normalization();
    bool has_normalization() const { return !input_mean_.empty(); }
    const std::vector<double>& input_mean() const { return input_mean_; }
    const std::vector<double>& input_std() const { return input_std_; }

    // Forward pass on a raw (unnormalized) input vector.
    std::vector<double> predict_probabilities(const std::vector<double>& input) const;
    int predict_class(const std::vector<double>& input) const;
    static int argmax(const std::vector<double>& values);

    // Loss and exact backpropagated gradients for one raw sample.
    double loss(const std::vector<double>& input, const std::vector<double>& target) const;
    SampleGradients gradient(const std::vector<double>& input, const std::vector<double>& target) const;

    // Average loss and classification accuracy over raw inputs and targets.
    EpochMetrics evaluate(const std::vector<std::vector<double>>& X,
                          const std::vector<std::vector<double>>& Y) const;

    // Versioned text serialization. Throws std::runtime_error on I/O or
    // validation failure; load() never trusts file dimensions or counts.
    void save(const std::string& path) const;
    static MLP load(const std::string& path);

private:
    struct Cache {
        std::vector<std::vector<double>> z; // pre-activations, one vector per layer
        std::vector<std::vector<double>> a; // activations, a[0] is the normalized input
    };

    std::vector<double> normalize_input(const std::vector<double>& input) const;
    void forward_normalized(const std::vector<double>& x, Cache& cache) const;
    double compute_loss(const Cache& cache, const std::vector<double>& target) const;
    double backward_accumulate(const Cache& cache,
                               const std::vector<double>& target,
                               std::vector<std::vector<double>>* weight_grads,
                               std::vector<std::vector<double>>* bias_grads) const;

    OutputType output_type_ = OutputType::Sigmoid;
    LossType loss_type_ = LossType::MSE;
    int input_dim_ = 0;
    std::vector<Layer> layers_;
    std::vector<double> input_mean_;
    std::vector<double> input_std_;
    std::vector<std::string> class_names_;
};

// Full-batch/mini-batch SGD with momentum and L2 regularization (weights only).
// Validation is evaluated every epoch when val_X/val_Y are non-null.
TrainingHistory train(MLP& net,
                      const std::vector<std::vector<double>>& train_X,
                      const std::vector<std::vector<double>>& train_Y,
                      const std::vector<std::vector<double>>* val_X,
                      const std::vector<std::vector<double>>* val_Y,
                      const TrainConfig& config,
                      const EpochCallback& on_epoch = {});

// Per-feature mean and population standard deviation over X. Columns with zero
// variance get stddev 1 so normalization is always a safe identity there.
void compute_standardization(const std::vector<std::vector<double>>& X,
                             std::vector<double>& mean,
                             std::vector<double>& stddev);

double sigmoid(double z);
double log_softmax_at(const std::vector<double>& logits, int index);

} // namespace nn
