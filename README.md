# xor-neural-network

A from-scratch, dependency-free feedforward neural network toolkit in C++17: a small
MLP library, a command-line trainer/evaluator/predictor, real datasets, and a test
suite. It started life as a fixed 2-2-1 network that learned XOR; this version keeps
the "implement backpropagation yourself with `std::vector<double>`" spirit while
adding arbitrary architectures, standard activations and losses, mini-batch SGD with
momentum and L2 regularization, deterministic seeding, input normalization,
save/load model serialization, and reproducible accuracy benchmarks.

No Eigen, no PyTorch, no BLAS, no external ML libraries. The only build requirements
are a C++17 compiler and `make`; `python3` is used only by the CLI smoke-test script.

## Features

- **General fully connected MLP**: any number of hidden layers and neurons via
  `--layers`, e.g. `2,8,1`, `4,16,16,3`, or `64,48,10`.
- **Activations**: `sigmoid`, `tanh`, `relu` for hidden layers (one for all hidden
  layers or a comma-separated list, one per hidden layer).
- **Outputs and losses**: single-output `sigmoid` for binary classification, `softmax`
  for multiclass classification; `mse` or `cross-entropy` loss.
- **Training**: forward pass and backpropagation written from scratch; mini-batch SGD
  with configurable learning rate, momentum, and L2 weight decay; shuffled epochs;
  deterministic `std::mt19937_64` seeded RNG and Fisher-Yates shuffling.
- **Initialization**: Xavier/Glorot uniform for sigmoid/tanh hidden layers and the
  output layer; He uniform for ReLU hidden layers; zero biases.
- **Preprocessing and reporting**: optional input standardization computed on the
  training set only and stored in the model; stratified train/validation splits for
  classification; per-epoch and final accuracy/loss reporting.
- **Datasets in-repo**: built-in XOR, canonical UCI Iris (150 rows), and stratified
  subsets of UCI Optical Recognition of Handwritten Digits (1200 train + 400 test
  rows, 64 features, 10 classes).
- **Versioned model files**: strict text format with exact floating-point round-trip,
  validation of magic/version/shapes/counts/finiteness, and clean errors on malformed
  or truncated files.
- **CLI**: `train`, `eval`, `predict` (single `--input` or stdin batch), and a
  historically relevant `xor` demo that prints the truth table.
- **Tests**: self-contained C++ unit tests (finite-difference gradient checks,
  determinism, numerical stability, serialization corruption tests, dataset loaders,
  XOR/Iris/Digits accuracy) and Python CLI smoke tests; `make test-san` runs both
  suites under AddressSanitizer + UndefinedBehaviorSanitizer.

## Repository layout

```text
.
├── Makefile
├── README.md
├── LICENSE                         MIT (code)
├── .github/workflows/ci.yml        build + test + sanitizer CI
├── data/
│   ├── iris.csv                    UCI Iris, 150 rows
│   ├── digits_train.csv            1200-row stratified train subset (UCI optdigits)
│   └── digits_test.csv             400-row stratified test subset (UCI optdigits)
├── src/
│   ├── nn.hpp / nn.cpp             MLP, activations, losses, backprop, SGD, save/load
│   ├── dataset.hpp / dataset.cpp   XOR, CSV loader, stratified split, dataset plumbing
│   └── main.cpp                    `nn` command-line interface
└── tests/
    ├── test_main.cpp               C++ unit tests + gradient checks
    └── cli_test.py                 end-to-end CLI tests
```

## Build and test

```bash
make            # builds ./nn with -std=c++17 -O2 -Wall -Wextra -Wpedantic
make test       # unit tests + CLI smoke tests
make test-san   # same suites under ASan + UBSan
make clean      # removes build/ and ./nn
```

Run `./nn --help` or `./nn <command> --help` for all options. `make test` expects to
be run from the repository root (it passes `--data-dir data` to the test binaries).
The build is warning-clean with `-Wall -Wextra -Wpedantic`.

## How it works

### Forward pass and initialization

For layer `l = 1..L` with weight matrix `W^l` (shape `out × in`, row-major) and bias
`b^l`:

```text
z^l = W^l a^{l-1} + b^l
a^l = f(z^l)                for hidden layers
a^L = sigmoid(z^L)          or softmax(z^L) for the output layer
```

Hidden activations are sigmoid, tanh, or ReLU. Before the first layer, optional
standardization maps each raw input feature `x_i` to `(x_i - mean_i) / std_i`; the
mean and population std are computed from the training split only (constant columns
get `std = 1`) and are saved with the model. Weights are initialized uniformly in
`[-limit, limit]` with `limit = sqrt(6 / (fan_in + fan_out))` for sigmoid/tanh hidden
layers and the output layer, and `limit = sqrt(6 / fan_in)` (He uniform) for ReLU
hidden layers. Biases start at zero.

### Losses

- **MSE**: `L = (1 / (2K)) * sum_k (a_k - y_k)^2`, averaged over the `K` outputs.
- **Cross-entropy with softmax**: computed from logits with log-sum-exp for stability,
  `L = sum_k y_k * (logsumexp(z) - z_k)`; for one-hot targets this is
  `logsumexp(z) - z_target`. General target weights are supported.
- **Cross-entropy with sigmoid**: stable per-output binary cross-entropy from logits,
  `L = sum_k [max(z_k, 0) - z_k y_k + log(1 + exp(-|z_k|))]`.

The numerically stable forms avoid `log(0)` and overflow when logits are large:
`sigmoid` branches on the sign of `z`, softmax subtracts the max logit, and both
cross-entropy variants avoid evaluating `exp` of large positive values.

### Backpropagation

For the output layer, let `a` be the output, `y` the target, `K` the output count,
and `g = (a - y) / K` for MSE:

| Output | Loss | `delta^L = dL/dz^L` |
|---|---|---|
| sigmoid | MSE | `g * a * (1 - a)` |
| sigmoid | cross-entropy | `a - y` |
| softmax | MSE | `a * (g - sum_j a_j g_j)` (softmax Jacobian-vector product) |
| softmax | cross-entropy | `sum_k(y_k) * a - y` (equals `a - y` for one-hot labels) |

Hidden layers propagate backwards as

```text
delta^l = (W^{l+1}^T delta^{l+1}) ⊙ f'(z^l)
dL/dW^l = delta^l (a^{l-1})^T
dL/db^l = delta^l
```

with `f'` evaluated from the cached pre-activation/activation (`a(1-a)` for sigmoid,
`1-a^2` for tanh, `z > 0` for ReLU). Gradients are accumulated over each mini-batch,
divided by the batch size, and L2 regularization (`l2 * W`, weights only) is added
before the update:

```text
v_W = momentum * v_W - lr * (grad_W + l2 * W)
W   = W + v_W
```

Each epoch shuffles the training indices with a seeded Fisher-Yates shuffle, updates
over mini-batches, then evaluates average loss and classification accuracy on the
training set and validation/test set. If a parameter becomes non-finite during
training, training stops with an error rather than writing NaNs.

### Determinism

All randomness (weight initialization, epoch shuffling, stratified validation split)
comes from seeded `std::mt19937_64` streams; uniform doubles use 53 bits from the
generator, so results do not depend on global RNG state. The same seed produces
byte-identical saved models (covered by tests). Note that `--seed` controls both the
stratified split and training, so a given seed reproduces the exact split and weights.

### Model file format (`xor-nn model v1`)

Models are saved as text with 17 significant digits (exact `double` round-trip):

```text
xor-nn model v1
input_dim 2
output_type sigmoid
loss mse
layers 2 2 4 1
hidden_activations 1 sigmoid
class_names 2 0 1
normalization none
layer 0 2 4
weights 8 <8 values>
biases 4 <4 values>
layer 1 4 1
weights 4 <4 values>
biases 1 <1 value>
end
```

When normalization is enabled, the line `normalization standard` is followed by
`norm_mean <input_dim values>` and `norm_std <input_dim values>`. `layers` lists the
number of weight layers (`L`) followed by `L + 1` layer sizes; `hidden_activations`
holds `L - 1` names; `class_names` holds 0 or the labels (2 for binary single-output
models, `output_dim` otherwise). The loader validates magic/version, token counts,
layer ordering and dimensions, parameter counts, finiteness, positive stddevs, class
name counts, the trailing `end`, and rejects extra content or truncation with a
line-numbered error. The literal `xor-nn` magic is kept in honor of the project's
origin.

## CLI usage

```text
nn <command> [options]

Commands:
  train     Train a network on xor, iris, or digits
  eval      Evaluate a saved model
  predict   Predict from a saved model (--input or stdin)
  xor       Train and print the XOR truth table demo
  help      Show help (also 'nn <command> --help')
```

Exit codes: `0` success/help, `2` usage or argument errors, `1` runtime/file/model or
training failures (messages go to stderr with an `error:` prefix).

### `train`

```text
nn train --dataset <xor|iris|digits> [options]
```

| Option | Default | Notes |
|---|---|---|
| `--dataset NAME` | required | `xor`, `iris`, or `digits` |
| `--data-dir DIR` | `data` | contains `iris.csv`, `digits_train.csv`, `digits_test.csv` |
| `--layers LIST` | `2,4,1` / `4,8,3` / `64,48,10` | must match dataset input/output dimensions |
| `--activation ACT` | `sigmoid` / `tanh` / `relu` | single name or comma list per hidden layer |
| `--output TYPE` | `sigmoid` / `softmax` | validated: binary -> sigmoid, multiclass -> softmax |
| `--loss TYPE` | `mse` / `cross-entropy` | `mse`, `cross-entropy`, `ce`, `crossentropy` accepted |
| `--normalize MODE` | `none` / `standard` | `standard` for iris/digits; stats computed on train only |
| `--epochs N` | `3000` / `200` / `40` | xor / iris / digits |
| `--lr F` | `0.5` / `0.05` / `0.05` | xor / iris / digits |
| `--batch-size N` | `4` / `8` / `32` | xor / iris / digits |
| `--momentum F` | `0.9` | in `[0, 1)` |
| `--l2 F` | `0` / `1e-4` / `1e-4` | xor / iris / digits; weights only |
| `--seed N` | `42` | init, shuffle, and stratified split |
| `--val-split F` | `0` / `0.2` / `0` | xor / iris / digits; stratified validation fraction |
| `--log-every N` | `epochs / 10` | progress interval; first and last epoch always shown |
| `--quiet` | off | suppress per-epoch lines; final metrics are still printed |
| `--save FILE` | none | write model file after training |

For `digits`, when `--val-split 0` the predefined `digits_test.csv` split is evaluated
each epoch as `test`; if `--val-split > 0` is used, a stratified validation split is
carved out of `digits_train.csv` and both validation and test metrics are reported.
For `iris` the default `--val-split 0.2` yields 120 train / 30 validation rows (10
per class). The same `--seed` and `--val-split` reproduce that validation split with
`nn eval --split val`.

Example:

```bash
./nn train --dataset iris --data-dir data --layers 4,16,16,3 --activation tanh,relu \
    --epochs 200 --lr 0.05 --batch-size 8 --momentum 0.9 --l2 1e-4 --seed 42 \
    --quiet --save iris.nn
```

### `eval`

```text
nn eval --load FILE --dataset <xor|iris|digits> [--data-dir DIR]
        [--split all|train|val|test] [--val-split F] [--seed N]
```

- Default split: `test` for `digits`, `all` otherwise.
- `all`: all rows (`train + test` for digits); `train`: the training file; `test`:
  predefined test file (digits only); `val`: stratified held-out part of the training
  file with `--val-split` (default `0.2`) and `--seed` (default `42`).
- `--val-split` and `--seed` are only accepted with `--split val`.
- Prints `loss=` and `accuracy=` plus `(correct/total)`.

```bash
./nn eval --load iris.nn --dataset iris --split val --val-split 0.2 --seed 42
```

### `predict`

```text
nn predict --load FILE [--input "x1,x2,..."]
```

With `--input`, predicts one vector; without it, reads one comma- or
whitespace-separated vector per non-blank line from stdin. Binary models output:

```text
class=1 probability=0.982366
```

Multiclass models output the index, class name when stored in the model, and softmax
confidence:

```text
class=0 name=setosa confidence=0.999617
```

Malformed numbers, empty comma fields, or wrong feature counts fail with a non-zero
exit code and a message identifying the input line.

### `xor` demo

```bash
./nn xor --seed 42
```

Trains the classic 2-4-1 sigmoid/MSE network to the XOR truth table, prints all four
rows with probabilities and predictions, reports `Accuracy: 4/4`, and exits non-zero
if all four cases are not solved. Supports the same architecture/hyperparameter flags
as `train` (`--layers`, `--activation`, `--loss`, `--epochs`, `--lr`, `--batch-size`,
`--momentum`, `--l2`, `--normalize`, `--seed`, `--log-every`, `--quiet`, `--save`).

## Datasets and provenance

All data files are checked into `data/` (about 240 KB total) and were derived from the
official UCI Machine Learning Repository downloads; no data was fabricated or
synthetically generated.

| Dataset | Files | Rows | Features | Classes | Split used by CLI |
|---|---|---|---|---|---|
| XOR | built-in | 4 | 2 binary | 2 (0/1) | all 4 for train/eval |
| Iris | `data/iris.csv` | 150 | 4 continuous | 3 | stratified `--val-split` (default 0.2) |
| Digits (8x8) | `data/digits_train.csv` | 1200 | 64 integer (0–16) | 10 (0–9) | held-out `digits_test.csv` |
| Digits (8x8) | `data/digits_test.csv` | 400 | 64 integer (0–16) | 10 (0–9) | evaluated only |

### Iris

- Source: UCI Machine Learning Repository, Iris dataset,
  <https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data>
  (dataset page: <https://archive.ics.uci.edu/dataset/53/iris>).
- Citation: R. A. Fisher, "The use of multiple measurements in taxonomic problems,"
  *Annals of Eugenics*, 7(2):179–188, 1936; UCI repository citation: D. Dua and
  C. Graff, "UCI Machine Learning Repository," University of California, Irvine,
  School of Information and Computer Sciences, 2019.
- Conversion: the 150 raw rows were copied unchanged, the label strings were shortened
  from `Iris-setosa` / `Iris-versicolor` / `Iris-virginica` to
  `setosa` / `versicolor` / `virginica`, and the header
  `sepal_length,sepal_width,petal_length,petal_width,class` was added.
- Verified invariants (enforced in unit tests): 150 rows, 50 rows per class in file
  order; feature means `(5.8433, 3.0540, 3.7587, 1.1987)` (these are the canonical
  UCI Iris values); first row `(5.1, 3.5, 1.4, 0.2)`, last row `(5.9, 3.0, 5.1, 1.8)`.
- License: UCI Machine Learning Repository datasets are distributed under
  CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>); attribution above.

### Optical Recognition of Handwritten Digits (8x8)

- Source: UCI Machine Learning Repository, "Optical Recognition of Handwritten
  Digits" (dataset page: <https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits>),
  original files `optdigits.tra` (3823 rows) and `optdigits.tes` (1797 rows) from
  <https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/>.
- Citation: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits,"
  UCI Machine Learning Repository, 1998.
- Format: each row has 64 integer pixel values in `[0, 16]` (8x8 grid, row-major)
  followed by the digit label `0..9`. Our CSVs add a header
  `p0,p1,...,p63,label`.
- Subset construction (deterministic, reproducible from the original files):
  - `digits_train.csv`: 120 rows per digit sampled from `optdigits.tra` (1200 rows
    total) using Python `random.Random(20260101)`: for each digit class in 0..9, keep
    the class pool in original order, shuffle a copy of the pool indices, take the
    first 120, then shuffle the combined 1200 selected rows once more.
  - `digits_test.csv`: 40 rows per digit sampled from `optdigits.tes` (400 rows
    total) using the same procedure with seed `20260102`.
  - The original files have 376–389 examples per digit in `optdigits.tra` and
    174–183 per digit in `optdigits.tes`, so both subsets are stratified and fit
    comfortably within each pool.
- License: CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>); attribution
  above.

## Measured results

All numbers below are actual outputs of the commands shown, with the default
architectures/hyperparameters and seed 42. Accuracy is classification accuracy; loss
is the configured loss (MSE for XOR, cross-entropy for Iris/Digits).

| Task | Layers | Hidden act. | Output / loss | Normalize | Hyperparameters | Epochs | Split | Result |
|---|---|---|---|---|---|---|---|---|
| XOR | 2,4,1 | sigmoid | sigmoid / mse | none | lr 0.5, batch 4, momentum 0.9, l2 0 | 3000 | all 4 | **4/4 (100%)**, loss 0.000172552 |
| Iris | 4,8,3 | tanh | softmax / cross-entropy | standard | lr 0.05, batch 8, momentum 0.9, l2 1e-4, val-split 0.2 | 200 | stratified val 30 | **29/30 (96.67%)**, loss 0.09956 |
| Iris | 4,8,3 | tanh | softmax / cross-entropy | standard | same model evaluated on all 150 rows | 200 | all 150 | 147/150 (98.00%), loss 0.05049 |
| Digits | 64,48,10 | relu | softmax / cross-entropy | standard | lr 0.05, batch 32, momentum 0.9, l2 1e-4 | 40 | test 400 | **376/400 (94.00%)**, loss 0.226 |

XOR probabilities at seed 42: `00 -> 0.017225`, `01 -> 0.979595`,
`10 -> 0.982366`, `11 -> 0.018879`.

Seed robustness (measured, not cherry-picked single seeds):

- XOR, seeds `0..60`: 61/61 runs reached 4/4 accuracy.
- Iris, seeds `0..19` with the default stratified 20% split: validation accuracy
  min 90.0%, mean 96.33%, max 100% (30 validation rows per seed).
- Digits test accuracy with the default architecture: seed 0 -> 94.50% (378/400),
  seed 1 -> 93.25% (373/400), seed 42 -> 94.00% (376/400).
- Same seed reproduces byte-identical model files (asserted in CLI tests).

### Reproduce

```bash
make
./nn xor --seed 42

./nn train --dataset iris --data-dir data --seed 42 --quiet --save iris.nn
./nn eval  --load iris.nn --dataset iris --split val --val-split 0.2 --seed 42
./nn eval  --load iris.nn --dataset iris --split all

./nn train --dataset digits --data-dir data --seed 42 --quiet --save digits.nn
./nn eval  --load digits.nn --dataset digits

./nn predict --load iris.nn --input "5.1,3.5,1.4,0.2"
printf "0,0\n0,1\n1,0\n1,1\n" | ./nn predict --load xor.nn   # after saving an xor model
```

## Tests

`make test` builds `nn` and `build/test_nn`, runs the C++ unit tests, then runs
`tests/cli_test.py` (115 checks). Current result: **13/13 unit test groups passed,
182,019 assertions/checks, 0 failures; 115/115 CLI checks passed**, and the same
suites pass under `make test-san` (ASan + UBSan) with no sanitizer findings.

C++ unit tests (`tests/test_main.cpp`, self-contained runner, no gtest):

- Activation/helper behavior and parsing; stable sigmoid/log-softmax at extreme inputs.
- Deterministic initialization and Xavier/He bounds; invalid architecture rejection.
- Hand-computed forward/loss/gradient case.
- Finite-difference gradient checks (central differences, `eps = 1e-6`) for every
  weight and bias across sigmoid/tanh/relu hidden activations, MSE and cross-entropy,
  sigmoid and softmax outputs, 1–2 hidden layers and no-hidden-layer networks, mixed
  activations, and with input normalization enabled.
- Numerical stability with ±1000 logits, tied large logits, and infinite softmax
  logits (no NaN/Inf).
- XOR training to 4/4 for seeds 0, 1, 7, 42 (MSE), deeper tanh + cross-entropy
  variant, deterministic weight equality across identical runs, callback/history
  checks, and invalid training configuration rejection.
- Save/load bit-exact round-trip (weights, biases, activations, normalization, class
  names, predictions, re-saved file equality) and 50+ malformed model mutations
  (bad magic/version, missing/extra/truncated lines, wrong counts/dimensions,
  non-finite values, bad normalization/class names, trailing content, huge shapes).
- Dataset loaders: XOR invariants; Iris counts/means/rows; Digits shapes/counts/range;
  concatenation; stratified split determinism and class balance; CSV malformed input
  tests and string/integer label mapping.
- Iris held-out validation accuracy >= 90% (actual 96.67% at seed 42).
- Digits held-out test accuracy >= 88% (actual 94.00% at seed 42).

CLI tests (`tests/cli_test.py`) cover `--help` for every command, usage errors and
non-zero exit codes, XOR demo truth table across seeds, `train -> save -> eval ->
predict` flows for xor/iris/digits, stdin batch prediction, class names and softmax
confidence formatting, validation-split reproduction, custom deep architectures,
deterministic model bytes, quiet/progress logging, malformed model rejection, and
missing-file errors.

A GitHub Actions workflow (`.github/workflows/ci.yml`) runs `make`, `make test`, and
`make test-san` on `ubuntu-latest` for pushes to `main` and pull requests.

## Limitations

- CPU-only, double precision, single-threaded; intended as a readable educational /
  portfolio implementation, not a large-scale training framework.
- Optimizer is mini-batch SGD with momentum and L2 only; no Adam, RMSProp, dropout,
  batch normalization, early stopping, or learning-rate schedules.
- CLI datasets are classification tasks; the library supports arbitrary output
  dimensions and soft target vectors internally, but `train` validates dataset shapes
  and restricts binary datasets to single-output sigmoid / multiclass to softmax.
- The digits files are a 1200/400 stratified subset of the 8x8 UCI digits dataset, not
  full MNIST; higher accuracy is achievable with more data/epochs or wider networks.
- Model files are human-readable text and not compressed; weights are loaded fully
  into memory.

## License

- Code and documentation in this repository: MIT License, see [LICENSE](LICENSE)
  (Copyright (c) 2026 rotr1926-boop).
- Included datasets (`data/iris.csv`, `data/digits_train.csv`, `data/digits_test.csv`):
  derived from UCI Machine Learning Repository datasets under CC BY 4.0; see the
  citations and source links in [Datasets and provenance](#datasets-and-provenance).
