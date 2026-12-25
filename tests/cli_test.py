#!/usr/bin/env python3
"""End-to-end CLI smoke tests for the `nn` binary."""

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

BINARY = sys.argv[1] if len(sys.argv) > 1 else "./nn"
DATA_DIR = sys.argv[2] if len(sys.argv) > 2 else "data"

BUILD_DIR = pathlib.Path("build")
BUILD_DIR.mkdir(exist_ok=True)
TMP = pathlib.Path(tempfile.mkdtemp(prefix="cli_test_", dir=str(BUILD_DIR)))

passed = 0
failed = 0
failures = []


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"[PASS] {name}")
    else:
        failed += 1
        failures.append((name, detail))
        print(f"[FAIL] {name}")
        if detail:
            print(f"       {detail}")


def run(args, input_text=None, expect=0):
    proc = subprocess.run(
        [BINARY] + [str(a) for a in args],
        input=input_text,
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
    )
    return proc


def run_check(name, args, expect=0, stdout_has=None, stdout_lacks=None,
              stderr_has=None, stderr_lacks=None, input_text=None):
    proc = run(args, input_text=input_text)
    ok = proc.returncode == expect
    detail_parts = []
    if not ok:
        detail_parts.append(f"expected exit {expect}, got {proc.returncode}")
    if stdout_has:
        for needle in stdout_has:
            if needle not in proc.stdout:
                ok = False
                detail_parts.append(f"stdout missing {needle!r}")
    if stdout_lacks:
        for needle in stdout_lacks:
            if needle in proc.stdout:
                ok = False
                detail_parts.append(f"stdout unexpectedly contains {needle!r}")
    if stderr_has:
        for needle in stderr_has:
            if needle not in proc.stderr:
                ok = False
                detail_parts.append(f"stderr missing {needle!r}")
    if stderr_lacks:
        for needle in stderr_lacks:
            if needle in proc.stderr:
                ok = False
                detail_parts.append(f"stderr unexpectedly contains {needle!r}")
    if not ok:
        detail_parts.append(f"args={args!r}")
        detail_parts.append(f"stdout={proc.stdout!r}")
        detail_parts.append(f"stderr={proc.stderr!r}")
    check(name, ok, "\n       ".join(detail_parts))
    return proc


def parse_float(pattern, text, group=1):
    match = re.search(pattern, text)
    if not match:
        return None
    try:
        return float(match.group(group))
    except ValueError:
        return None


def main():
    xor_model = TMP / "xor.nn"
    iris_model = TMP / "iris.nn"
    digits_model = TMP / "digits_small.nn"

    # ---- Help / usage / argument validation -------------------------------
    proc = run_check("global --help", ["--help"], stdout_has=["train", "eval", "predict", "xor"])
    check("global help mentions usage", "Usage:" in proc.stdout)
    run_check("no arguments prints help", [], stdout_has=["Usage:"])
    for command in ["train", "eval", "predict", "xor"]:
        proc = run_check(f"{command} --help", [command, "--help"], stdout_has=["Usage: nn"])
        check(f"{command} help has options", "--" in proc.stdout)
    run_check("nn help train", ["help", "train"], stdout_has=["--dataset", "--layers"])
    run_check("unknown command fails", ["definitely-not-a-command"], expect=2,
              stderr_has=["unknown command"])
    run_check("unknown help topic fails", ["help", "bogus"], expect=2, stderr_has=["unknown"])
    run_check("unknown option fails", ["xor", "--bogus"], expect=2, stderr_has=["unknown option"])
    run_check("missing option value fails", ["train", "--dataset"], expect=2,
              stderr_has=["requires a value"])
    run_check("missing train dataset fails", ["train", "--data-dir", DATA_DIR], expect=2,
              stderr_has=["--dataset is required"])
    run_check("invalid dataset fails", ["train", "--dataset", "mnist"], expect=2,
              stderr_has=["invalid value for --dataset"])
    run_check("invalid layers token fails", ["train", "--dataset", "iris", "--layers", "4,,3"],
              expect=2, stderr_has=["empty item"])
    run_check("invalid layer count fails", ["train", "--dataset", "iris", "--layers", "4"],
              expect=2, stderr_has=["at least two sizes"])
    run_check("wrong input size fails", ["train", "--dataset", "iris", "--layers", "5,8,3"],
              expect=2, stderr_has=["does not match input dimension"])
    run_check("wrong output size fails", ["train", "--dataset", "iris", "--layers", "4,8,2"],
              expect=2, stderr_has=["does not match expected output dimension"])
    run_check("invalid activation fails", ["xor", "--activation", "gelu"], expect=2,
              stderr_has=["invalid value for --activation"])
    run_check("activation count mismatch fails", ["train", "--dataset", "iris", "--layers", "4,8,3",
                                                  "--activation", "relu,tanh"],
              expect=2, stderr_has=["hidden layer"])
    run_check("no hidden layers with activation fails", ["train", "--dataset", "iris", "--layers", "4,3",
                                                         "--activation", "relu"],
              expect=2, stderr_has=["not applicable"])
    run_check("sigmoid output on multiclass fails", ["train", "--dataset", "iris", "--output", "sigmoid"],
              expect=2, stderr_has=["must be softmax"])
    run_check("xor output option rejected", ["xor", "--output", "softmax"], expect=2,
              stderr_has=["unknown option"])
    run_check("softmax output on binary train fails", ["train", "--dataset", "xor", "--output", "softmax"],
              expect=2, stderr_has=["must be sigmoid"])
    run_check("invalid loss fails", ["train", "--dataset", "xor", "--loss", "hinge"], expect=2,
              stderr_has=["invalid value for --loss"])
    run_check("invalid normalize fails", ["train", "--dataset", "iris", "--normalize", "minmax"],
              expect=2, stderr_has=["invalid value for --normalize"])
    run_check("negative lr fails", ["train", "--dataset", "xor", "--lr", "-0.1"], expect=2,
              stderr_has=["invalid value for --lr"])
    run_check("zero lr fails", ["train", "--dataset", "xor", "--lr", "0"], expect=2,
              stderr_has=["--lr"])
    run_check("momentum 1 fails", ["train", "--dataset", "xor", "--momentum", "1"], expect=2,
              stderr_has=["invalid value for --momentum"])
    run_check("negative l2 fails", ["train", "--dataset", "xor", "--l2", "-1"], expect=2,
              stderr_has=["invalid value for --l2"])
    run_check("zero batch fails", ["train", "--dataset", "xor", "--batch-size", "0"], expect=2,
              stderr_has=["invalid value for --batch-size"])
    run_check("zero epochs fails", ["train", "--dataset", "xor", "--epochs", "0"], expect=2,
              stderr_has=["invalid value for --epochs"])
    run_check("bad val split fails", ["train", "--dataset", "iris", "--val-split", "1.0"], expect=2,
              stderr_has=["invalid value for --val-split"])
    run_check("negative seed fails", ["train", "--dataset", "xor", "--seed", "-1"], expect=2,
              stderr_has=["invalid value for --seed"])
    run_check("missing data dir fails", ["train", "--dataset", "iris", "--data-dir", str(TMP / "no_data")],
              expect=1, stderr_has=["failed to open dataset file"])
    run_check("duplicate option fails", ["xor", "--seed", "1", "--seed", "2"], expect=2,
              stderr_has=["more than once"])

    # ---- XOR demo ---------------------------------------------------------
    for seed in [0, 7, 42, 123]:
        proc = run_check(f"xor demo solves seed {seed}", ["xor", "--seed", seed],
                         stdout_has=["Accuracy: 4/4"])
        rows = re.findall(r"^([01]) ([01])\s+([01])\s+([0-9.]+)\s+([01])$", proc.stdout, re.M)
        ok_rows = len(rows) == 4
        seen = set()
        for a, b, target, prob, pred in rows:
            x, y = int(a), int(b)
            seen.add((x, y))
            p = float(prob)
            ok_rows = ok_rows and int(target) == (x ^ y) and int(pred) == (x ^ y)
            ok_rows = ok_rows and (0.0 <= p <= 1.0)
            ok_rows = ok_rows and ((p >= 0.5) == (int(pred) == 1))
        check(f"xor truth table correct seed {seed}", ok_rows and seen == {(0, 0), (0, 1), (1, 0), (1, 1)})

    run_check("xor demo failure exits non-zero", ["xor", "--epochs", "1"], expect=1,
              stdout_has=["Accuracy:"], stderr_has=["did not solve"])
    run_check("xor demo explicit cross-entropy", ["xor", "--loss", "cross-entropy", "--epochs", "2000",
                                                  "--seed", "42"], stdout_has=["Accuracy: 4/4"])
    run_check("xor demo custom layers", ["xor", "--layers", "2,6,4,1", "--activation", "tanh,relu",
                                         "--epochs", "2000", "--lr", "0.1", "--seed", "42"],
              stdout_has=["Accuracy: 4/4"])

    run_check("xor demo save", ["xor", "--seed", "42", "--save", str(xor_model)],
              stdout_has=["4/4", "Saved model to"])
    check("xor model file exists", xor_model.exists())
    run_check("eval xor model", ["eval", "--load", str(xor_model), "--dataset", "xor", "--data-dir", DATA_DIR],
              stdout_has=["accuracy=1", "(4/4)", "samples=4"])

    for features, expected_class in [("0,0", 0), ("0,1", 1), ("1,0", 1), ("1,1", 0)]:
        proc = run_check(f"predict xor --input {features}", ["predict", "--load", str(xor_model),
                                                             "--input", features])
        match = re.search(r"^class=([01]) probability=([0-9.]+)$", proc.stdout.strip())
        ok = match is not None
        if match:
            cls = int(match.group(1))
            prob = float(match.group(2))
            ok = cls == expected_class and (prob >= 0.5) == (expected_class == 1) and 0.0 <= prob <= 1.0
        check(f"xor prediction {features} -> {expected_class}", ok, repr(proc.stdout))

    proc = run_check("predict xor whitespace-separated input", ["predict", "--load", str(xor_model),
                                                               "--input", "1 0"])
    check("whitespace input parsed", "class=1" in proc.stdout, repr(proc.stdout))

    proc = run_check("predict xor stdin", ["predict", "--load", str(xor_model)],
                     input_text="0,0\n0,1\n1,0\n1,1\n")
    classes = re.findall(r"^class=([01]) probability=[0-9.]+$", proc.stdout, re.M)
    check("xor stdin batch predictions", classes == ["0", "1", "1", "0"], repr(proc.stdout))

    run_check("predict wrong dimension fails", ["predict", "--load", str(xor_model), "--input", "1,2,3"],
              expect=1, stderr_has=["expects 2"])
    run_check("predict bad number fails", ["predict", "--load", str(xor_model), "--input", "1,abc"],
              expect=1, stderr_has=["invalid number"])
    run_check("predict empty comma field fails", ["predict", "--load", str(xor_model), "--input", "1,"],
              expect=1, stderr_has=["empty value"])
    proc = run([ "predict", "--load", str(xor_model) ], input_text="\n  \n")
    check("predict empty stdin fails", proc.returncode == 1 and "no input vectors" in proc.stderr,
          f"rc={proc.returncode} stderr={proc.stderr!r}")
    run_check("predict missing model fails", ["predict", "--load", str(TMP / "missing.nn"), "--input", "0,0"],
              expect=1, stderr_has=["failed to open model"])

    # Deterministic training via train subcommand; model matches xor demo.
    xor_train_model = TMP / "xor_train.nn"
    proc = run_check("train xor quiet", ["train", "--dataset", "xor", "--data-dir", DATA_DIR,
                                         "--layers", "2,4,1", "--activation", "sigmoid", "--output", "sigmoid",
                                         "--loss", "mse", "--normalize", "none", "--epochs", "3000",
                                         "--lr", "0.5", "--batch-size", "4", "--momentum", "0.9", "--l2", "0",
                                         "--val-split", "0", "--seed", "42", "--quiet",
                                         "--save", str(xor_train_model)],
                     stdout_lacks=["Epoch "], stdout_has=["Final train:", "Saved model to"])
    check("quiet suppresses epoch logs", "Epoch " not in proc.stdout)
    match = re.search(r"Final train: loss=([0-9.eE+-]+) accuracy=([0-9.]+) \((\d+)/(\d+)\)", proc.stdout)
    check("xor train final metrics", match is not None and match.group(3) == "4" and match.group(4) == "4"
          and float(match.group(2)) == 1.0, repr(proc.stdout))
    check("same seed produces identical model bytes", xor_train_model.read_bytes() == xor_model.read_bytes())

    xor_model_b = TMP / "xor_b.nn"
    run_check("train xor second time", ["train", "--dataset", "xor", "--data-dir", DATA_DIR,
                                        "--epochs", "3000", "--seed", "42", "--quiet",
                                        "--save", str(xor_model_b)])
    check("xor training is deterministic", xor_model_b.read_bytes() == xor_model.read_bytes())
    run_check("eval xor trained model", ["eval", "--load", str(xor_train_model), "--dataset", "xor",
                                         "--data-dir", DATA_DIR], stdout_has=["accuracy=1", "(4/4)"])
    run_check("xor train progress logs", ["train", "--dataset", "xor", "--data-dir", DATA_DIR,
                                          "--epochs", "20", "--log-every", "10"],
              stdout_has=["Epoch 1/20", "Epoch 11/20", "Epoch 20/20"])

    # ---- Iris -------------------------------------------------------------
    proc = run_check("train iris default", ["train", "--dataset", "iris", "--data-dir", DATA_DIR,
                                            "--seed", "42", "--quiet", "--save", str(iris_model)],
                     stdout_has=["Final train:", "Final validation:", "Saved model to"])
    iris_val_acc = parse_float(r"Final validation: loss=[0-9.eE+-]+ accuracy=([0-9.]+)", proc.stdout)
    check("iris validation accuracy >= 0.90", iris_val_acc is not None and iris_val_acc >= 0.90,
          f"reported={iris_val_acc} stdout={proc.stdout!r}")
    check("iris validation denominator is 30", "/30)" in proc.stdout, repr(proc.stdout))

    proc = run_check("eval iris validation split", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                                    "--data-dir", DATA_DIR, "--split", "val", "--val-split", "0.2",
                                                    "--seed", "42"],
                     stdout_has=["samples=30", "dataset=iris", "split=val"])
    eval_iris_val_acc = parse_float(r"accuracy=([0-9.]+)", proc.stdout)
    check("eval val accuracy matches training", eval_iris_val_acc is not None and iris_val_acc is not None
          and abs(eval_iris_val_acc - iris_val_acc) <= 1e-6,
          f"train={iris_val_acc} eval={eval_iris_val_acc}")

    proc = run_check("eval iris all", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                       "--data-dir", DATA_DIR, "--split", "all"],
                     stdout_has=["samples=150", "split=all"])
    iris_all_acc = parse_float(r"accuracy=([0-9.]+)", proc.stdout)
    check("eval iris all accuracy >= 0.90", iris_all_acc is not None and iris_all_acc >= 0.90,
          repr(proc.stdout))
    run_check("eval iris test split fails", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                             "--data-dir", DATA_DIR, "--split", "test"],
              expect=2, stderr_has=["no predefined test split"])
    run_check("eval val-split misuse fails", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                              "--split", "all", "--val-split", "0.2"],
              expect=2, stderr_has=["only valid with --split val"])
    run_check("eval seed misuse fails", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                         "--split", "all", "--seed", "42"],
              expect=2, stderr_has=["only valid with --split val"])
    run_check("eval bad split fails", ["eval", "--load", str(iris_model), "--dataset", "iris",
                                       "--split", "bogus"], expect=2, stderr_has=["invalid value for --split"])
    run_check("eval missing load fails", ["eval", "--dataset", "xor"], expect=2, stderr_has=["--load is required"])

    proc = run_check("predict iris", ["predict", "--load", str(iris_model),
                                      "--input", "5.1,3.5,1.4,0.2"])
    match = re.search(r"^class=(\d+) name=(\w+) confidence=([0-9.]+)$", proc.stdout.strip())
    ok = match is not None
    if match:
        cls = int(match.group(1))
        name = match.group(2)
        conf = float(match.group(3))
        ok = cls == 0 and name == "setosa" and 0.5 <= conf <= 1.0
    check("iris prediction includes class/name/confidence", ok, repr(proc.stdout))

    proc = run_check("predict iris stdin", ["predict", "--load", str(iris_model)],
                     input_text="5.1,3.5,1.4,0.2\n6.2,3.4,5.4,2.3\n")
    lines = proc.stdout.strip().splitlines()
    check("iris stdin two predictions", len(lines) == 2 and all(
        re.match(r"^class=\d+ name=(setosa|versicolor|virginica) confidence=[0-9.]+$", line)
        for line in lines), repr(proc.stdout))
    if len(lines) == 2:
        check("iris stdin predicts setosa then virginica",
              "name=setosa" in lines[0] and "name=virginica" in lines[1], repr(lines))

    run_check("iris custom deep architecture", ["train", "--dataset", "iris", "--data-dir", DATA_DIR,
                                                "--layers", "4,16,16,3", "--activation", "tanh,relu",
                                                "--epochs", "80", "--lr", "0.05", "--batch-size", "8",
                                                "--momentum", "0.9", "--l2", "0.0001", "--seed", "42",
                                                "--normalize", "standard", "--quiet",
                                                "--save", str(TMP / "iris_deep.nn")],
              stdout_has=["Final validation:", "Saved model to"])
    run_check("eval iris deep model", ["eval", "--load", str(TMP / "iris_deep.nn"), "--dataset", "iris",
                                       "--data-dir", DATA_DIR, "--split", "val", "--val-split", "0.2",
                                       "--seed", "42"], stdout_has=["samples=30"])
    run_check("eval iris model on wrong dataset fails", ["eval", "--load", str(iris_model), "--dataset", "digits",
                                                         "--data-dir", DATA_DIR],
              expect=1, stderr_has=["model expects 4 input features"])
    run_check("predict iris with xor model dimension mismatch", ["predict", "--load", str(xor_model),
                                                                 "--input", "5.1,3.5,1.4,0.2"],
              expect=1, stderr_has=["expects 2"])

    # ---- Digits -----------------------------------------------------------
    proc = run_check("train digits small epochs", ["train", "--dataset", "digits", "--data-dir", DATA_DIR,
                                                   "--epochs", "4", "--seed", "42", "--quiet",
                                                   "--save", str(digits_model)],
                     stdout_has=["Final train:", "Final test:", "Saved model to"])
    digits_test_acc = parse_float(r"Final test: loss=[0-9.eE+-]+ accuracy=([0-9.]+)", proc.stdout)
    check("digits small training accuracy sane", digits_test_acc is not None and digits_test_acc > 0.5,
          f"accuracy={digits_test_acc} stdout={proc.stdout!r}")

    proc = run_check("eval digits default test", ["eval", "--load", str(digits_model), "--dataset", "digits",
                                                  "--data-dir", DATA_DIR],
                     stdout_has=["samples=400", "split=test", "dataset=digits"])
    eval_digits_acc = parse_float(r"accuracy=([0-9.]+)", proc.stdout)
    check("eval digits matches training test accuracy", eval_digits_acc is not None and digits_test_acc is not None
          and abs(eval_digits_acc - digits_test_acc) <= 1e-6,
          f"train={digits_test_acc} eval={eval_digits_acc}")
    run_check("eval digits train split", ["eval", "--load", str(digits_model), "--dataset", "digits",
                                          "--data-dir", DATA_DIR, "--split", "train"], stdout_has=["samples=1200"])
    run_check("eval digits all split", ["eval", "--load", str(digits_model), "--dataset", "digits",
                                        "--data-dir", DATA_DIR, "--split", "all"], stdout_has=["samples=1600"])
    run_check("eval digits val split", ["eval", "--load", str(digits_model), "--dataset", "digits",
                                        "--data-dir", DATA_DIR, "--split", "val", "--val-split", "0.2",
                                        "--seed", "42"], stdout_has=["samples=240", "split=val"])

    # First row of the held-out digits test file, fed through --input.
    with open(os.path.join(DATA_DIR, "digits_test.csv")) as handle:
        header = handle.readline()
        first_row = handle.readline().strip().split(",")
    feature_text = ",".join(first_row[:64])
    first_label = int(first_row[64])
    proc = run_check("predict digits multiclass", ["predict", "--load", str(digits_model),
                                                    "--input", feature_text])
    match = re.search(r"^class=(\d+) name=(\d+) confidence=([0-9.]+)$", proc.stdout.strip())
    ok = match is not None
    if match:
        cls = int(match.group(1))
        name = match.group(2)
        conf = float(match.group(3))
        ok = cls == int(name) and 0.0 <= conf <= 1.0 and 0.1 - 1e-9 <= conf
    check("digits prediction has class/name/confidence", ok, repr(proc.stdout))

    run_check("digits train with val split and test report", ["train", "--dataset", "digits", "--data-dir", DATA_DIR,
                                                                "--epochs", "2", "--val-split", "0.2",
                                                                "--seed", "42", "--quiet"],
              stdout_has=["Final validation:", "Final test:", "960 training samples", "240 validation samples"])
    run_check("digits deterministic model", ["train", "--dataset", "digits", "--data-dir", DATA_DIR,
                                             "--epochs", "4", "--seed", "42", "--quiet",
                                             "--save", str(TMP / "digits_small_b.nn")])
    check("digits same seed identical bytes",
          (TMP / "digits_small_b.nn").read_bytes() == digits_model.read_bytes())

    # ---- Malformed model / file errors ------------------------------------
    bad_model = TMP / "bad_model.nn"
    bad_model.write_text("not a model\n")
    run_check("predict malformed model fails", ["predict", "--load", str(bad_model), "--input", "0,0"],
              expect=1, stderr_has=["bad magic"])
    run_check("eval malformed model fails", ["eval", "--load", str(bad_model), "--dataset", "xor",
                                             "--data-dir", DATA_DIR],
              expect=1, stderr_has=["bad magic"])
    run_check("save to missing directory fails", ["xor", "--seed", "42", "--epochs", "5",
                                                  "--save", str(TMP / "missing_dir" / "model.nn")],
              expect=1, stderr_has=["failed to open model file for writing"])

    print(f"\nCLI tests: {passed} passed, {failed} failed")
    if failures:
        print("\nFailures:")
        for name, detail in failures:
            print(f"  - {name}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
