"""Regression tests for the cross-framework comparison protocol."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
import compare_benchmarks as report


def inference_row(milliseconds=2.0, **overrides):
    return {
        "precision": "f32", "parity_pass": True, "cosine_sim": 1.0, "relative_l2": 0.0,
        "host_med_ms": milliseconds, "host_cv_pct": 1.0, "warmup": 1, "iters": 2,
        **overrides,
    }


def training_row(**overrides):
    return {
        "precision": "f32", "host_med_ms": 5.0, "host_cv_pct": 1.0,
        "loss0": 2.5, "loss_samples": [2.4, 2.3], "updates": 3,
        "master_dtype": "f32", "adamw_bias_correction": True, **overrides,
    }


class AccuracyTests(unittest.TestCase):
    def test_wrong_shape_scale_and_nonfinite_output(self):
        reference = np.array([[1.0, 2.0]])
        self.assertTrue(suite.inference_quality(reference, reference, "f32")["parity_pass"])
        for bad in (reference.T, 2 * reference, reference * math.inf, np.zeros_like(reference)):
            with self.subTest(output=bad):
                self.assertFalse(suite.inference_quality(bad, reference, "f32")["parity_pass"])

    def test_precision_gate(self):
        self.assertFalse(suite.check_accuracy_gate("f32", 0.9995))
        self.assertTrue(suite.check_accuracy_gate("tf32", 0.9995))
        self.assertFalse(suite.check_accuracy_gate("fp16", math.inf))

    def test_drift_hidden_by_equal_initial_and_last_loss(self):
        entries = {
            "ref": training_row(),
            "drift": training_row(loss_samples=[2.0, 2.3]),
            "skipped": training_row(updates=2),
            "incomplete": training_row(loss_samples=[2.4]),
            "nonfinite": training_row(loss_samples=[math.nan, 2.3]),
            "bad_initial": training_row(loss0=2.5002),
            "good": training_row(loss_samples=[2.39, 2.31]),
        }
        suite.gate_training(entries, "ref", 1, 2)
        accepted = {key for key, row in entries.items() if report.eligible(row, True)}
        self.assertEqual(accepted, {"ref", "good"})
        json.dumps(suite.json_safe(entries), allow_nan=False)

    def test_missing_reference_fails_closed(self):
        entries = {"marrow": training_row()}
        suite.gate_training(entries, "missing", 1, 2)
        self.assertFalse(entries["marrow"]["parity_pass"])

    def test_legacy_initial_loss_cannot_prove_updates(self):
        self.assertFalse(report.eligible({"host_med_ms": 2.0, "loss0": 1.0}, True))
        for bad in ({"master_dtype": "fp16"}, {"adamw_bias_correction": False}):
            entries = {"ref": training_row(), "bad": training_row(**bad)}
            suite.gate_training(entries, "ref", 1, 2)
            self.assertFalse(report.eligible(entries["bad"], True))

    def test_native_samples_and_skipped_updates(self):
        stdout = "LOSS0=2.5\nPREC_HITS f16=2 f32=3\nSAMPLE 1.0 0.7 2.4\nSAMPLE 1.1 0.8 2.3\nUPDATES=2\n"
        with tempfile.TemporaryDirectory() as directory, patch.object(suite.subprocess, "run") as run:
            run.return_value = Mock(returncode=0, stdout=stdout)
            row = suite.bench_marrow_train(Path("runner"), "llama", Path(directory), [], 2, 1, 2, 128.0, True)
        self.assertEqual(row["loss_samples"], [2.4, 2.3])
        self.assertEqual(row["updates"], 2)
        suite.gate_training({"ref": training_row(), "test": row}, "ref", 1, 2)
        self.assertFalse(row["parity_pass"])


class TimingTests(unittest.TestCase):
    def test_metal_orders_balance_position_and_previous_runner(self):
        import bench_metal_order as repeat
        from collections import Counter
        from itertools import permutations

        for column in zip(*repeat.ORDER, strict=True):
            self.assertCountEqual(column, repeat.RUNNERS.keys())
        transitions = Counter(pair for order in repeat.ORDER for pair in zip(order, order[1:]))
        self.assertEqual(transitions, Counter(permutations(repeat.RUNNERS, 2)))

    def test_metal_training_balances_three_or_four_runners(self):
        import bench_metal_training as training
        from collections import Counter
        from itertools import permutations

        for orders, letters, repeats in ((training.ORDER, "ABCD", 1), (training.THREE, "ABC", 2),
                                         (training.AMP_ORDERS, "AB", 3)):
            for column in zip(*orders, strict=True):
                self.assertCountEqual(column, letters * repeats)
            transitions = Counter(pair for order in orders for pair in zip(order, order[1:]))
            self.assertEqual(transitions, Counter({pair: repeats for pair in permutations(letters, 2)}))

    def test_metal_training_receipts(self):
        import bench_metal_training as training
        directory = Path(__file__).resolve().parents[1] / "results"
        inputs = None
        for group in ("metal-training", "metal-training-repeat", "metal-training-three",
                      "metal-mpp-paired", "metal-mpp-training", "metal4-training",
                      "metal4-final-training", "metal4-final-paired"):
            path = directory / f"{group}-macos.json"
            receipt = json.loads(path.read_text(encoding="utf-8"))
            three = ("metal-training-three", "metal-mpp-training", "metal4-training", "metal4-final-training")
            orders = training.THREE if group in three else training.ORDER
            runners = {key: value for key, value in training.RUNNERS.items() if key in orders[0]}
            self.assertEqual(receipt["order"], list(orders))
            self.assertEqual(receipt["runners"], runners)
            self.assertFalse(receipt["mlx_enable_tf32"])
            self.assertEqual(len(receipt["cases"]), 4)
            inputs = inputs or receipt["input_sha256"]
            self.assertEqual(inputs, receipt["input_sha256"])
            for case, results in receipt["cases"].items():
                model, precision = case.rsplit("_", 1)
                self.assertEqual(set(results), set(runners.values()))
                self.assertIn(model, inputs)
                for name, summary in results.items():
                    runs = summary["runs"]
                    self.assertEqual(len(runs), len(orders))
                    self.assertEqual(summary["median_ms"], training.median(row["host_med_ms"] for row in runs))
                    self.assertEqual(summary["noisy"], any(row["host_cv_pct"] > 10 for row in runs))
                    for row in runs:
                        self.assertEqual(precision, row["precision"])
                        if group.startswith(("metal-mpp-", "metal4-")) and model == "llama_4l" and name == "marrow":
                            self.assertEqual(row["mpp_hits"], receipt["warmup"] + receipt["iters"] + 1)
                            self.assertEqual(row["effective_precision"], precision)
                        entries = {"torch_f32": receipt["references"][model].copy(), name: row.copy()}
                        suite.gate_training(entries, "torch_f32", receipt["warmup"], receipt["iters"])
                        self.assertTrue(report.eligible(entries[name], True))
                        self.assertEqual(entries[name]["max_loss_abs_error"], row["max_loss_abs_error"])

    def test_metal_scaled_training(self):
        from bench_metal_training import AMP_ORDERS
        from statistics import median
        directory = Path(__file__).resolve().parents[1] / "results"
        run = json.loads((directory / "metal4-amp-macos.json").read_text(encoding="utf-8"))
        plain = json.loads((directory / "metal4-final-training-macos.json").read_text(encoding="utf-8"))
        self.assertEqual(run["order"], list(AMP_ORDERS))
        self.assertEqual(run["input_sha256"]["llama_4l"], plain["input_sha256"]["llama_4l"])
        case = run["cases"]["llama_4l_amp_fp16"]
        self.assertEqual(set(case), {"marrow", "pytorch_mps"})
        for name, summary in case.items():
            rows = summary["runs"]
            self.assertEqual(len(rows), len(AMP_ORDERS))
            self.assertEqual(summary["median_ms"], median(row["host_med_ms"] for row in rows))
            self.assertEqual(summary["noisy"], any(row["host_cv_pct"] > 10 for row in rows))
            for row in rows:
                self.assertEqual(row["precision"], "amp_fp16")
                self.assertEqual(row["loss_scale"], 128.0)
                self.assertTrue(row["check_inf_nan"])
                self.assertEqual(row["updates"], 40)
                if name == "marrow":
                    self.assertEqual(row["mpp_hits"], 41)
                entries = {"torch_f32": run["references"]["llama_4l"].copy(), name: row.copy()}
                suite.gate_training(entries, "torch_f32", run["warmup"], run["iters"])
                self.assertTrue(report.eligible(entries[name], True))

    def test_full_batch_resnet(self):
        directory = Path(__file__).resolve().parents[1] / "results"
        record = json.loads((directory / "phase10-gpu-train-macos.json").read_text(encoding="utf-8"))
        case = record["full_resnet_f32"]
        self.assertEqual((len(case["w"]), len(case["grad"]), len(case["buf"])), (17, 17, 10))
        self.assertLessEqual(case["loss0_diff"], 1e-4)
        self.assertLessEqual(max(case["grad"].values()), 1e-4)
        self.assertLessEqual(max(case["buf"].values()), 1e-4)
        self.assertTrue(math.isfinite(case["w_relative_l2"]))
        self.assertEqual(len(case["metal"]), 3)
        for expected, value in zip(case["torch"], case["metal"], strict=True):
            self.assertLessEqual(abs(expected - value), 1e-4)
        self.assertLessEqual(record["part_c_resnet_parity"]["max_w3_diff"], 1e-4)

    def test_metal_decoder_parity(self):
        path = Path(__file__).resolve().parents[1] / "results" / "metal-decoder-parity-macos.json"
        check = json.loads(path.read_text(encoding="utf-8"))
        for prec in ("fp16", "f32"):
            limits = check["limits"][prec]
            for name in ("bench_gqa", "mqa", "mha", "fallback"):
                case = check["cases"][name + "_" + prec]
                self.assertEqual(case["parameters"], 3 + 9 * case["shape"][0])
                self.assertEqual(len(case["torch_fp32"]), 3)
                for path in ("mpp", "graph"):
                    row = case[path]
                    self.assertTrue(row["pass"])
                    self.assertEqual(row["hits"], 4 if name != "fallback" and path == "mpp" else 0)
                    for metric in ("grad", "w"):
                        self.assertLess(row[metric + "_max_relative"], limits[metric])
                        self.assertLess(row[metric], limits[metric])
                    self.assertLess(row["loss"], limits["loss"])
                    for actual, ref in zip(row["losses"], case["torch_fp32"], strict=True):
                        self.assertLess(abs(actual - ref), limits["loss"] * max(1, abs(ref)))
        self.assertTrue(check["cases"]["bench_gqa_fp16"]["mpp"]["amp_skip"])

    def test_metal4_transformers(self):
        from decimal import Decimal
        from statistics import median
        from bench_metal_order import ORDER, RUNNERS
        root = Path(__file__).resolve().parents[1]
        directory = root / "results"
        docs = (root / "docs" / "benchmarks.md").read_text(encoding="utf-8")
        parity = json.loads((directory / "metal4-transformer-parity-macos.json").read_text(encoding="utf-8"))
        receipt = json.loads((directory / "metal4-transformer-macos.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["order"], list(ORDER))
        self.assertEqual(receipt["runners"], RUNNERS)
        self.assertFalse(receipt["mlx_enable_tf32"])
        self.assertEqual((receipt["warmup"], receipt["iters"]), (10, 30))
        self.assertEqual(len(receipt["cases"]), 4)
        for model, label in (("llama_85m_prefill", "Llama prefill"), ("bge_small_en_v1_5", "BGE inference")):
            for precision in ("f32", "fp16"):
                case = receipt["cases"][f"{model}_{precision}"]
                prefix = f"| {label} | {precision.upper()} |"
                line = next(line for line in docs.splitlines() if line.startswith(prefix))
                times = [Decimal(value.strip()) for value in line[len(prefix):].strip("|").split("|")]
                self.assertEqual(set(case), set(RUNNERS.values()))
                for name, value in zip(RUNNERS.values(), times, strict=True):
                    runs = case[name]["runs"]
                    self.assertEqual(len(runs), len(ORDER))
                    for row in runs:
                        self.assertEqual(precision, row["precision"])
                        measured = {"warmup": receipt["warmup"], "iters": receipt["iters"], **row}
                        self.assertEqual((measured["warmup"], measured["iters"]), (10, 30))
                        self.assertEqual(report.exclusion(measured, False), "")
                    self.assertEqual(case[name]["noisy"], any(row["host_cv_pct"] > 10 for row in runs))
                    self.assertEqual(case[name]["median_ms"], median(row["host_med_ms"] for row in runs))
                    self.assertEqual(value, median(Decimal(str(row["host_med_ms"])) for row in runs))
                probes = [parity[f"{model}_{pattern}_{precision}"] for pattern in ("reverse", "constant")]
                for row in probes + case["marrow_metal_graph"]["runs"]:
                    self.assertTrue(row["parity_pass"])
                    self.assertEqual(row["mpp_encoder"], model.startswith("bge"))
                    self.assertEqual(row["mpp_prefill"], model.startswith("llama"))

    def check_repeat(self, filename, order, runners, sampling=(10, 30)):
        from collections import Counter
        from itertools import permutations
        from statistics import median

        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "results" / filename).read_text(encoding="utf-8"))
        self.assertEqual(data["order"], list(order))
        self.assertEqual(data["runners"], runners)
        self.assertEqual((data["warmup"], data["iters"]), sampling)
        repeat = len(order) // len(runners)
        for column in zip(*order, strict=True):
            self.assertCountEqual(column, list(runners) * repeat)
        pairs = Counter(pair for row in order for pair in zip(row, row[1:]))
        self.assertEqual(pairs, Counter({pair: repeat for pair in permutations(runners, 2)}))
        for case in data["cases"].values():
            self.assertEqual(set(case), set(runners.values()))
            for entry in case.values():
                runs = entry["runs"]
                self.assertEqual(len(runs), len(order))
                self.assertEqual(entry["noisy"], any(row["host_cv_pct"] > 10 for row in runs))
                self.assertEqual(entry["median_ms"], median(row["host_med_ms"] for row in runs))
                for row in runs:
                    self.assertEqual((row["warmup"], row["iters"]), sampling)
                    self.assertEqual(report.exclusion(row, False), "")
        return data["cases"]

    def check_reported_medians(self, section, prefix, case, names):
        from decimal import Decimal
        from statistics import median

        path = Path(__file__).resolve().parents[1] / "docs" / "benchmarks.md"
        markdown = path.read_text(encoding="utf-8").split(section, 1)[1]
        row = next(line for line in markdown.splitlines() if line.startswith(prefix))
        cells = row[len(prefix):].strip("|").split("|")
        for name, value in zip(names, cells, strict=True):
            timings = case[name]["runs"]
            self.assertEqual(Decimal(value.strip()), median(Decimal(str(r["host_med_ms"])) for r in timings))

    def test_metal_extended(self):
        from bench_metal_order import SIX, EXTENDED, PAIR, PAIRED_ORDERS

        results = self.check_repeat("metal4-extended-macos.json", SIX, EXTENDED)
        self.assertEqual(len(results), 4)
        for model, label in (("bge_small_en_v1_5", "BGE"), ("llama_85m_prefill", "Llama prefill")):
            for precision in ("f32", "fp16"):
                case = results[f"{model}_{precision}"]
                prefix = f"| {label} | {precision.upper()} |"
                self.check_reported_medians("### Six runtimes", prefix, case, EXTENDED.values())
                for entry in case.values():
                    self.assertTrue(all(r["precision"] == precision for r in entry["runs"]))
                for row in case["marrow_metal_graph"]["runs"]:
                    self.assertEqual(row["mpp_encoder"], model.startswith("bge"))
                    self.assertEqual(row["mpp_prefill"], model.startswith("llama"))
                for row in case["ort_coreml"]["runs"]:
                    expected = ({"CoreMLExecutionProvider": 1} if model.startswith("bge") else
                                {"CoreMLExecutionProvider": 13, "CPUExecutionProvider": 24})
                    self.assertEqual(row["provider_node_counts"], expected)
        pair = self.check_repeat("metal4-prefill-pair-macos.json", PAIRED_ORDERS, PAIR)
        self.assertEqual(list(pair), ["llama_85m_prefill_f32"])
        for entry in pair["llama_85m_prefill_f32"].values():
            self.assertTrue(all(row["precision"] == "f32" for row in entry["runs"]))

    def test_cuda_rotary_measurements(self):
        from statistics import median
        from bench_cuda_transformers import CONV_ORDERS, CONV_RUNNERS

        directory = Path(__file__).resolve().parents[1] / "results"

        def read(name):
            return json.loads((directory / name).read_text(encoding="utf-8"))

        model = "llama_85m_prefill"
        previous = read("cuda-strided-f32-pc.json")
        first = read("cuda-rotary-f32-pc.json")
        other = read("cuda-rotary-tf32-pc.json")
        self.assertEqual(first["binary_sha256"]["previous"], previous["binary_sha256"]["current"])
        self.assertEqual(first["model_sha256"][model], previous["model_sha256"][model])
        for key in ("inputs", "model_sha256", "binary_sha256", "torch", "ort", "cuda_device", "triton_windows"):
            self.assertEqual(first[key], other[key])
        for precision in ("f32", "tf32"):
            filename = f"cuda-rotary-{precision}-pc.json"
            data = read(filename)
            self.assertEqual(data["precision"], precision)
            self.assertEqual(data["startup_order"], ["AD", "DA", "DA", "AD"])
            for entry in data["process_including_capture_and_one_replay"][model].values():
                self.assertEqual(len(entry["runs_ms"]), 4)
                self.assertEqual(entry["median_ms"], median(entry["runs_ms"]))
            case = self.check_repeat(filename, CONV_ORDERS, CONV_RUNNERS)[model]
            self.check_reported_medians("### Rotary head layout", f"| {precision.upper()} |",
                                        case, CONV_RUNNERS.values())
            for key, name in CONV_RUNNERS.items():
                tier = {"E": "compiled", "F": "eager"}.get(key, "static_graph")
                for row in case[name]["runs"]:
                    self.assertEqual((row["precision"], row["tier"]), (precision, tier))
                    if key in "AD":
                        self.assertTrue(row["used_static_graph"] and row["rotary"])
                        self.assertEqual(row["total_weight_half_bytes"], 0)
                        self.assertEqual(row["rotary_heads"], key == "A")
                    if key == "C":
                        self.assertIn("CUDAExecutionProvider", row["active_providers"])
        parity = read("cuda-rotary-parity-pc.json")
        self.assertEqual(len(parity), 12)
        for name, row in parity.items():
            self.assertTrue(row["parity_pass"])
            self.assertEqual(row["rotary_heads"], name.startswith("llama") and not name.endswith("fp16"))

    def test_explicit_cuda_control(self):
        folder = Path(__file__).resolve().parents[1] / "results"
        paired = json.loads((folder / "cuda-pair-tf32-pc.json").read_text(encoding="utf-8"))
        steady = json.loads((folder / "cuda-steady-tf32-pc.json").read_text(encoding="utf-8"))
        for field in ("binary_sha256", "cuda_device", "precision"):
            self.assertEqual(paired[field], steady[field])
        for field in ("inputs", "model_sha256"):
            self.assertEqual(paired[field]["llama_85m_prefill"], steady[field]["llama_85m_prefill"])
        result, = report.balanced_comparisons(paired)
        self.assertEqual(result[4], "previous_cuda_graph")
        self.assertEqual(result[7], "noisy")
        for row in report.balanced_comparisons(steady):
            self.assertNotEqual(row[4], "previous_cuda_graph")

    def test_paired_trace(self):
        from statistics import stdev

        with patch.dict("os.environ", MARROW_BENCH_TRACE="1"):
            row = suite.summarize_times([1, 1, 4], [0.9, 0.9, 3.9])
            trace = row["timing_trace"]
            self.assertEqual(trace["host_ms"], [1, 1, 4])
            self.assertEqual(trace["device_ms"], [0.9, 0.9, 3.9])
            self.assertAlmostEqual(trace["host_minus_device_std_ms"], 0)
            self.assertAlmostEqual(row["host_cv_pct"], stdev([1, 1, 4]) * 50)
            self.assertNotIn("device_ms", suite.summarize_times([1, 2])["timing_trace"])

    def test_noise_analysis(self):
        from analyze_timing_noise import summarize_trace

        trace = {"host_ms": [1.0] * 360, "device_ms": [0.5] * 360}
        self.assertEqual(summarize_trace(trace), {"window_mean_cv_pct": 0.0})
        trace["device_ms"] = [0.5 + 0.1 * math.sin(2 * math.pi * i / 8) for i in range(360)]
        self.assertEqual(summarize_trace(trace)["peak_hz"], 125)
        trace["host_ms"][0] = 100
        self.assertGreater(summarize_trace(trace)["window_mean_cv_pct"], 10)
        trace["host_ms"].pop()
        with self.assertRaises(ValueError):
            summarize_trace(trace)

    def test_steady_inference(self):
        from statistics import mean, stdev
        from bench_cuda_transformers import ORDER, RUNNERS, PREFILL_PAIR, PREFILL_PAIR_ORDERS
        from bench_metal_order import SIX, EXTENDED, PAIRED_ORDERS, PAIR

        files = [(f"cuda-steady-{mode}-pc.json", ORDER, RUNNERS) for mode in ("tf32", "f32", "fp16")]
        files.append(("cuda-pair-tf32-pc.json", PREFILL_PAIR_ORDERS, PREFILL_PAIR))
        files.extend([("metal-steady-encoder-macos.json", SIX, EXTENDED),
                      ("metal-steady-open-encoder-macos.json", SIX, EXTENDED),
                      ("metal-steady-paired-encoder-macos.json", PAIRED_ORDERS, PAIR),
                      ("metal-steady-prefill-macos.json", PAIRED_ORDERS, PAIR)])
        from analyze_timing_noise import describe

        folder = Path(__file__).resolve().parents[1] / "results"
        report_data = json.loads((folder / "inference-jitter.json").read_text(encoding="utf-8"))
        self.assertEqual(set(report_data), {item[0] for item in files})
        for filename, order, runners in files:
            cases = self.check_repeat(filename, order, runners, (240, 360))
            for model, case in cases.items():
                if filename.startswith("cuda-steady"):
                    label = "BGE" if model.startswith("bge") else "Llama"
                    mode = filename.split("-")[2].upper()
                    self.check_reported_medians("### Steady replay", f"| {label} | {mode} |", case, runners.values())
                for key, name in runners.items():
                    entry = case[name]
                    medians = [row["host_med_ms"] for row in entry["runs"]]
                    recorded = report_data[filename][model][name]
                    calculated = describe(entry)
                    for actual, expected in zip(calculated.get("traces", []), recorded.get("traces", []), strict=True):
                        self.assertEqual(set(actual), set(expected))
                        for metric in expected:
                            self.assertAlmostEqual(actual[metric], expected[metric])
                    self.assertEqual(calculated["request_cv_pct"], recorded["request_cv_pct"])
                    self.assertAlmostEqual(calculated["launch_median_cv_pct"], recorded["launch_median_cv_pct"])
                    self.assertAlmostEqual(entry["launch_median_cv_pct"], 100 * stdev(medians) / mean(medians))
                    if name in ("previous_cuda_graph", "candle_metal"):
                        continue
                    for row in entry["runs"]:
                        trace = row["timing_trace"]
                        host = trace["host_ms"]
                        self.assertEqual(len(host), 360)
                        self.assertAlmostEqual(100 * stdev(host) / mean(host), row["host_cv_pct"], delta=0.00011)
                        if filename.startswith("cuda") and key in ("A", "B"):
                            device = trace["device_ms"]
                            self.assertEqual(len(device), len(host))
                            self.assertAlmostEqual(100 * stdev(device) / mean(device), trace["device_cv_pct"])
                            self.assertAlmostEqual(stdev(a - b for a, b in zip(host, device)),
                                                   trace["host_minus_device_std_ms"])

    def test_long_cuda_runs(self):
        from bench_cuda_transformers import ORDER, RUNNERS

        root = Path(__file__).resolve().parents[1] / "results"
        original = json.loads((root / "cuda-rotary-f32-pc.json").read_text(encoding="utf-8"))
        first = None
        for series, precision in (("long", "f32"), ("long", "tf32"), ("long", "fp16"), ("confirm", "f32")):
            filename = f"cuda-repeat-{series}-{precision}-pc.json"
            cases = self.check_repeat(filename, ORDER, RUNNERS, (40, 180))
            data = json.loads((root / filename).read_text(encoding="utf-8"))
            first = first or data
            self.assertEqual(data["precision"], precision)
            self.assertEqual(data["binary_sha256"]["previous"], original["binary_sha256"]["current"])
            for field in ("inputs", "cuda_device", "torch", "ort"):
                self.assertEqual(first[field], data[field])
            if series == "long":
                self.assertEqual(first["binary_sha256"], data["binary_sha256"])
            for model, label in (("bge_small_en_v1_5", "BGE"), ("llama_85m_prefill", "Llama")):
                case = cases[model]
                for key in (".pt2", ".safetensors", "_ref_out.npy"):
                    self.assertEqual(first["model_sha256"][model][key], data["model_sha256"][model][key])
                prefix = f"| {label} | {precision.upper()} | {series} |"
                self.check_reported_medians("### Long CUDA runs", prefix, case, RUNNERS.values())
                for row in case[RUNNERS["A"]]["runs"]:
                    self.assertEqual(row["warp_value"], label == "BGE" and precision == "f32")
                    shared = 0 if precision == "fp16" else row["packed_weight_bytes"]
                    self.assertGreater(row["packed_weight_bytes"], 0)
                    self.assertEqual(row["shared_weight_bytes"], shared)

    def test_cuda_device_allocation_trace(self):
        self.check_trace("cuda-weight-memory-pc.json", "cuda-repeat-confirm-f32-pc.json")
        self.check_trace("cuda-tf32-memory-pc.json", "cuda-steady-tf32-pc.json")

    def check_trace(self, memory_file, run_file):
        from itertools import accumulate

        folder = Path(__file__).resolve().parents[1] / "results"
        trace = json.loads((folder / memory_file).read_text(encoding="utf-8"))
        run = json.loads((folder / run_file).read_text(encoding="utf-8"))
        model = trace["model"]
        self.assertEqual(trace["input_sha256"], run["inputs"][model])
        self.assertEqual(trace["model_sha256"], run["model_sha256"][model][".pt2"])
        self.assertEqual(trace["device"], run["cuda_device"])
        self.assertEqual(trace["precision"], run["precision"])
        for name in ("previous", "current"):
            entry = trace[name]
            self.assertEqual(entry["binary_sha256"], run["binary_sha256"][name])
            deltas = entry["device_byte_deltas"]
            live = list(accumulate(deltas))
            self.assertEqual(min(live), 0)
            self.assertEqual(live[-1], 0)
            self.assertEqual(max(live), entry["peak_bytes"])
            self.assertEqual(entry["allocations"], sum(size > 0 for size in deltas))
            self.assertCountEqual([size for size in deltas if size > 0], [-size for size in deltas if size < 0])
        self.assertEqual(trace["previous"]["peak_bytes"] - trace["current"]["peak_bytes"], trace["saved_bytes"])
        for row in run["cases"][model]["marrow_cuda_graph"]["runs"]:
            self.assertEqual(trace["saved_bytes"], row["shared_weight_bytes"])

    def test_long_metal_runs(self):
        from bench_metal_order import SIX, EXTENDED, PAIRED_ORDERS, PAIR

        for name, order, runners in (("encoder", SIX, EXTENDED), ("prefill", PAIRED_ORDERS, PAIR)):
            cases = self.check_repeat(f"metal-long-{name}-macos.json", order, runners, (40, 180))
            case, = cases.values()
            self.check_reported_medians("### Long Metal runs", f"| {name} |", case, runners.values())

    def test_cuda_strided_measurements(self):
        from statistics import median
        from bench_cuda_transformers import ORDER, RUNNERS

        root = Path(__file__).resolve().parents[1]

        def read(stem):
            return json.loads((root / "results" / f"{stem}-pc.json").read_text(encoding="utf-8"))

        previous = read("cuda-prefill")
        plain = read("cuda-strided-f32")
        tf32 = read("cuda-strided-tf32")
        for key in ("inputs", "model_sha256", "binary_sha256", "torch", "ort", "cuda_device"):
            self.assertEqual(plain[key], tf32[key])
        self.assertEqual(plain["binary_sha256"]["previous"], previous["binary_sha256"]["current"])
        self.assertEqual(plain["model_sha256"]["llama_85m_prefill"][".pt2"], previous["pt2"])
        for precision, data in (("f32", plain), ("tf32", tf32)):
            filename = f"cuda-strided-{precision}-pc.json"
            cases = self.check_repeat(filename, ORDER, RUNNERS)
            self.assertEqual(data["precision"], precision)
            self.assertEqual(len(cases), 2)
            for model, label in (("bge_small_en_v1_5", "BGE"), ("llama_85m_prefill", "Llama prefill")):
                self.assertEqual(set(data["model_sha256"][model]), {".pt2", ".safetensors", "_f32.onnx", "_ref_out.npy"})
                self.assertEqual(data["startup_order"], ["AD", "DA", "DA", "AD"])
                for entry in data["process_including_capture_and_one_replay"][model].values():
                    self.assertEqual(len(entry["runs_ms"]), 4)
                    self.assertEqual(entry["median_ms"], median(entry["runs_ms"]))
                case = cases[model]
                self.check_reported_medians("### Strided projections", f"| {label} | {precision.upper()} |",
                                            case, RUNNERS.values())
                for entry in case.values():
                    for row in entry["runs"]:
                        self.assertEqual((row["precision"], row["tier"]), (precision, "static_graph"))
                for row in case["ort_cuda_graph"]["runs"]:
                    self.assertIn("CUDAExecutionProvider", row["active_providers"])
                for row in case["marrow_cuda_graph"]["runs"]:
                    self.assertTrue(row["used_static_graph"])
                    self.assertEqual(row["strided_sdpa"], label == "BGE")
                    self.assertEqual(row["total_weight_half_bytes"], 0)
                    self.assertFalse(row["short_sdpa"] or row["packed_gate"])
        parity = read("cuda-strided-parity")
        self.assertEqual(len(parity), 12)
        for name, row in parity.items():
            self.assertTrue(row["parity_pass"])
            self.assertEqual(row["strided_sdpa"], name.startswith("bge") and not name.endswith("fp16"))

    def test_cuda_compiler_and_convolution_receipts(self):
        from statistics import median
        from bench_cuda_transformers import CONV_ORDERS, CONV_RUNNERS

        root = Path(__file__).resolve().parents[1]

        def read(filename):
            return json.loads((root / "results" / filename).read_text(encoding="utf-8"))

        baseline = read("cuda-encoder-repeat-pc.json")
        for filename, model, section, label, flags in (
            ("cuda-conv-pc.json", "resnet18_224", "### CUDA convolution", "ResNet18",
             ("half_columns", "conv_relu", "conv_residual_relu")),
            ("cuda-prefill-pc.json", "llama_85m_prefill", "### Packed decoder projections", "Llama prefill",
             ("packed_gate", "packed_rotary", "grouped_sdpa")),
        ):
            data = read(filename)
            self.assertEqual(data["binary_sha256"]["previous"], baseline["binary_sha256"]["current"])
            self.assertEqual(data["startup_order"], ["AD", "DA", "DA", "AD"])
            for key in ("cuda_device", "torch", "ort"):
                self.assertEqual(data[key], baseline[key])
            self.assertEqual(len(data["pt2"]), 64)
            cases = self.check_repeat(filename, CONV_ORDERS, CONV_RUNNERS)
            self.assertEqual(list(cases), [model])
            rows = cases[model]
            self.check_reported_medians(section, f"| {label} |", rows, CONV_RUNNERS.values())
            for entry in data["process_including_capture_and_one_replay"][model].values():
                self.assertEqual(len(entry["runs_ms"]), 4)
                self.assertEqual(entry["median_ms"], median(entry["runs_ms"]))
                self.assertTrue(all(math.isfinite(t) and t > 0 for t in entry["runs_ms"]))
            for key, name in CONV_RUNNERS.items():
                tier = {"E": "compiled", "F": "eager"}.get(key, "static_graph")
                for row in rows[name]["runs"]:
                    self.assertEqual((row["precision"], row["tier"]), ("fp16", tier))
                    if key in "AD":
                        self.assertTrue(row["used_static_graph"])
                    if key == "A":
                        self.assertTrue(all(row[flag] for flag in flags))
                    if key == "C":
                        self.assertIn("CUDAExecutionProvider", row["active_providers"])
            baseline = data

        parity = read("cuda-gates-parity-pc.json")
        self.assertEqual(len(parity), 12)
        for name, row in parity.items():
            expected = name.startswith("llama") and name.endswith("fp16")
            self.assertEqual(row["packed_gate"], expected)
            self.assertEqual(row["packed_rotary"], expected)
            self.assertTrue(row["parity_pass"])

        for filename, heading in (
            ("cuda-compile-optimized-pc.json", "### CUDA convolution"),
            ("cuda-compile-strided-pc.json", "### Compiler repeat after"),
        ):
            self.check_compiler_sweep(root, read(filename), heading)

    def check_compiler_sweep(self, root, data, heading):
        from bench_cuda_transformers import CONV_RUNNERS

        self.assertEqual((data["warmup"], data["iters"]), (10, 30))
        sweep = data["track1_inference"]
        section = (root / "docs" / "benchmarks.md").read_text(encoding="utf-8").split(heading, 1)[1]
        models = {"bge_small_en_v1_5": "BGE", "llama_85m_prefill": "Llama prefill", "resnet18_224": "ResNet18"}
        self.assertEqual(set(sweep), set(models))
        for model, label in models.items():
            self.assertEqual(len(sweep[model]), 9)
            for precision in ("f32", "tf32", "fp16"):
                prefix = f"| {label} | {precision.upper()} |"
                line = next(line for line in section.splitlines() if line.startswith(prefix))
                cells = line[len(prefix):].strip("|").split("|")
                for key, value in zip("ABE", cells, strict=True):
                    row = sweep[model][f"{CONV_RUNNERS[key]}_{precision}"]
                    self.assertEqual(report.exclusion(row, False), "")
                    self.assertEqual(row["precision"], precision)
                    self.assertEqual(float(value.strip()), row["host_med_ms"])
                    if key == "A":
                        self.assertTrue(row["used_static_graph"])
                        if "strided_sdpa" in row:
                            self.assertEqual(row["strided_sdpa"], label == "BGE" and precision != "fp16")
                            self.assertEqual(row["packed_rotary"], label == "Llama prefill" and precision == "fp16")

    def test_packed_encoder_measurements(self):
        from statistics import median
        from bench_cuda_transformers import ORDER, RUNNERS
        from bench_metal_order import ENCODER, ENCODER_ORDERS, EXTENDED, SIX

        directory = Path(__file__).resolve().parents[1] / "results"

        def read(filename):
            return json.loads((directory / filename).read_text(encoding="utf-8"))

        previous = read("cuda-transformers-repeat-pc.json")
        first = read("cuda-encoder-lazy-pc.json")
        repeat = read("cuda-encoder-repeat-pc.json")
        for field in ("binary_sha256", "inputs", "torch", "ort", "cuda_device"):
            self.assertEqual(first[field], repeat[field])
        for filename in ("cuda-encoder-pc.json", "cuda-encoder-lazy-pc.json", "cuda-encoder-repeat-pc.json"):
            cases = self.check_repeat(filename, ORDER, RUNNERS)
            data = read(filename)
            self.assertEqual(data["binary_sha256"]["previous"], previous["binary_sha256"]["current"])
            self.assertEqual(data["inputs"], previous["inputs"])
            self.assertEqual(data["startup_order"], ["AD", "DA", "DA", "AD"])
            for model, label in (("bge_small_en_v1_5", "BGE"), ("llama_85m_prefill", "Llama prefill")):
                rows = cases[model]
                if filename == "cuda-encoder-lazy-pc.json":
                    self.check_reported_medians("### Packed encoder", f"| {label} |", rows, RUNNERS.values())
                if filename == "cuda-encoder-repeat-pc.json":
                    self.check_reported_medians("### Same binaries", f"| {label} |", rows, RUNNERS.values())
                for entry in data["process_including_capture_and_one_replay"][model].values():
                    self.assertEqual(len(entry["runs_ms"]), 4)
                    self.assertEqual(entry["median_ms"], median(entry["runs_ms"]))
                    self.assertTrue(all(math.isfinite(t) and t > 0 for t in entry["runs_ms"]))
                for entry in rows.values():
                    self.assertTrue(all(r["tier"] == "static_graph" and r["precision"] == "fp16"
                                        for r in entry["runs"]))
                for row in rows["ort_cuda_graph"]["runs"]:
                    self.assertIn("CUDAExecutionProvider", row["active_providers"])
                for row in rows["marrow_cuda_graph"]["runs"]:
                    self.assertTrue(row["used_static_graph"])
                    self.assertEqual(row["packed_sdpa"], label == "BGE")
                    self.assertEqual(row["grouped_sdpa"], label != "BGE")
                    self.assertEqual(row["packed_weight_bytes"] > 0, label == "BGE")
                    if filename != "cuda-encoder-pc.json":
                        self.assertGreater(row["total_weight_half_bytes"], row["packed_weight_bytes"])

        initial = self.check_repeat("metal-encoder-macos.json", ENCODER_ORDERS, ENCODER)
        final = self.check_repeat("metal-encoder-six-macos.json", SIX, EXTENDED)
        key = "bge_small_en_v1_5_fp16"
        for tag in ("input", "pt2"):
            self.assertEqual(read("metal-encoder-macos.json")["sha256"][tag],
                             read("metal-encoder-six-macos.json")["sha256"][tag])
        self.check_reported_medians("### Tiled encoder", "| BGE | FP16 |", final[key], EXTENDED.values())
        for measurement in (initial, final):
            for row in measurement[key]["marrow_metal_graph"]["runs"]:
                self.assertTrue(row["mpp_encoder"] and row["used_static_graph"])
            for row in measurement[key]["ort_coreml"]["runs"]:
                self.assertEqual(row["provider_node_counts"], {"CoreMLExecutionProvider": 1})
        for suffix, modes in (("cuda-encoder-parity-pc", 3), ("metal-encoder-parity-macos", 2),
                              ("metal-encoder-tiled-parity-macos", 2)):
            parity = read(f"{suffix}.json")
            self.assertEqual(len(parity), 4 * modes)
            for name, row in parity.items():
                self.assertTrue(row["parity_pass"])
                if modes == 3:
                    self.assertEqual(row["packed_sdpa"], name.startswith("bge") and name.endswith("fp16"))
                else:
                    self.assertEqual(row["mpp_encoder"], name.startswith("bge"))
                    self.assertEqual(row["mpp_prefill"], name.startswith("llama"))

    def test_prefill_comparison(self):
        from bench_metal_order import PREFILL, PREFILL_ORDERS

        directory = Path(__file__).resolve().parents[1] / "results"
        filename = "metal-fused-prefill-macos.json"
        cases = self.check_repeat(filename, PREFILL_ORDERS, PREFILL)
        data = json.loads((directory / filename).read_text(encoding="utf-8"))
        self.assertNotEqual(data["sha256"]["previous"], data["sha256"]["current"])
        self.assertEqual(set(cases), {"llama_85m_prefill_f32", "llama_85m_prefill_fp16"})
        source = directory / "metal-fused-prefill-parity-macos.json"
        parity = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(len(parity), 8)
        for name, row in parity.items():
            self.assertTrue(row["parity_pass"])
            self.assertEqual(row["mpp_prefill"], name.startswith("llama"))
            self.assertEqual(row["mpp_encoder"], name.startswith("bge"))
        for precision in ("f32", "fp16"):
            case = cases[f"llama_85m_prefill_{precision}"]
            self.check_reported_medians("### Causal prefill", f"| {precision.upper()} |", case, PREFILL.values())
            for entry in case.values():
                self.assertTrue(all(row["precision"] == precision for row in entry["runs"]))
            for name in ("marrow_metal_graph", "previous_metal_graph"):
                for row in case[name]["runs"]:
                    self.assertTrue(row["mpp_prefill"] and row["used_static_graph"])

    def test_cuda_transformer_receipts(self):
        from bench_cuda_transformers import ORDER, RUNNERS

        previous = self.check_repeat("cuda-transformers-pc.json", ORDER, RUNNERS)
        results = self.check_repeat("cuda-transformers-fused-pc.json", ORDER, RUNNERS)
        repeated = self.check_repeat("cuda-transformers-repeat-pc.json", ORDER, RUNNERS)
        self.assertEqual(previous.keys(), results.keys())
        self.assertEqual(repeated.keys(), results.keys())
        directory = Path(__file__).resolve().parents[1] / "results"
        early = json.loads((directory / "cuda-transformers-pc.json").read_text(encoding="utf-8"))
        final = json.loads((directory / "cuda-transformers-fused-pc.json").read_text(encoding="utf-8"))
        rerun = json.loads((directory / "cuda-transformers-repeat-pc.json").read_text(encoding="utf-8"))
        for key in ("inputs", "torch", "ort", "cuda_device"):
            self.assertEqual(early[key], final[key])
            self.assertEqual(rerun[key], final[key])
        self.assertEqual(rerun["binary_sha256"], final["binary_sha256"])
        self.assertEqual(early["binary_sha256"]["previous"], final["binary_sha256"]["previous"])
        path = directory / "cuda-transformer-fused-parity-pc.json"
        parity = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(parity), 12)
        self.assertEqual(len(results), 2)
        for model, label in (("bge_small_en_v1_5", "BGE"), ("llama_85m_prefill", "Llama prefill")):
            case = results[model]
            self.check_reported_medians("## RTX 3060 Transformer", f"| {label} |", case, RUNNERS.values())
            self.check_reported_medians("### CUDA library isolation", f"| {label} |", repeated[model], RUNNERS.values())
            for measurement in (case, repeated[model], previous[model]):
                for entry in measurement.values():
                    for row in entry["runs"]:
                        self.assertEqual(row["precision"], "fp16")
                        self.assertEqual(row["tier"], "static_graph")
                for row in measurement["ort_cuda_graph"]["runs"]:
                    self.assertIn("CUDAExecutionProvider", row["active_providers"])
                for row in measurement["previous_cuda_graph"]["runs"] + measurement["marrow_cuda_graph"]["runs"]:
                    self.assertTrue(row["used_static_graph"])
            for precision in ("f32", "tf32", "fp16"):
                rows = [parity[f"{model}_{pattern}_{precision}"] for pattern in ("reverse", "constant")]
                if precision == "fp16":
                    rows.extend(case["marrow_cuda_graph"]["runs"])
                    rows.extend(repeated[model]["marrow_cuda_graph"]["runs"])
                for row in rows:
                    self.assertTrue(row["parity_pass"])
                    self.assertEqual(row["short_sdpa"], precision == "fp16")
                    self.assertEqual(row["grouped_sdpa"], precision == "fp16" and model.startswith("llama"))
                    self.assertEqual(row["rotary"], model.startswith("llama"))
                    self.assertEqual(row["norm_cast"], precision == "fp16")
                    self.assertEqual(row["gelu_cast"], precision == "fp16" and model.startswith("bge"))
                    self.assertEqual(row["swiglu_cast"], precision == "fp16" and model.startswith("llama"))

    def test_metal4_paired_memory(self):
        from statistics import median
        path = Path(__file__).resolve().parents[1] / "results" / "metal4-transformer-memory-macos.json"
        checks = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(checks), 4)
        for case in checks.values():
            runs = case["runs"]
            self.assertEqual([int(row["mpp"]) for row in runs], [0, 1, 1, 0, 1, 0, 0, 1])
            self.assertTrue(all(row["parity_pass"] and row["peak_rss_bytes"] > 0 for row in runs))
            for active, name in enumerate(("mpsgraph", "metal4")):
                rows = [row for row in runs if row["mpp"] == active]
                self.assertEqual(case[name]["median_peak_rss_bytes"], median(row["peak_rss_bytes"] for row in rows))
                self.assertEqual(case[name]["median_ms"], median(row["host_med_ms"] for row in rows))

    def test_metal_packing_receipts(self):
        from statistics import median
        directory = Path(__file__).resolve().parents[1] / "results"
        memory = json.loads((directory / "metal-pack-memory-macos.json").read_text(encoding="utf-8"))
        runs = memory["runs"]
        self.assertEqual([int(row["packed"]) for row in runs], [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertTrue(all(row["parity_pass"] for row in runs))
        for flag, key in enumerate(("separate", "packed")):
            subset = [row for row in runs if row["packed"] == flag]
            self.assertEqual(memory[key]["median_ms"], median(row["host_med_ms"] for row in subset))
            self.assertEqual(memory[key]["median_peak_rss_bytes"], median(row["peak_rss_bytes"] for row in subset))
        order = json.loads((directory / "metal-packed-order-macos.json").read_text(encoding="utf-8"))
        self.assertEqual(len(order["cases"]), 4)
        for results in order["cases"].values():
            self.assertEqual(set(results), set(order["runners"].values()))
            for summary in results.values():
                runs = summary["runs"]
                self.assertEqual(len(runs), len(order["order"]))
                self.assertTrue(all(row["parity_pass"] for row in runs))
                self.assertEqual(summary["median_ms"], median(row["host_med_ms"] for row in runs))

    def test_cudnn_flag_and_precision_are_both_required(self):
        with patch.dict(suite.os.environ, MARROW_CUDNN="1"):
            self.assertEqual([suite.cuda_convolution(i) for i in range(3)], ["im2col", "cudnn9", "cudnn9"])
        with patch.dict(suite.os.environ, MARROW_CUDNN="0"):
            self.assertEqual([suite.cuda_convolution(i) for i in range(3)], ["im2col"] * 3)

    @unittest.skipUnless(sys.platform == "win32", "Windows venv launcher")
    def test_peak_rss_includes_real_python_allocations(self):
        command = [sys.executable, "-c", "import numpy; data = bytearray(32 * 1024 * 1024)"]
        _, peak_mib = suite.measure_cmd_cold(command, is_python_win=True)
        self.assertGreater(peak_mib, 32)

    def test_p95_and_invalid_samples(self):
        self.assertEqual(suite.summarize_times(list(range(1, 31)))["host_p95_ms"], 29)
        for samples in ([], [0.0], [math.nan], [1.0, math.inf]):
            with self.assertRaises(ValueError):
                suite.summarize_times(samples)
        with self.assertRaises(ValueError):
            suite.summarize_times([1.0, 2.0], [0.9])

    def test_retry_cannot_improve_score_or_rescue_bad_output(self):
        first = inference_row(3, host_cv_pct=11, parity_pass=False)
        second = inference_row(1)
        run = Mock(side_effect=[first, second])
        row = suite.run_with_cv_guard(run, cooldown_s=0)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(row["host_med_ms"], 3)
        self.assertFalse(row["parity_pass"])
        self.assertEqual(row["retry"], second)

    def test_retry_error_keeps_first(self):
        run = Mock(side_effect=[inference_row(3, host_cv_pct=15), RuntimeError("failed retry")])
        row = suite.run_with_cv_guard(run, cooldown_s=0)
        self.assertEqual(row["host_med_ms"], 3)
        self.assertIn("error", row["retry"])

    def test_ort_cpu_fallback_and_wrong_tf32_option(self):
        runtime = Mock()
        session = runtime.InferenceSession.return_value
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with patch.dict(sys.modules, {"onnxruntime": runtime}), patch.object(Path, "exists", return_value=True), \
                patch.object(np, "load", return_value=np.zeros(1)):
            row = suite.bench_ort("model", "cuda_graph", "f32", 1, 2, np.ones(1))
            self.assertIn("missing CUDA", row["error"])
            self.assertEqual(runtime.InferenceSession.call_args.kwargs["providers"][0][1]["use_tf32"], 0)
            session.get_providers.return_value = ["CUDAExecutionProvider"]
            session.get_provider_options.return_value = {"CUDAExecutionProvider": {"use_tf32": "0"}}
            row = suite.bench_ort("model", "cuda_graph", "tf32", 1, 2, np.ones(1))
            self.assertIn("use_tf32", row["error"])
            self.assertEqual(runtime.InferenceSession.call_args.kwargs["providers"][0][1]["use_tf32"], 1)
            self.assertTrue(runtime.InferenceSession.call_args.args[0].endswith("model_f32.onnx"))
            session.run.assert_not_called()


class ComparisonTests(unittest.TestCase):
    def test_fastest_valid_matching_peer_only(self):
        entries = {
            "marrow_metal_graph_f32": inference_row(2),
            "ort_cpu_f32": inference_row(0.1),
            "ort_coreml_f32": inference_row(0.2),
            "mlx_eager_f32": inference_row(0.3, iters=5),
            "mlx_compile_fp16": inference_row(0.5, precision="fp16"),
            "pytorch_cuda_graph_f32": inference_row(0.9),
            "pytorch_mps_eager_f32": inference_row(3),
            "mlx_compile_f32": inference_row(1),
        }
        result, = report.compare({"track1_inference": {"model": entries}})
        self.assertEqual(result[3:], ("mlx_compile_f32", 1, "higher"))

    def test_gap_within_variation_is_close_in_either_direction(self):
        for elapsed in (4.95, 5.05):
            entries = {
                "marrow_metal_graph_f32": inference_row(elapsed),
                "mlx_eager_f32": inference_row(5.0, host_cv_pct=2),
            }
            result, = report.compare({"track1_inference": {"model": entries}})
            self.assertEqual(result[-1], "close")

    def test_noisy_fastest_competitor_blocks_win(self):
        entries = {
            "marrow_metal_graph_f32": inference_row(2),
            "mlx_eager_f32": inference_row(3),
            "mlx_compile_f32": inference_row(1, host_cv_pct=11),
        }
        result, = report.compare({"track1_inference": {"model": entries}})
        self.assertEqual(result[3:], ("mlx_compile_f32", 1, "noisy"))

    def test_fallback_and_nonfinite_timing(self):
        for invalid in (
            {"host_med_ms": math.nan}, {"host_cv_pct": math.inf}, {"parity_pass": None},
            {"precision": "fp16", "effective_precision": "f32_routed"}, {"used_static_graph": False},
        ):
            self.assertFalse(report.eligible(inference_row(**invalid), False))

    def test_amp_and_plain_half_are_distinct(self):
        entries = {
            "pytorch_mps_train_f32": training_row(),
            "marrow_metal_train_amp_fp16": training_row(precision="amp_fp16", effective_precision="fp16"),
            "mlx_metal_train_fp16": training_row(precision="fp16"),
        }
        suite.gate_training(entries, "pytorch_mps_train_f32", 1, 2)
        result, = report.compare({"track2_training": {"model": entries}})
        self.assertEqual(result[3], "unmatched")


class BalancedReportTests(unittest.TestCase):
    @staticmethod
    def receipt(filename):
        root = Path(__file__).resolve().parents[1]
        return json.loads((root / "results" / filename).read_text(encoding="utf-8"))

    def test_fastest_peer_and_order_counts(self):
        expected = (
            ("cuda-prefill-pc.json", "pytorch_cuda_compile", "6/0/0", "noisy"),
            ("cuda-strided-f32-pc.json", "pytorch_cuda_graph", "2/0/2", "noisy"),
            ("metal-encoder-six-macos.json", "pytorch_mps_eager", "6/0/0", "noisy"),
            ("metal4-final-training-macos.json", "mlx_compiled", "6/0/0", "lower"),
        )
        for filename, peer, orders, status in expected:
            data = self.receipt(filename)
            with self.subTest(filename=filename):
                rows = list(report.balanced_comparisons(data))
                row = rows[0]
                self.assertEqual((row[4], row[6], row[7]), (peer, orders, status))
                self.assertEqual(len(rows), len(data["cases"]))
        # A previous executable cannot displace a competitor, even when faster.
        data = self.receipt("cuda-prefill-pc.json")
        entries = data["cases"]["llama_85m_prefill"]
        for row in entries["previous_cuda_graph"]["runs"]:
            row["host_med_ms"] = 0.01
        result, = report.balanced_comparisons(data)
        self.assertEqual(result[4], "pytorch_cuda_compile")

    def test_rejects_broken_schedule_or_mismatched_process(self):
        for issue in ("order", "missing", "precision", "samples", "parity", "capture"):
            data = self.receipt("cuda-prefill-pc.json")
            rows = data["cases"]["llama_85m_prefill"]["marrow_cuda_graph"]["runs"]
            if issue == "order":
                data["order"][0] = data["order"][1]
            elif issue == "missing":
                rows.pop()
            elif issue == "precision":
                rows[0]["precision"] = "f32"
            elif issue == "samples":
                rows[0]["iters"] += 1
            elif issue == "parity":
                rows[0]["parity_pass"] = False
            elif issue == "capture":
                rows[0]["used_static_graph"] = False
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                list(report.balanced_comparisons(data))


class PublishedRowsTests(unittest.TestCase):
    def test_dispatched_operations_and_isolated_kernels_have_separate_counts(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "results/frontier-ops-macos.json").read_text(encoding="utf-8"))
        ops = data["ops"]
        self.assertEqual(len(ops), 16)
        isolated = data["isolated_sdpa_fwd_kernel_gpu_ms"]
        self.assertEqual(set(isolated), {name for name in ops if "_fwd:" in name})
        self.assertEqual(len(isolated), 4)
        for name, ms in isolated.items():
            self.assertEqual(ms, ops[name]["kernel_only_ms"])
        counts = {}
        for peer in ("torch_mps", "mlx"):
            lower = 0
            for row in ops.values():
                ms = row[peer + "_ms"]
                lower += row["marrow_ms"] < ms
                self.assertAlmostEqual(row["speedup_vs_" + peer], ms / row["marrow_ms"], places=3)
            counts[peer] = f"{lower}/{len(ops)}"
            self.assertEqual(data["wins_vs_" + peer], counts[peer])
        below = sum(ms < ops[key]["mlx_ms"] for key, ms in isolated.items())
        diagnostic = f"{below}/{len(isolated)}"
        self.assertEqual(data["isolated_sdpa_fwd_below_mlx_op"], diagnostic)
        for path in ("README.md", "docs/benchmarks.md", "docs/verification.md"):
            page = (root / path).read_text(encoding="utf-8")
            self.assertIn(f'**{counts["torch_mps"]}**', page)
            self.assertIn(f'**{counts["mlx"]}**', page)
            if path != "README.md":
                self.assertIn(f"**{diagnostic}**", page)

    def test_readme_chart_matches_t4_medians(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / "results/t4-prefill-900mhz.json").read_text(encoding="utf-8"))
        totals = {k: v["4096"]["total_ms"] for k, v in source["default_clock"].items()
                  if k != "marrow_before"}
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn('src="assets/t4-latency.svg"', readme)
        self.assertIn('media="(max-width: 640px)" srcset="assets/t4-latency-mobile.svg"', readme)
        ratio = totals["vllm"] / totals["marrow_f2f2"]
        self.assertIn(f"**{ratio:.2f}x**", readme)
        for name in ("t4-latency.svg", "t4-latency-mobile.svg"):
            with self.subTest(name=name):
                svg = ElementTree.parse(root / "assets" / name)
                self.assertNotIn("Marrow", "".join(svg.getroot().itertext()))
                self.check_latency_chart(svg, totals)

    def check_latency_chart(self, svg, totals):
        groups = svg.findall("{*}g[@class='engine']")
        self.assertEqual([g.get("id") for g in groups], sorted(totals, key=totals.get))
        self.assertEqual(groups[0].find("{*}text[@class='label']").text, "marrow")
        ratio = totals["vllm"] / totals["marrow_f2f2"]
        self.assertEqual(svg.find("{*}g[@id='lead']").get("aria-label"), f"{ratio:.2f}x")
        for group in groups:
            ms = totals[group.get("id")]
            self.assertEqual(group.find("{*}text[@class='time']").text, f"{ms:.1f}")
            relative_time = ms / totals["marrow_f2f2"]
            self.assertEqual(group.find("{*}text[@class='ratio']").text, f"{relative_time:.2f}x")
            width = float(group.find("{*}rect[@class='bar']").get("width"))
            track = float(group.find("{*}rect[@class='track']").get("width"))
            self.assertAlmostEqual(width, track * ms / max(totals.values()), places=2)

    def test_chart_changes_vs_compiled_gqa(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / "results/t4-prefill-900mhz.json").read_text(encoding="utf-8"))
        page = (root / "docs/benchmarks.md").read_text(encoding="utf-8")
        self.assertIn("(../assets/t4-compiled.svg)", page)
        svg = ElementTree.parse(root / "assets/t4-compiled.svg")
        panels = [
            ("default_clock", "total_ms"),
            ("default_clock", "prefill_ms"),
            ("locked_900mhz", "total_ms"),
        ]
        changes = {}
        for clock, metric in panels:
            runs = source[clock]
            for length, row in runs["marrow_f2f2"].items():
                baseline = runs["torch_gqa"][length][metric]
                changes[clock, metric, length] = 100 * (row[metric] / baseline - 1)
        headline = f'{-changes["default_clock", "total_ms", "4096"]:.1f}%'
        self.assertEqual(svg.find("{*}g[@id='lead']").get("aria-label"), headline)
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"**{headline}**", readme)
        self.assertNotIn("Marrow", readme)
        self.assertNotIn("Marrow", "".join(svg.getroot().itertext()))
        counts = [g.get("aria-label") for g in svg.findall("{*}g[@aria-label]") if g.get("id") != "lead"]
        for index, panel in enumerate(panels[:2]):
            values = [v for key, v in changes.items() if key[:2] == panel]
            self.assertEqual(counts[index], f"{sum(v < 0 for v in values)}/{len(values)}")
        rows = svg.findall("{*}g[@data-metric]")
        keys = [(g.get("data-clock"), g.get("data-metric"), g.get("data-tokens")) for g in rows]
        self.assertCountEqual(keys, changes.keys())
        for group, (clock, metric, length) in zip(rows, keys):
            change = changes[clock, metric, length]
            ms = source[clock]["marrow_f2f2"][length][metric]
            self.assertEqual(group.find("{*}text[@class='muted']").text, f"{ms:.1f} ms")
            baseline = source[clock]["torch_gqa"][length][metric]
            self.assertEqual(group.find("{*}text[@class='baseline']").text, f"{baseline:.1f} ms")
            self.assertEqual(group.find("{*}text[@class='label']").text, f"{int(length):,}")
            self.assertEqual(group.get("class"), "gain" if change < 0 else "loss")
            label = f"{change:+.1f}%".replace("-", "−")
            self.assertEqual(group.find("{*}text[@class='num']").text, label)
            # The chart spans 225 SVG units from -30% to the zero line at x=1223.
            bar = group.find("{*}rect[@class='delta']")
            width = abs(change) * 225 / 30
            self.assertAlmostEqual(float(bar.get("width")), width, places=2)
            self.assertAlmostEqual(float(bar.get("x")), 1223 - width if change < 0 else 1223, places=2)

    def test_prompt_curves_and_decode_chart(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / "results/t4-prefill-900mhz.json").read_text(encoding="utf-8"))
        runs = source["default_clock"]
        lengths = ("512", "1024", "2048", "4096")
        engines = set(runs) - {"marrow_before"}
        curves = ElementTree.parse(root / "assets/t4-prompt-lengths.svg")
        decode = ElementTree.parse(root / "assets/t4-decode.svg")
        self.assertIn("(assets/t4-prompt-lengths.svg)", (root / "README.md").read_text(encoding="utf-8"))
        self.assertIn("(../assets/t4-decode.svg)", (root / "docs/benchmarks.md").read_text(encoding="utf-8"))
        for svg in (curves, decode):
            self.assertCountEqual([g.get("data-runtime") for g in svg.findall("{*}g[@data-runtime]")], engines)
        for key in engines:
            curve = curves.find(f"{{*}}polyline[@id='{key}']")
            points = curve.get("points").split()
            self.assertEqual(len(points), len(lengths))
            row = curves.find(f"{{*}}g[@data-runtime='{key}']")
            for i, length in enumerate(lengths):
                ms = runs[key][length]["total_ms"]
                self.assertEqual(row.find(f"{{*}}text[@data-length='{length}']").text, f"{ms:.1f}")
                x, y = map(float, points[i].split(","))
                self.assertEqual(x, 218 + 286 * i)
                self.assertAlmostEqual(y, 763 - 72 * math.log2(ms / 100), places=2)
            sample = runs[key]["4096"]
            row = decode.find(f"{{*}}g[@data-runtime='{key}']")
            values = [v.text for v in row.findall("{*}text[@class='mono']")]
            self.assertEqual(values, [f"{sample['prefill_ms']:.1f}", f"{sample['decode_tok_s']:.2f}"])
            for bar, metric in zip(row.findall("{*}rect"), ("prefill_ms", "decode_tok_s"), strict=True):
                maximum = max(runs[k]["4096"][metric] for k in engines)
                scale = 217 if metric == "prefill_ms" else 209
                self.assertAlmostEqual(float(bar.get("width")), scale * sample[metric] / maximum, places=2)

    def test_mcp_chart_matches_quantization_result(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "results/mcp-qwen3-i4.json").read_text(encoding="utf-8"))
        chart = ElementTree.parse(root / "assets/mcp-tools.svg")
        self.assertIn("(assets/mcp-tools.svg)", (root / "README.md").read_text(encoding="utf-8"))
        self.assertEqual([g.find("{*}text").text for g in chart.findall("{*}g[@data-tool]")], data["tools"])
        result = data["result"]
        self.assertEqual((result["status"], result["mode"]), ("ok", "i4"))
        before, after = result["input_bytes"], result["output_bytes"]
        text = "".join(chart.getroot().itertext())
        self.assertIn(f"{100 * (1 - after / before):.1f}% smaller", text)
        self.assertIn(f"{result['quantized_tensors']} Qwen3-0.6B tensors", text)
        bars = chart.findall("{*}g[@data-bytes]")
        self.assertEqual([int(g.get("data-bytes")) for g in bars], [before, after])
        self.assertEqual([g.find("{*}text[@class='mono']").text for g in bars],
                         [f"{before / 1e9:.2f} GB", f"{after / 1e6:.0f} MB"])
        widths = [float(g.find("{*}rect").get("width")) for g in bars]
        self.assertAlmostEqual(widths[1] / widths[0], after / before, places=5)

    def test_t4_total_latency_per_prompt_and_clock(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "results/t4-prefill-900mhz.json").read_text(encoding="utf-8"))
        self.assertEqual((data["batch"], data["generated_tokens"], data["decode_steps"]), (1, 16, 15))
        self.assertEqual((data["dtype"], data["warmup_passes"], data["measured_passes"]), ("float16", 3, 8))
        for clock in ("default_clock", "locked_900mhz"):
            engines = ["marrow_f2f2", "torch_gqa", "torch_sdpa", "llama_cpp"]
            if clock == "default_clock":
                engines.append("vllm")
            expected = []
            for length in ("512", "1024", "2048", "4096"):
                runs = [data[clock][engine][length] for engine in engines]
                self.assertTrue(all(row["n"] == data["measured_passes"] for row in runs))
                times = [row["total_ms"] for row in runs]
                self.assertLess(times[0], min(times[1:]))
                expected.append([length, "FP16", *(f"{ms:.3f}" for ms in times)])
            for page in ("docs/benchmarks.md", "README.md"):
                if clock == "locked_900mhz" and page == "README.md":
                    continue
                markdown = (root / page).read_text(encoding="utf-8")
                if page == "docs/benchmarks.md":
                    heading = "### Default clocks" if clock == "default_clock" else "### Fixed clock"
                    markdown = markdown.split(heading, 1)[1]
                table = markdown.split("| Input tokens |", 1)[1].split("\n\n", 1)[0]
                rows = [[c.strip() for c in line.strip("|").split("|")] for line in table.splitlines()[2:]]
                self.assertEqual(rows, expected)

    def test_readme_times_match_current_validated_measurements(self):
        root = Path(__file__).resolve().parents[1]
        markdown = (root / "README.md").read_text(encoding="utf-8")
        section = markdown.split("\n## Benchmarks\n", 1)[1].split("\n## ", 1)[0]
        receipts = {
            device: json.loads((root / "results" / f"audit-{suffix}.json").read_text(encoding="utf-8"))
            for device, suffix in (("RTX 3060", "pc"), ("M5", "macos"))
        }
        names = {"BGE": "bge_small_en_v1_5", "Llama prefill": "llama_85m_prefill",
                 "Llama 4L": "llama_4l", "MiniResNet": "resnet_mini"}
        seen = set()
        for line in section.splitlines():
            if not line.startswith(("| RTX 3060 |", "| M5 |")):
                continue
            device, model, dtype, *times = [cell.strip() for cell in line.strip("|").split("|")]
            if model in ("Llama 4L d512", "Llama 8L d768", "Llama 12L d1024"):
                from decimal import Decimal
                suffix = "pc" if device == "RTX 3060" else "macos"
                torch_key = "pytorch_cuda_fp16" if device == "RTX 3060" else "pytorch_mps_fp16"
                marrow_val, torch_val, weight_mb = times
                if model == "Llama 4L d512":
                    kv_row = json.loads((root / "results" / f"gpu-kv-decode-{suffix}.json").read_text(encoding="utf-8"))["benchmarks"]["llama_4l_d512"]
                    self.assertEqual(Decimal(marrow_val), Decimal(str(kv_row["marrow_fp16"]["decode_tok_s"])))
                    self.assertEqual(Decimal(torch_val), Decimal(str(kv_row[torch_key]["decode_tok_s"])))
                    self.assertEqual(Decimal(weight_mb), Decimal(f"{kv_row['marrow_fp16']['weight_bytes'] / 1e6:.2f}"))
                elif model == "Llama 8L d768":
                    q_row = json.loads((root / "results" / f"quant-decode-{suffix}.json").read_text(encoding="utf-8"))["benchmarks"]["llama_8l_d768"]["fp16"]
                    kv_row = json.loads((root / "results" / f"gpu-kv-decode-{suffix}.json").read_text(encoding="utf-8"))["benchmarks"]["llama_8l_d768"]
                    self.assertEqual(Decimal(marrow_val), Decimal(str(q_row["decode_tok_s"])))
                    self.assertEqual(Decimal(torch_val), Decimal(str(kv_row[torch_key]["decode_tok_s"])))
                    self.assertEqual(Decimal(weight_mb), Decimal(f"{q_row['weight_bytes'] / 1e6:.2f}"))
                else:
                    mode_key = dtype.lower().replace(" ", "_")
                    q_row = json.loads((root / "results" / f"quant-decode-{suffix}.json").read_text(encoding="utf-8"))["benchmarks"]["llama_12l_d1024"][mode_key]
                    self.assertEqual(Decimal(marrow_val), Decimal(str(q_row["decode_tok_s"])))
                    self.assertEqual(torch_val, "n/a")
                    self.assertEqual(Decimal(weight_mb), Decimal(f"{q_row['weight_bytes'] / 1e6:.2f}"))
                continue
            training = model in ("Llama 4L", "MiniResNet")
            precision = dtype.lower().replace(" ", "_")
            if training:
                track = "track2_training"
                prefixes = (["marrow_cuda_train", "pytorch_cuda_train", None] if device == "RTX 3060"
                            else ["marrow_metal_train", "pytorch_mps_train", "mlx_metal_train"])
            else:
                track = "track1_inference"
                prefixes = (["marrow_cuda_graph", "pytorch_cuda_graph", "ort_cuda_graph", None, None]
                            if device == "RTX 3060" else
                            ["marrow_metal_graph", "pytorch_mps_eager", "ort_coreml", "mlx_eager", "candle_metal"])
                from decimal import Decimal
                from statistics import median
                cuda = device == "RTX 3060"
                filename = "cuda-encoder-lazy-pc.json" if cuda else "metal4-extended-macos.json"
                if cuda and model == "Llama prefill":
                    filename = "cuda-prefill-pc.json"
                if device == "M5" and model == "BGE":
                    filename = "metal-encoder-six-macos.json"
                if device == "M5" and model == "Llama prefill":
                    filename = "metal-fused-prefill-macos.json"
                    prefixes[2] = None
                key = names[model] if cuda else f"{names[model]}_{precision}"
                rows = json.loads((root / "results" / filename).read_text(encoding="utf-8"))["cases"][key]
                for name, value in zip(prefixes, times, strict=True):
                    if name is None:
                        self.assertEqual(value, "n/a")
                        continue
                    runs = rows[name]["runs"]
                    self.assertTrue(all(r["precision"] == precision and report.eligible(r, False) for r in runs))
                    self.assertEqual(Decimal(value), median(Decimal(str(r["host_med_ms"])) for r in runs))
                seen.add((device, track))
                continue
            if device == "M5" and training and precision == "amp_fp16":
                from decimal import Decimal
                from statistics import median
                path = root / "results" / "metal4-amp-macos.json"
                case = json.loads(path.read_text(encoding="utf-8"))["cases"][f"{names[model]}_{precision}"]
                self.assertEqual(times[-1], "n/a")
                self.assertNotIn("mlx_compiled", case)
                for key, value in zip(("marrow", "pytorch_mps"), times[:-1], strict=True):
                    runs = case[key]["runs"]
                    self.assertTrue(all(report.eligible(row, True) for row in runs))
                    self.assertEqual(Decimal(value), median(Decimal(str(row["host_med_ms"])) for row in runs))
                seen.add((device, track))
                continue
            if device == "M5" and training and precision in ("f32", "fp16"):
                from decimal import Decimal
                from statistics import median
                path = root / "results" / "metal4-final-training-macos.json"
                repeat = json.loads(path.read_text(encoding="utf-8"))
                case = repeat["cases"][f"{names[model]}_{precision}"]
                for key, value in zip(("marrow", "pytorch_mps", "mlx_compiled"), times, strict=True):
                    runs = case[key]["runs"]
                    self.assertEqual(len(runs), 6)
                    self.assertTrue(all(report.eligible(row, True) for row in runs))
                    self.assertEqual(Decimal(value), median(Decimal(str(row["host_med_ms"])) for row in runs))
                seen.add((device, track))
                continue
            rows = receipts[device][track][names[model]]
            for prefix, value in zip(prefixes, times, strict=True):
                key = f"{prefix}_{precision}"
                if value == "n/a":
                    self.assertNotIn(key, rows)
                    continue
                with self.subTest(device=device, model=model, run=key):
                    self.assertTrue(report.eligible(rows[key], training))
                    self.assertEqual(float(value), rows[key]["host_med_ms"])
            seen.add((device, track))
        self.assertEqual(len(seen), 4)


if __name__ == "__main__":
    unittest.main()
