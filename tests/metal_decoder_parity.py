"""Check every gradient and updated parameter of the Metal 4 decoder on Apple10+."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import phase10_gpu_train_gate as gate

FIELDS = ("n_layers", "batch", "seq_len", "dim", "heads", "kv_heads", "head_dim", "hidden_dim", "vocab")
CASES = {
    "bench_gqa": (4, 4, 64, 256, 4, 2, 64, 688, 1024),
    "mha": (2, 3, 32, 128, 4, 4, 32, 256, 96),
    "mqa": (2, 2, 17, 64, 4, 1, 16, 112, 48),
    "fallback": (2, 2, 16, 32, 4, 2, 8, 64, 48),
}
LIMITS = {
    "fp16": {"loss": 0.001, "grad": 0.02, "w": 0.01},
    "f32": {"loss": 1e-5, "grad": 1e-5, "w": 1e-4},
}


def relative_error(actual, reference):
    return float(np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-12))


def check(binary, case, shape, precision):
    mode = 2 if precision == 'fp16' else 0
    limits = LIMITS[precision]
    data = gate.WORK_DIR / ("mpp_" + case)
    data.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(7)
    model = gate.RefLlama(dict(zip(FIELDS, shape), eps=1e-5, rope_theta=10000.0))
    params = model.flat_params()
    for name, parameter in params:
        gate.save_f32_raw(data / f"{name}.bin", parameter.detach().numpy())
    tokens, targets = [torch.randint(0, shape[-1], shape[1:3]) for _ in range(2)]
    gate.save_u32_raw(data / "tokens.bin", tokens.numpy())
    gate.save_u32_raw(data / "targets.bin", targets.numpy())
    gate.save_f32_raw(data / "cfg.bin", np.array([*shape, 1e-5, 10000, 1e-3, 0.01, mode, 0, 0], dtype=np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    losses = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten())
        losses.append(loss.item())
        loss.backward()
        if step == 0:
            grads = {name: parameter.grad.detach().numpy().flatten() for name, parameter in params}
        opt.step()
    weights = {name: parameter.detach().numpy().flatten() for name, parameter in params}
    result = {"shape": shape, "torch_fp32": losses, "parameters": len(params)}
    for engine in ("mpp", "graph"):
        os.environ["MARROW_METAL_MPP"] = "1" if engine == "mpp" else "0"
        out = data / engine
        stats = gate.parse_kv(gate.run_driver(binary, "llama_parity", Path("none"), data, out))
        hits = int(stats["MPP_HITS"])
        observed = [float(stats[f"STEP_{i}"]) for i in range(3)]
        error = abs(float(stats["LOSS0"]) - losses[0]) / max(1, abs(losses[0]))
        metrics = {"loss": error, "losses": observed, "hits": hits}
        for key, reference in (("grad", grads), ("w", weights)):
            actual = {}
            for name, expected in reference.items():
                values = np.fromfile(out / f"{key}_{name}.bin", dtype=np.float32)
                assert values.shape == expected.shape and np.isfinite(values).all(), (case, key, name)
                actual[name] = values
            errors = {name: relative_error(actual[name], value) for name, value in reference.items()}
            metrics[key] = relative_error(np.concatenate(list(actual.values())), np.concatenate(list(reference.values())))
            metrics[key + "_worst_tensor"] = max(errors, key=errors.get)
            metrics[key + "_max_relative"] = max(errors.values())
        metrics["pass"] = (hits == (4 if engine == "mpp" and case != "fallback" else 0)
                           and all(metrics[k] < bound for k, bound in limits.items())
                           and all(metrics[k + "_max_relative"] < limits[k] for k in ("grad", "w"))
                           and all(abs(x - y) < limits["loss"] * max(1, abs(y))
                                   for x, y in zip(losses, observed))
                           and np.isfinite(observed).all().item() and stats["INF0"] == "false")
        if mode == 2 and engine == "mpp" and case == "bench_gqa":
            amp = gate.parse_kv(gate.run_driver(binary, "llama_amp", Path("none"), data, out))
            metrics["amp_skip"] = (amp["STEP_BEFORE"] == amp["STEP_AFTER"] == "3"
                                   and amp["AMP_SKIP"] == "true" and int(amp["MPP_HITS"]) == 4)
            metrics["pass"] &= metrics["amp_skip"]
        print(precision, case, engine, metrics, flush=True)
        result[engine] = metrics
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.environ["MARROW_METAL_COMPILE"] = "1"
    torch.set_num_threads(4)
    driver = gate.build_blood_driver(gate.find_blood_bin(), "metal")
    checks = {case + "_" + prec: check(driver, case, dims, prec)
              for case, dims in CASES.items() for prec in LIMITS}
    report = {"limits": LIMITS, "torch": torch.__version__, "cases": checks}
    path = gate.REPO_ROOT / "results" / "metal-decoder-parity-macos.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.exit(0 if all(case[engine]["pass"] for case in checks.values() for engine in ("mpp", "graph")) else 1)
