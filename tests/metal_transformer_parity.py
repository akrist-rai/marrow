"""Check Transformer stack outputs against PyTorch with alternate token IDs."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from safetensors.torch import load_file
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
import bench_real_models as models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "win32"):
        parser.error("requires Metal or Windows CUDA")
    cuda = sys.platform == "win32"
    torch.set_num_threads(4)
    runner = suite.build_marrow_inf_dual_runner()
    fixtures = suite.COMP_DIR
    results = {}
    with tempfile.TemporaryDirectory(prefix="transformer-input-") as tmp:
        staging = Path(tmp)
        suite.COMP_DIR = staging
        try:
            for name, constructor in (("bge_small_en_v1_5", models.BgeSmallEncoder),
                                      ("llama_85m_prefill", models.LlamaPrefillModel)):
                model = constructor().eval()
                model.load_state_dict(load_file(str(fixtures / f"{name}.safetensors")), strict=True)
                archive = fixtures / f"{name}.pt2"
                if cuda:
                    shutil.copyfile(archive, staging / archive.name)
                else:
                    (staging / archive.name).symlink_to(archive)
                original = np.load(fixtures / f"{name}_input.npy")
                altered = {
                    "reverse": original[..., ::-1].copy(),
                    "constant": np.full_like(original, original.flat[0]),
                }
                for pattern, sample in altered.items():
                    with torch.inference_mode():
                        output = model(torch.from_numpy(sample))
                    np.save(staging / f"{name}_input.npy", sample)
                    np.save(staging / f"{name}_ref_out.npy", output.numpy())
                    modes = ("f32", "tf32", "fp16") if cuda else ("f32", "fp16")
                    for mode, precision in enumerate(modes):
                        key = f"{name}_{pattern}_{precision}"
                        result = suite.bench_marrow_inf(runner, name, mode, precision, 1, 2)
                        if not result.get("parity_pass") or not result.get("used_static_graph"):
                            raise AssertionError((key, result))
                        if cuda:
                            paths = ("short_sdpa", "grouped_sdpa", "rotary", "norm_cast",
                                     "gelu_cast", "swiglu_cast", "packed_sdpa", "packed_gate", "packed_rotary",
                                     "strided_sdpa", "rotary_heads", "warp_value", "fused_float_norm")
                            decoder = name.startswith("llama")
                            half = mode == 2
                            expected = (half, half and decoder, decoder, half, half and not decoder,
                                        half and decoder, half and not decoder, half and decoder, half and decoder,
                                        not half and not decoder, not half and decoder, mode == 0 and not decoder,
                                        (mode == 1 and decoder) or (mode == 0 and not decoder))
                            shared = 0 if half else result["packed_weight_bytes"]
                            if not result["packed_weight_bytes"] or result["shared_weight_bytes"] != shared:
                                raise AssertionError((key, result))
                            if tuple(result[k] for k in paths) != expected:
                                raise AssertionError((key, result))
                            paths += ("shared_weight_bytes", "packed_weight_bytes")
                        else:
                            paths = ("mpp_encoder", "mpp_prefill")
                        fields = ("cosine_sim", "relative_l2", "parity_pass", *paths)
                        results[key] = {field: result[field] for field in fields}
                        print(key, results[key]["relative_l2"], flush=True)
        finally:
            suite.COMP_DIR = fixtures
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
