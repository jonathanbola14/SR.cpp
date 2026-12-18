#!/usr/bin/env python3
"""
Convert Super Resolution PyTorch models to GGUF format.
Supports: Real-ESRGAN, ESRGAN, SRVGG, HAT, RCAN, SRCNN, SwinIR, BasicVSR, IconVSR, Swin2SR, Waifu2x, DAT, RealPLKSR
"""
import argparse
import torch
import gguf
import numpy as np
from collections import OrderedDict


ARCHITECTURE_MAP = {
    "realesrgan": "realesrgan",
    "esrgan": "esrgan",
    "srvgg": "srvgg",
    "hat": "hat",
    "rcan": "rcan",
    "srcnn": "srcnn",
    "fsrcnn": "srcnn",
    "espcn": "srcnn",
    "vdsr": "srcnn",
    "swinir": "swinir",
    "basicvsr": "basicvsr",
    "iconvsr": "iconvsr",
    "swin2sr": "swin2sr",
    "waifu2x": "waifu2x",
    "dat": "dat",
    "realplksr": "realplksr",
    "custom": "custom",  # Generic/unknown - uses custom graph builder
}


def convert_model(
    input_path, output_path, arch_name, scale, in_channels=3, out_channels=3, allow_pickle=False
):
    """Generic converter for any SR architecture."""
    print(f"Loading {arch_name} model from {input_path}")
    # weights_only=True avoids executing arbitrary pickle payloads. Checkpoints
    # that pickle a whole nn.Module need --allow-pickle (trusted files only).
    if allow_pickle:
        state_dict = torch.load(input_path, map_location='cpu', weights_only=False)
    else:
        try:
            state_dict = torch.load(input_path, map_location='cpu', weights_only=True)
        except Exception as exc:
            raise SystemExit(
                f"Failed to load {input_path} with weights_only=True ({exc}).\n"
                "If this checkpoint really is a full pickled module, re-run with "
                "--allow-pickle (only for files you trust)."
            ) from exc

    if isinstance(state_dict, torch.nn.Module):
        state_dict = state_dict.state_dict()

    # Handle different checkpoint formats
    for key in ['params_ema', 'params', 'model', 'state_dict', 'generator', 'g_ema']:
        if isinstance(state_dict, dict) and key in state_dict:
            state_dict = state_dict[key]
            print(f"  Using '{key}' from checkpoint")
            break

    if isinstance(state_dict, torch.nn.Module):
        state_dict = state_dict.state_dict()
    if not isinstance(state_dict, dict):
        raise SystemExit(f"Unsupported checkpoint layout: {type(state_dict).__name__}")

    # Create GGUF writer
    writer = gguf.GGUFWriter(output_path, arch_name)

    # Add metadata
    writer.add_uint32("upscaler.scale_factor", scale)
    writer.add_uint32("upscaler.input_channels", in_channels)
    writer.add_uint32("upscaler.output_channels", out_channels)
    writer.add_string("general.architecture", arch_name)

    # Add tensors: only numeric arrays become GGUF tensors; metadata entries
    # (ints, strings, dicts, None, ...) are skipped with a warning instead of
    # being blindly coerced by np.array().
    skipped = []
    for name, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            data = tensor.detach().cpu().numpy()
        elif isinstance(tensor, np.ndarray):
            data = tensor
        else:
            skipped.append((name, type(tensor).__name__))
            continue

        if data.ndim == 0 or data.dtype.kind not in "fiu":
            skipped.append((name, str(data.dtype) if data.ndim else "scalar"))
            continue
        if not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)

        # Convert to float32 for consistency
        if data.dtype != np.float32:
            data = data.astype(np.float32)

        writer.add_tensor(name, data)
        print(f"  Added tensor: {name} shape={data.shape} dtype={data.dtype}")

    for name, kind in skipped:
        print(f"  Skipped non-tensor entry: {name} ({kind})")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Model saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert SR models to GGUF")
    parser.add_argument("--input", required=True, help="Input PyTorch model (.pth)")
    parser.add_argument("--output", required=True, help="Output GGUF model (.gguf)")
    parser.add_argument("--arch", choices=list(ARCHITECTURE_MAP.keys()),
                        default="realesrgan", help="Model architecture (use 'custom' for generic/unknown)")
    parser.add_argument("--scale", type=int, default=4, help="Scale factor (e.g., 2, 4, 8, 16)")
    parser.add_argument("--in-channels", type=int, default=3, help="Input channels (default: 3)")
    parser.add_argument("--out-channels", type=int, default=3, help="Output channels (default: 3)")
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="Load with weights_only=False (needed for full pickled nn.Module checkpoints; "
        "only use trusted files)",
    )
    args = parser.parse_args()

    arch = ARCHITECTURE_MAP[args.arch]
    convert_model(
        args.input,
        args.output,
        arch,
        args.scale,
        args.in_channels,
        args.out_channels,
        allow_pickle=args.allow_pickle,
    )
    return 0


if __name__ == "__main__":
    exit(main())