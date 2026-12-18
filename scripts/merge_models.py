"""Average two checkpoints tensor-wise and save the merged model.

Note: this averages *weights*, which does not average the networks'
functions (independent hidden units live in unrelated permutations).
For blended output use the Python bindings' ``upscale_blended`` instead.
"""

import argparse

import torch

_SAFETENSORS_SUFFIX = ".safetensors"


def load_checkpoint(path: str) -> dict:
    """Load a checkpoint by suffix: safetensors for .safetensors, torch otherwise."""
    if path.endswith(_SAFETENSORS_SUFFIX):
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(state: dict, path: str) -> None:
    """Save in the format implied by the destination suffix."""
    if path.endswith(_SAFETENSORS_SUFFIX):
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in state.items()}, path)
    else:
        torch.save(state, path)


def merge(model_a: dict, model_b: dict, alpha: float) -> dict:
    if model_a.keys() != model_b.keys():
        raise ValueError("Os modelos possuem parâmetros diferentes!")

    merged = {}
    for key in model_a:
        weight_a = model_a[key]
        weight_b = model_b[key]

        if weight_a.shape != weight_b.shape:
            raise ValueError(f"Dimensão incompatível: {key}")

        if torch.is_floating_point(weight_a):
            merged[key] = torch.lerp(weight_a.float(), weight_b.float(), alpha).to(weight_a.dtype)
        else:
            merged[key] = weight_a.clone()
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", default="models/4xRealWebPhoto_v4_dat2.safetensors")
    parser.add_argument("--model-b", default="models/model_merged.pth")
    parser.add_argument("--output", default="models/model_merged_out.pth")
    parser.add_argument("--alpha", type=float, default=0.2, help="Weight of model B in [0, 1]")
    args = parser.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be in [0, 1]")

    # Carregar checkpoints
    model_a = load_checkpoint(args.model_a)
    model_b = load_checkpoint(args.model_b)

    # Contar camadas com pesos
    layers_a = sum(1 for key in model_a if key.endswith(".weight"))
    layers_b = sum(1 for key in model_b if key.endswith(".weight"))

    print(f"Modelo A: {layers_a} camadas")
    print(f"Modelo B: {layers_b} camadas")

    print(f"Tensores no modelo A: {len(model_a)}")
    print(f"Tensores no modelo B: {len(model_b)}")

    merged = merge(model_a, model_b, args.alpha)

    # Salvar modelo combinado
    save_checkpoint(merged, args.output)

    print(f"Merge concluído! Alpha: {args.alpha}")


if __name__ == "__main__":
    main()
