#!/usr/bin/env python3
"""
Benchmark de velocidade: PyTorch vs. biblioteca upscaler (ggml).

Mede, com a mesma imagem de entrada e a mesma metodologia (warmup +
repeticões cronometradas, mediana como número principal):

  PyTorch (referência, quando o .pth é suportado)
    - direct            forward completo, batch de entrada N = 1, 2, 4...
    - tiled manual      loop de tiles com overlap em PyTorch (N = 1)

  Biblioteca upscaler (.gguf)
    - direct            ctx.upscale(), batch de entrada N = 1, 2, 4...
    - async (opcional)  upscale_async() + wait(), N = 1
    - tiled manual      tile/overlap fixos, batch_size=1, depth=2
    - tiled auto        TilingConfig vinda de ctx.suggest_tiling(W, H)
    - tiled auto tile=0 tile_width/height = 0 (C++ resolve via suggest)
    - tiled batch       batch de entrada N com tiling manual
    - tiled batch_size  batch_size de submissão = 1, 2, 4... (tiles)
    - tiled depth       pipeline_depth = 1, 2, 4 (async real por slot)

Antes de cronometrar, roda um check de equivalência (imagem pequena):
PyTorch e biblioteca diretos devem produzir a mesma saída. Se o diff for
grande, o script avisa que os tempos podem não ser comparáveis (modelos
diferentes) — linhas com erro (ex.: geometria que excede o limite atual de
tamanhos de tile) são reportadas como erro sem abortar o benchmark.

Arquitetura PyTorch suportada: SRVGGCompact inferido do state_dict
(`body.<i>.weight` = conv/PReLU sequencial terminando em conv para
C*scale² + PixelShuffle), que é o layout usado por
`models/realesr-general-x4v3.pth` e reproduz a semântica da biblioteca
(shuffle + residual global nearest aplicados em `convert.cpp`). Um
checkpoint que seja um `nn.Module` picklado também é aceito. Para outras
arquiteturas (RRDB canônico, DAT, RealPLKSR...) o lado PyTorch é pulado
com aviso e só a biblioteca é medida.

Exemplos:
  # Padrão sem modelo: models/4x-UltraSharpV2.gguf (DAT), só biblioteca
  # (não há .pth de referência para DAT, então o PyTorch é pulado)
  python3 scripts/benchmark_vs_pytorch.py --quick

  # Real-ESRGAN general: torch (venv) vs biblioteca, modo rápido
  .venv/bin/python scripts/benchmark_vs_pytorch.py \\
      --pth models/realesr-general-x4v3.pth \\
      --gguf models/realesr-general-x4v3.gguf --quick

  # Só biblioteca em Vulkan, imagem 1024x1024
  .venv/bin/python scripts/benchmark_vs_pytorch.py \\
      --gguf models/4x-UltraSharpV2.gguf --backend vulkan \\
      --width 1024 --height 1024 --runs 5

  # Só biblioteca com o python do sistema (sem torch instalado)
  python3 scripts/benchmark_vs_pytorch.py --gguf build/test_model.gguf --quick

Dica: defina UPSCALER_PROFILE=1 para ver o breakdown por etapa
(build/galloc/compute/download/stitch) de cada chamada da biblioteca.
A primeira chamada tiled constrói os grafos de tile (cache no contexto);
o warmup do benchmark absorve esse custo.

Aviso de tempo: modelos reais na CPU da biblioteca podem levar dezenas de
segundos por chamada (ex.: SRVGG 256x256 CPU ≈ 20 s/chamada medidos).
Para explorar com rapidez use --quick, imagem menor (--width/--height)
e --backend vulkan/cuda quando disponível.
"""

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
# The `upscaler` package lives in bindings/python (not at the repo root).
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # torch é opcional: sem ele, mede só a biblioteca
    torch = None
    nn = None
    F = None

try:
    import upscaler as upscaler
except Exception as exc:  # biblioteca não compilada / libupscaler.so ausente
    upscaler = None
    _LIB_IMPORT_ERROR = exc
else:
    _LIB_IMPORT_ERROR = None


# ---------------------------------------------------------------------------
# Serialização de TilingConfig (pybind11 expõe atributos; ctypes tem to_dict)
# ---------------------------------------------------------------------------


def tiling_to_dict(cfg):
    """TilingConfig -> dict, funcionando com os dois bindings.

    O TilingConfig do pybind11 não tem to_dict() (só atributos), então
    montamos o dicionário a partir dos campos com fallback via getattr.
    """
    if cfg is None:
        return None
    to_dict = getattr(cfg, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return {
        "tile_width": int(getattr(cfg, "tile_width", 0)),
        "tile_height": int(getattr(cfg, "tile_height", 0)),
        "tile_overlap": int(getattr(cfg, "tile_overlap", 0)),
        "batch_size": int(getattr(cfg, "batch_size", 1)),
        "pipeline_depth": int(getattr(cfg, "pipeline_depth", 1)),
    }


# ---------------------------------------------------------------------------
# Entradas sintéticas (determinísticas)
# ---------------------------------------------------------------------------


def make_image(width, height, seed=0, channels=3):
    """Imagem float32 [0, 1): gradiente suave + ruído (sem depender de arquivo)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, channels), dtype=np.float32)
    img[..., 0] = x / max(width - 1, 1)
    if channels > 1:
        img[..., 1] = y / max(height - 1, 1)
    if channels > 2:
        img[..., 2] = (x + y) / max(width + height - 2, 1)
    noise = rng.random((height, width, channels)).astype(np.float32)
    return np.ascontiguousarray(0.75 * img + 0.25 * noise)


def make_batch(base, n, seed=0):
    """Batch (n, H, W, C) cuja primeira imagem é exatamente `base`."""
    if n == 1:
        return base[np.newaxis, ...]
    rng = np.random.default_rng(seed + 999)
    rest = rng.random((n - 1,) + base.shape).astype(np.float32)
    return np.ascontiguousarray(np.concatenate([base[np.newaxis, ...], rest], axis=0))


# ---------------------------------------------------------------------------
# Referência PyTorch (SRVGGCompact inferido do state_dict)
# ---------------------------------------------------------------------------


class UnsupportedTorchModel(Exception):
    pass


def unwrap_checkpoint(obj):
    """Desembrulha checkpoints {params, params_ema, model, state_dict, ...}."""
    if isinstance(obj, dict):
        for key in ("params_ema", "params", "model", "state_dict", "generator", "g_ema"):
            inner = obj.get(key)
            if isinstance(inner, dict):
                return inner
    return obj


# Base dinâmica: sem torch, a classe nunca é instanciada, mas o módulo
# precisa importar mesmo assim (modo só-biblioteca com o python do sistema).
_SRVGGBase = nn.Module if nn is not None else object


class SRVGGReference(_SRVGGBase):
    """SRVGGCompact montado a partir das formas do state_dict.

    body.<i>.weight 4D = Conv2d, 1D = PReLU por canal; último conv emite
    C_out * scale² canais (packed). Forward reproduz a biblioteca:
    PixelShuffle + residual global com upscale nearest da entrada
    (mesma convenção de `upscaler_store_model_output` em convert.cpp).
    """

    def __init__(self, body_layers, scale):
        super().__init__()
        self.body = nn.Sequential(*body_layers)
        self.scale = scale

    def forward(self, x):
        y = F.pixel_shuffle(self.body(x), self.scale)
        residual = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return y + residual


def build_srvgg(state_dict, scale_hint):
    keys = set(state_dict.keys())
    if not keys or not all(re.fullmatch(r"body\.\d+\.(weight|bias)", k) for k in keys):
        sample = ", ".join(sorted(keys)[:5])
        raise UnsupportedTorchModel(
            "checkpoint não é um SRVGGCompact (esperado body.<i>.weight/bias); "
            f"primeiras chaves: {sample}"
        )
    indices = sorted({int(k.split(".")[1]) for k in keys})
    layers = []
    for i in indices:
        wkey = f"body.{i}.weight"
        if wkey not in state_dict:
            continue
        w = state_dict[wkey]
        bkey = f"body.{i}.bias"
        if w.ndim == 4:
            conv = nn.Conv2d(
                w.shape[1],
                w.shape[0],
                w.shape[2],
                1,
                w.shape[2] // 2,
                bias=bkey in state_dict,
            )
            with torch.no_grad():
                conv.weight.copy_(w)
                if conv.bias is not None:
                    conv.bias.copy_(state_dict[bkey])
            layers.append(conv)
        elif w.ndim == 1:
            prelu = nn.PReLU(w.shape[0])
            with torch.no_grad():
                prelu.weight.copy_(w)
            layers.append(prelu)
        else:
            raise UnsupportedTorchModel(f"tensor inesperado em {wkey}: {tuple(w.shape)}")
    final = layers[-1]
    if not isinstance(final, nn.Conv2d) or final.out_channels % 3 != 0:
        raise UnsupportedTorchModel("última camada de body não é o conv final do SRVGG")
    ratio = final.out_channels // 3
    scale = int(round(ratio**0.5)) if scale_hint is None else scale_hint
    if scale * scale != ratio:
        raise UnsupportedTorchModel(
            f"não foi possível inferir o scale (canais finais={final.out_channels}); use --scale"
        )
    return SRVGGReference(layers, scale), scale


def load_torch_model(pth_path, scale_hint):
    """Retorna (modelo, scale, descrição) ou levanta UnsupportedTorchModel."""
    try:
        # weights_only=True is the safe default (no arbitrary pickle execution).
        obj = torch.load(pth_path, map_location="cpu", weights_only=True)
    except Exception:
        # Some checkpoints pickle a whole nn.Module, which weights_only rejects.
        print(
            f"AVISO: {pth_path} exige unpickling completo (weights_only=False); "
            "só carregue checkpoints em que confia.",
            file=sys.stderr,
        )
        obj = torch.load(pth_path, map_location="cpu", weights_only=False)
    if nn is not None and isinstance(obj, nn.Module):
        model = obj
        with torch.no_grad():
            probe = torch.zeros(1, 3, 8, 8)
            try:
                out = model(probe)
            except Exception as exc:
                raise UnsupportedTorchModel(f"módulo picklado não roda com 3 canais: {exc}")
        scale = out.shape[-1] // 8 if scale_hint is None else scale_hint
        desc = f"nn.Module picklado ({type(model).__name__})"
        return model, scale, desc
    state_dict = unwrap_checkpoint(obj)
    if not isinstance(state_dict, dict):
        raise UnsupportedTorchModel(f"checkpoint inesperado: {type(state_dict)}")
    model, scale = build_srvgg(state_dict, scale_hint)
    n_params = sum(p.numel() for p in model.parameters())
    desc = f"SRVGGCompact inferido ({len(model.body)} camadas, {n_params:,} params)"
    return model, scale, desc


class TorchRunner:
    """Executa o modelo PyTorch em tensores NCHW a partir de arrays HWC."""

    def __init__(self, model, scale, device):
        self.model = model.to(device).eval()
        self.scale = scale
        self.device = device
        first_conv = next((m for m in model.modules() if isinstance(m, nn.Conv2d)), None)
        self.in_channels = first_conv.in_channels if first_conv else 3

    def _to_tensor(self, batch_hwc):
        if self.in_channels == 1 and batch_hwc.shape[-1] > 1:
            gray = batch_hwc.mean(axis=-1, keepdims=True)
            tensor = torch.from_numpy(np.ascontiguousarray(gray))
        else:
            tensor = torch.from_numpy(batch_hwc)
        return tensor.permute(0, 3, 1, 2).to(self.device)

    def _from_tensor(self, tensor):
        return tensor[0].permute(1, 2, 0).detach().cpu().numpy()

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def direct(self, batch_hwc):
        with torch.inference_mode():
            out = self.model(self._to_tensor(batch_hwc))
        self.synchronize()
        if out.ndim == 4:
            return out.permute(0, 2, 3, 1).cpu().numpy()
        return out.cpu().numpy()

    def tiled(self, img_hwc, tile, overlap):
        """Loop manual de tiles (batch=1); stitch last-wins na sobreposição.

        É uma aproximação para fins de timing da técnica de tiling em
        PyTorch — não busca qualidade de costura de produção.
        """
        h, w = img_hwc.shape[:2]
        scale = self.scale
        canvas = np.zeros((h * scale, w * scale, img_hwc.shape[2]), dtype=np.float32)
        step = max(tile - overlap, 1)
        positions_y = list(range(0, h, step))
        positions_x = list(range(0, w, step))
        with torch.inference_mode():
            for y in positions_y:
                for x in positions_x:
                    patch = img_hwc[y : y + tile, x : x + tile]
                    if patch.size == 0:
                        continue
                    tensor = self._to_tensor(patch[np.newaxis, ...])
                    out = self.model(tensor)
                    self.synchronize()
                    out_hwc = self._from_tensor(out)
                    oy, ox = y * scale, x * scale
                    canvas[oy : oy + out_hwc.shape[0], ox : ox + out_hwc.shape[1]] = out_hwc
        return canvas


# ---------------------------------------------------------------------------
# Runner da biblioteca
# ---------------------------------------------------------------------------


class LibRunner:
    def __init__(self, ctx):
        self.ctx = ctx

    def direct(self, batch_hwc):
        return self.ctx.upscale(batch_hwc)

    def direct_async(self, img_hwc):
        self.ctx.upscale_async(img_hwc)
        return self.ctx.wait()

    def tiled(self, data_hwc_or_batch, cfg_fields):
        cfg = upscaler.TilingConfig(
            tile_width=cfg_fields["tile_width"],
            tile_height=cfg_fields["tile_height"],
            tile_overlap=cfg_fields["tile_overlap"],
            batch_size=cfg_fields.get("batch_size", 1),
            pipeline_depth=cfg_fields.get("pipeline_depth", 2),
        )
        return self.ctx.upscale_with_options(data_hwc_or_batch, tiling=cfg)


# ---------------------------------------------------------------------------
# Medição
# ---------------------------------------------------------------------------


def time_fn(fn, warmup, runs, synchronize=None):
    """Roda warmup + runs cronometradas; retorna lista de durações (ms)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        if synchronize is not None:
            synchronize()
        start = time.perf_counter()
        fn()
        if synchronize is not None:
            synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    return times


def summarize(label, engine, config, times, n_images, in_w, in_h):
    median = statistics.median(times)
    mean = statistics.mean(times)
    seconds = median / 1000.0
    return {
        "label": label,
        "engine": engine,
        "config": config,
        "status": "ok",
        "error": None,
        "n_images": n_images,
        "runs": len(times),
        "median_ms": median,
        "mean_ms": mean,
        "min_ms": min(times),
        "max_ms": max(times),
        "images_per_s": (n_images / seconds) if seconds > 0 else float("inf"),
        "mpix_per_s": (n_images * in_w * in_h / 1e6 / seconds) if seconds > 0 else float("inf"),
        "times_ms": times,
    }


def error_row(label, engine, config, exc):
    return {
        "label": label,
        "engine": engine,
        "config": config,
        "status": "error",
        "error": f"{type(exc).__name__}: {exc}",
        "n_images": 0,
        "runs": 0,
        "median_ms": None,
        "mean_ms": None,
        "min_ms": None,
        "max_ms": None,
        "images_per_s": None,
        "mpix_per_s": None,
        "times_ms": [],
    }


class BenchPlan:
    """Coleta linhas evitando configurações duplicadas (ex.: batch=1/depth=2
    repetidos nas varreduras reutilizam a linha manual já medida)."""

    def __init__(self, warmup, runs, width, height):
        self.warmup = warmup
        self.runs = runs
        self.width = width
        self.height = height
        self.rows = []
        self._seen = set()

    def add(self, signature, label, engine, config, fn, n_images, synchronize=None):
        # Dedup pela configuração real (engine + N + parâmetros), não pelo
        # rótulo: batch=1/depth=2 das varreduras reutilizam a linha manual.
        key = (engine, n_images, tuple(sorted((str(k), str(v)) for k, v in config.items())))
        if key in self._seen:
            return
        self._seen.add(key)
        print(f"  ... medindo {label} (warmup={self.warmup}, runs={self.runs})", flush=True)
        try:
            times = time_fn(fn, self.warmup, self.runs, synchronize)
        except Exception as exc:  # uma técnica falhar não aborta o benchmark
            row = error_row(label, engine, config, exc)
            print(f"  [erro] {label}: {row['error']}")
        else:
            row = summarize(label, engine, config, times, n_images, self.width, self.height)
            print(f"  [ok]   {label}: mediana {row['median_ms']:.1f} ms")
        self.rows.append(row)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_int_list(text, name):
    try:
        values = [int(v) for v in str(text).split(",") if v.strip() != ""]
    except ValueError:
        raise SystemExit(
            f"--{name} deve ser uma lista de inteiros, ex.: 1,2,4 (recebido: {text!r})"
        )
    if not values or any(v <= 0 for v in values):
        raise SystemExit(f"--{name} deve conter apenas inteiros positivos (recebido: {text!r})")
    return values


def build_parser():
    p = argparse.ArgumentParser(
        description="Benchmark PyTorch vs biblioteca upscaler (batch, tiling manual/auto, depth).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--gguf",
        help="modelo GGUF da biblioteca (default: <pth>.gguf ao lado do --pth; "
        "sem --pth/--gguf, models/4x-UltraSharpV2.gguf)",
    )
    p.add_argument(
        "--pth", help="modelo PyTorch (.pth) de referência; sem ele, mede só a biblioteca"
    )
    p.add_argument(
        "--scale", type=int, default=None, help="scale do modelo (default: inferido/GGUF)"
    )
    p.add_argument("--width", type=int, default=512, help="largura da imagem de entrada")
    p.add_argument("--height", type=int, default=512, help="altura da imagem de entrada")
    p.add_argument("--seed", type=int, default=0, help="seed da imagem sintética")
    p.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cpu", "cuda", "vulkan", "metal", "opencl", "sycl"],
        help="backend da biblioteca",
    )
    p.add_argument(
        "--torch-device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="dispositivo do PyTorch (auto = cuda se disponível)",
    )
    p.add_argument(
        "--torch-threads", type=int, default=None, help="threads do PyTorch (default: automático)"
    )
    p.add_argument("--warmup", type=int, default=3, help="chamadas de aquecimento por linha")
    p.add_argument("--runs", type=int, default=10, help="repeticões cronometradas por linha")
    p.add_argument("--quick", action="store_true", help="modo rápido: warmup=1, runs=3")
    p.add_argument(
        "--batch-sizes", default="1,2,4", help="lotes de entrada e batch_size de submissão"
    )
    p.add_argument(
        "--tile-sizes", default="256,512", help="tamanhos de tile (quadrados) do tiling manual"
    )
    p.add_argument(
        "--batch-tile-size",
        type=int,
        default=None,
        help="tile das varreduras batch/depth (default: primeiro de --tile-sizes)",
    )
    p.add_argument("--overlap", type=int, default=16, help="overlap dos tiles manuais")
    p.add_argument("--depths", default="1,2,4", help="pipeline_depths da varredura de profundidade")
    p.add_argument(
        "--pipeline-depth", type=int, default=2, help="pipeline_depth das linhas manuais/auto"
    )
    p.add_argument(
        "--check-size", type=int, default=64, help="tamanho da imagem do check de equivalência"
    )
    p.add_argument(
        "--no-equivalence-check", action="store_true", help="pula o check torch vs biblioteca"
    )
    p.add_argument("--skip-torch", action="store_true", help="não mede o PyTorch")
    p.add_argument("--skip-lib", action="store_true", help="não mede a biblioteca")
    p.add_argument(
        "--include-async", action="store_true", help="inclui a linha async (upscale_async + wait)"
    )
    p.add_argument("--json", default=None, help="caminho para salvar os resultados em JSON")
    return p


# Modelo padrão quando nem --gguf nem --pth são informados (DAT 4x, só
# biblioteca: não há referência PyTorch para ele no script).
DEFAULT_GGUF_PATH = REPO_ROOT / "models" / "4x-UltraSharpV2.gguf"


def resolve_gguf(args):
    if args.gguf:
        return Path(args.gguf)
    if args.pth:
        sibling = Path(args.pth).with_suffix(".gguf")
        if sibling.exists():
            return sibling
        # --pth explícito sem GGUF irmão: erro em vez de trocar de modelo.
        return None
    return DEFAULT_GGUF_PATH


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.quick:
        args.warmup = 1
        args.runs = 3
    if args.warmup < 0 or args.runs < 1:
        print("--warmup deve ser >= 0 e --runs >= 1", file=sys.stderr)
        return 2

    batch_sizes = parse_int_list(args.batch_sizes, "batch-sizes")
    tile_sizes = parse_int_list(args.tile_sizes, "tile-sizes")
    depths = parse_int_list(args.depths, "depths")
    if args.overlap < 0 or any(args.overlap >= t for t in tile_sizes):
        print("--overlap deve ser >= 0 e menor que todos os --tile-sizes", file=sys.stderr)
        return 2
    sweep_tile = args.batch_tile_size or tile_sizes[0]
    if args.overlap >= sweep_tile:
        print("--overlap deve ser menor que --batch-tile-size/tiles", file=sys.stderr)
        return 2

    width, height = args.width, args.height
    max_batch = max(batch_sizes)

    # --- biblioteca ---------------------------------------------------------
    lib_runner = None
    lib_ctx = None
    lib_scale = None
    suggested = None
    if not args.skip_lib:
        if upscaler is None:
            print(f"AVISO: biblioteca indisponível ({_LIB_IMPORT_ERROR}); medindo só PyTorch.")
        else:
            gguf_path = resolve_gguf(args)
            if gguf_path is None:
                print("ERRO: informe --gguf (ou um --pth com .gguf irmão).", file=sys.stderr)
                return 2
            if not gguf_path.exists():
                print(f"ERRO: GGUF não encontrado: {gguf_path}", file=sys.stderr)
                print(
                    "O padrão é models/4x-UltraSharpV2.gguf (gitignored: baixe-o "
                    "para models/ ou converta com scripts/convert_model.py); "
                    "alternativa: build/test_model.gguf via examples/create_test_model.",
                    file=sys.stderr,
                )
                return 2
            backend = getattr(upscaler.BackendType, args.backend.upper())
            lib_ctx = upscaler.UpscalerContext()
            try:
                lib_ctx.load_model(str(gguf_path), backend=backend)
            except Exception as exc:
                print(
                    f"ERRO: falha ao carregar {gguf_path}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                print(
                    "Dica: --backend auto/cpu costuma funcionar onde vulkan/cuda não estão disponíveis.",
                    file=sys.stderr,
                )
                return 2
            lib_scale = int(lib_ctx.scale_factor)
            channels = int(lib_ctx.input_channels)
            print(
                f"Biblioteca: {gguf_path} | backend={lib_ctx.backend_name} | "
                f"tipo={lib_ctx.model_type_name} | scale={lib_scale}x | canais={channels}"
            )
            lib_runner = LibRunner(lib_ctx)
            try:
                suggested = lib_ctx.suggest_tiling(width, height)
                print(
                    f"  suggest_tiling({width}x{height}): tile={suggested.tile_width}x"
                    f"{suggested.tile_height} overlap={suggested.tile_overlap} "
                    f"batch_size={suggested.batch_size} depth={suggested.pipeline_depth}"
                )
            except Exception as exc:
                print(f"  AVISO: suggest_tiling falhou ({exc}); linha auto será pulada.")

    # --- imagem-base (precisa do nº de canais da biblioteca, se houver) -----
    channels = int(lib_ctx.input_channels) if lib_ctx is not None else 3
    base = make_image(width, height, seed=args.seed, channels=channels)
    full_batch = make_batch(base, max_batch, seed=args.seed)

    # --- PyTorch -------------------------------------------------------------
    torch_runner = None
    torch_scale = None
    torch_desc = None
    if not args.skip_torch:
        if args.pth is None:
            print("PyTorch: pulado (nenhum --pth informado).")
        elif torch is None:
            print(
                "PyTorch: pulado (torch não importável neste python; "
                "use .venv/bin/python para comparar)."
            )
        else:
            if args.torch_threads:
                torch.set_num_threads(args.torch_threads)
            if args.torch_device == "cuda" and not torch.cuda.is_available():
                print("AVISO: --torch-device cuda, mas CUDA não está disponível; usando CPU.")
                torch_device_name = "cpu"
            elif args.torch_device == "auto":
                torch_device_name = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                torch_device_name = args.torch_device
            scale_hint = args.scale or lib_scale
            try:
                model, torch_scale, torch_desc = load_torch_model(args.pth, scale_hint)
            except Exception as exc:
                print(
                    f"PyTorch: pulado ({type(exc).__name__}: {exc}). "
                    "Apenas a biblioteca será medida."
                )
            else:
                torch_runner = TorchRunner(model, torch_scale, torch.device(torch_device_name))
                print(
                    f"PyTorch: {args.pth} | {torch_desc} | scale={torch_scale}x | "
                    f"device={torch_device_name} | torch {torch.__version__} | "
                    f"threads={torch.get_num_threads()}"
                )

    if lib_runner is None and torch_runner is None:
        print("ERRO: nenhum motor disponível para medir.", file=sys.stderr)
        return 2

    # --- check de equivalência ----------------------------------------------
    equivalence = None
    if lib_runner is not None and torch_runner is not None and not args.no_equivalence_check:
        check_img = make_image(args.check_size, args.check_size, seed=args.seed, channels=channels)
        try:
            lib_out = np.asarray(lib_runner.direct(check_img), dtype=np.float32)
            torch_out = np.asarray(
                torch_runner.direct(check_img[np.newaxis, ...])[0], dtype=np.float32
            )
            if lib_out.shape != torch_out.shape:
                equivalence = {
                    "ok": False,
                    "max_abs_diff": None,
                    "mean_abs_diff": None,
                    "detail": f"shapes diferem: lib {lib_out.shape} vs torch {torch_out.shape}",
                }
                print(
                    f"[equivalência] FALHA de shape: lib {lib_out.shape} vs torch {torch_out.shape}"
                )
            else:
                diff = np.abs(lib_out - torch_out)
                max_diff = float(diff.max())
                ok = max_diff <= 0.05
                equivalence = {
                    "ok": ok,
                    "max_abs_diff": max_diff,
                    "mean_abs_diff": float(diff.mean()),
                    "detail": "",
                }
                verdict = "OK" if ok else "DIVERGE — tempos podem não ser comparáveis"
                print(
                    f"[equivalência] {verdict}: max|diff|={max_diff:.5f} "
                    f"mean|diff|={equivalence['mean_abs_diff']:.5f}"
                )
        except Exception as exc:
            equivalence = {
                "ok": False,
                "max_abs_diff": None,
                "mean_abs_diff": None,
                "detail": f"{type(exc).__name__}: {exc}",
            }
            print(f"[equivalência] não foi possível verificar: {exc}")

    # --- plano de linhas ------------------------------------------------------
    plan = BenchPlan(args.warmup, args.runs, width, height)

    if torch_runner is not None:
        print("\n== PyTorch direto (batch de entrada) ==")
        for n in batch_sizes:
            batch_n = np.ascontiguousarray(full_batch[:n])
            plan.add(
                f"torch/direct/b{n}",
                f"torch:direct batch={n}",
                "torch",
                {"batch_images": n},
                lambda b=batch_n: torch_runner.direct(b),
                n,
                synchronize=torch_runner.synchronize,
            )
        print("\n== PyTorch com tiling manual ==")
        for tile in tile_sizes:
            plan.add(
                f"torch/tiled/{tile}",
                f"torch:tiled tile={tile} ov={args.overlap}",
                "torch",
                {"batch_images": 1, "tile": tile, "overlap": args.overlap},
                lambda t=tile: torch_runner.tiled(base, t, args.overlap),
                1,
                synchronize=torch_runner.synchronize,
            )

    if lib_runner is not None:
        print("\n== Biblioteca direta (batch de entrada) ==")
        for n in batch_sizes:
            batch_n = np.ascontiguousarray(full_batch[:n])
            plan.add(
                f"lib/direct/b{n}",
                f"lib:direct batch={n}",
                "lib",
                {"batch_images": n},
                lambda b=batch_n: lib_runner.direct(b),
                n,
            )
        if args.include_async:
            plan.add(
                "lib/async/b1",
                "lib:async batch=1",
                "lib",
                {"batch_images": 1, "async": True},
                lambda: lib_runner.direct_async(base),
                1,
            )

        print("\n== Biblioteca com tiling manual ==")
        for tile in tile_sizes:
            cfg = {
                "tile_width": tile,
                "tile_height": tile,
                "tile_overlap": args.overlap,
                "batch_size": 1,
                "pipeline_depth": args.pipeline_depth,
            }
            plan.add(
                f"lib/tiled/{tile}",
                f"lib:tiled tile={tile} ov={args.overlap} bs=1 depth={args.pipeline_depth}",
                "lib",
                {"batch_images": 1, **cfg},
                lambda c=cfg: lib_runner.tiled(base, c),
                1,
            )

        if suggested is not None:
            print("\n== Biblioteca com AutoTiling ==")
            cfg_auto = {
                "tile_width": int(suggested.tile_width),
                "tile_height": int(suggested.tile_height),
                "tile_overlap": int(suggested.tile_overlap),
                "batch_size": int(suggested.batch_size),
                "pipeline_depth": int(suggested.pipeline_depth),
            }
            plan.add(
                "lib/tiled/auto-suggest",
                "lib:tiled AUTO (suggest_tiling)",
                "lib",
                {"batch_images": 1, **cfg_auto},
                lambda c=cfg_auto: lib_runner.tiled(base, c),
                1,
            )
            cfg_zero = {
                "tile_width": 0,
                "tile_height": 0,
                "tile_overlap": 0,
                "batch_size": 1,
                "pipeline_depth": args.pipeline_depth,
            }
            plan.add(
                "lib/tiled/auto-zero",
                "lib:tiled AUTO (tile=0)",
                "lib",
                {"batch_images": 1, **cfg_zero},
                lambda c=cfg_zero: lib_runner.tiled(base, c),
                1,
            )

        print("\n== Biblioteca: varreduras (tile da 1ª posição) ==")
        for n in batch_sizes:
            batch_n = np.ascontiguousarray(full_batch[:n])
            cfg = {
                "tile_width": sweep_tile,
                "tile_height": sweep_tile,
                "tile_overlap": args.overlap,
                "batch_size": 1,
                "pipeline_depth": args.pipeline_depth,
            }
            plan.add(
                f"lib/tiled/inputbatch/b{n}",
                f"lib:tiled tile={sweep_tile} batch_images={n}",
                "lib",
                {"batch_images": n, **cfg},
                lambda b=batch_n, c=cfg: lib_runner.tiled(b, c),
                n,
            )
        for bs in batch_sizes:
            cfg = {
                "tile_width": sweep_tile,
                "tile_height": sweep_tile,
                "tile_overlap": args.overlap,
                "batch_size": bs,
                "pipeline_depth": args.pipeline_depth,
            }
            plan.add(
                f"lib/tiled/subbatch/{bs}",
                f"lib:tiled tile={sweep_tile} batch_size={bs}",
                "lib",
                {"batch_images": 1, **cfg},
                lambda c=cfg: lib_runner.tiled(base, c),
                1,
            )
        for depth in depths:
            cfg = {
                "tile_width": sweep_tile,
                "tile_height": sweep_tile,
                "tile_overlap": args.overlap,
                "batch_size": 1,
                "pipeline_depth": depth,
            }
            plan.add(
                f"lib/tiled/depth/{depth}",
                f"lib:tiled tile={sweep_tile} depth={depth}",
                "lib",
                {"batch_images": 1, **cfg},
                lambda c=cfg: lib_runner.tiled(base, c),
                1,
            )

    # --- relatório -------------------------------------------------------------
    baseline = next(
        (r for r in plan.rows if r["label"] == "torch:direct batch=1" and r["status"] == "ok"),
        None,
    ) or next(
        (r for r in plan.rows if r["label"] == "lib:direct batch=1" and r["status"] == "ok"),
        None,
    )
    baseline_name = baseline["label"] if baseline else None

    print("\n" + "=" * 100)
    print(f"Resumo — imagem {width}x{height} (warmup={args.warmup}, runs={args.runs}, mediana)")
    if baseline_name:
        print(f"Baseline de speedup: {baseline_name}")
    header = f"{'linha':52s} {'N':>3s} {'mediana':>10s} {'média':>10s} {'img/s':>9s} {'MPix/s':>9s} {'vs baseline':>11s}"
    print(header)
    print("-" * len(header))
    for row in plan.rows:
        if row["status"] != "ok":
            print(f"{row['label']:52s} erro: {row['error']}")
            continue
        speedup = ""
        if baseline is not None and baseline["median_ms"]:
            speedup = f"{baseline['median_ms'] / row['median_ms']:.2f}x"
        print(
            f"{row['label']:52s} {row['n_images']:3d} {row['median_ms']:9.1f}ms "
            f"{row['mean_ms']:9.1f}ms {row['images_per_s']:9.1f} {row['mpix_per_s']:9.1f} {speedup:>11s}"
        )
    if equivalence is not None and not equivalence["ok"]:
        print(
            "\nAVISO: equivalência torch vs lib falhou — os tempos acima podem "
            "não ser diretamente comparáveis (modelos/saídas diferentes)."
        )
    print("\nDica: UPSCALER_PROFILE=1 mostra build/galloc/compute/download/stitch por chamada.")

    metadata = {
        "width": width,
        "height": height,
        "seed": args.seed,
        "warmup": args.warmup,
        "runs": args.runs,
        "backend": args.backend,
        "lib_backend_name": (lib_ctx.backend_name if lib_ctx is not None else None),
        "lib_model_type": (lib_ctx.model_type_name if lib_ctx is not None else None),
        "lib_scale": lib_scale,
        "torch_scale": torch_scale,
        "torch_desc": torch_desc,
        "torch_version": (torch.__version__ if torch is not None else None),
        "suggested_tiling": tiling_to_dict(suggested),
        "equivalence": equivalence,
        "baseline": baseline_name,
    }
    if args.json:
        payload = {"metadata": metadata, "rows": [{k: v for k, v in r.items()} for r in plan.rows]}
        out_path = Path(args.json)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON salvo em {out_path}")

    if lib_ctx is not None:
        del lib_ctx
    ok_rows = [r for r in plan.rows if r["status"] == "ok"]
    return 0 if ok_rows else 1


if __name__ == "__main__":
    sys.exit(main())
