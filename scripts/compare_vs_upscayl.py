#!/usr/bin/env python3
"""
Comparação de qualidade e velocidade: upscaler-lib (GGUF/ggml) vs. Upscayl (ncnn).

Mede, para a mesma imagem de entrada:

  upscaler-lib (este projeto)
    - upscale() direto ou tiled (--tile-size auto|<N>)
    - warmup + repetições cronometradas (mediana como número principal)

  Upscayl (upscayl-bin, binário ncnn-vulkan que a GUI do Upscayl usa)
    - executado por subprocesso em cada repetição (inclui startup do processo
      e carregamento do modelo; é o que um uso via CLI realmente custa)
    - usa o mesmo modelo quando há par ncnn disponível (ex.:
      models/realesr-general-x4v3.gguf <-> RealESRGAN_General_x4_v3)
    - alternativamente, --upscayl-image aceita um PNG já gerado pela GUI do
      Upscayl (ex.: assets/foto_upscayl_4x_RealESRGAN_General_x4_v3.png) e
      pula a execução do upscayl-bin

Qualidade (em cima dos PNGs uint8 efetivamente salvos):
  - PSNR e SSIM (janela box 8x8 em luminância) de lib vs. bicúbico,
    Upscayl vs. bicúbico e lib vs. Upscayl (quando as dimensões batem)
  - também salva lib, Upscayl, diff amplificado (x8) e uma tira de recortes
    centrais lado a lado para inspeção visual

Descoberta automática:
  - binário upscayl-bin: PATH, $UPSCAYL_BIN ou dentro de AppImages do Upscayl
    (~/AppImages/upscayl.appimage, ~/Applications, ~/Downloads), extraído para
    ~/.cache/upscayl-compare/ sem precisar instalar nada
  - modelos ncnn (.param + .bin): --upscayl-model-dir, ~/Downloads/custom-models-main/models,
    ~/.inference-ncnn/models e resources/models do AppImage
  - modelo ncnn correspondente ao GGUF é inferido pelo nome (tabela de aliases
    + nome normalizado); se não houver correspondência segura, o Upscayl é
    pulado com aviso e a lista de candidatos (use --upscayl-model para forçar)

Exemplos:
  # Compara com o par Real-ESRGAN general x4v3 (descobre binário/modelo sozinho)
  python3 scripts/compare_vs_upscayl.py \\
      --gguf models/realesr-general-x4v3.gguf --image assets/foto.jpg

  # Compara com um PNG já gerado pela GUI do Upscayl (sem rodar upscayl-bin)
  python3 scripts/compare_vs_upscayl.py \\
      --gguf models/realesr-general-x4v3.gguf --image assets/foto.jpg \\
      --upscayl-image assets/foto_upscayl_4x_RealESRGAN_General_x4_v3.png

  # Modelo ncnn explícito, tiling automático na lib, mais repetições + JSON
  python3 scripts/compare_vs_upscayl.py \\
      --gguf models/4x-UltraSharpV2.gguf --upscayl-model ultrasharp-4x \\
      --tile-size auto --runs 5 --json test_output_compare_upscayl/report.json

Aviso: o upscayl-bin aceita apenas modelos ncnn (.param/.bin). Arquiteturas
do GGUF sem equivalente ncnn (DAT, RealPLKSR etc.) só comparam velocidade se
você apontar um modelo ncnn diferente — nesse caso os números de qualidade
(lib vs. Upscayl) refletem modelos diferentes, não implementações.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

try:
    import upscaler
except Exception as exc:  # biblioteca não compilada / libupscaler.so ausente
    upscaler = None
    _LIB_IMPORT_ERROR = exc
else:
    _LIB_IMPORT_ERROR = None

DEFAULT_GGUF = REPO_ROOT / "models" / "realesr-general-x4v3.gguf"
DEFAULT_IMAGE = REPO_ROOT / "assets" / "foto.jpg"
DEFAULT_OUT_DIR = REPO_ROOT / "test_output_compare_upscayl"

# Nome normalizado do GGUF -> nomes candidatos de modelos ncnn (stem do .param)
UPSCAYL_MODEL_ALIASES = {
    "realesrgeneralx4v3": ["RealESRGAN_General_x4_v3"],
    "realesrgeneralwdnx4v3": ["RealESRGAN_General_WDN_x4_v3"],
    "realesrganx4plus": ["realesrgan-x4plus", "upscayl-standard-4x"],
    "realesrganx4plusanime": ["realesrgan-x4plus-anime", "upscayl-standard-4x"],
    "realesranimevideov3x2": ["realesr-animevideov3-x2"],
    "realesranimevideov3x3": ["realesr-animevideov3-x3"],
    "realesranimevideov3x4": ["realesr-animevideov3-x4", "upscayl-lite-4x"],
    "4xultrasharpv2": ["ultrasharp-4x"],
    "4xultrasharp": ["ultrasharp-4x"],
}

BACKEND_NAMES = {
    "auto": "AUTO",
    "cpu": "CPU",
    "cuda": "CUDA",
    "vulkan": "VULKAN",
    "metal": "METAL",
    "opencl": "OPENCL",
    "sycl": "SYCL",
}
SCALE_MODE_NAMES = {"nearest": "NEAREST", "bilinear": "BILINEAR", "bicubic": "BICUBIC"}


# ---------------------------------------------------------------------------
# Utilidades de binding (ctypes e pybind11 expõem nomes diferentes)
# ---------------------------------------------------------------------------


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _ctx_field(ctx, attr, method, fallback=None):
    """Lê atributo (ctypes) ou chama getter (pybind11) sem quebrar."""
    try:
        value = getattr(ctx, attr)
        if not callable(value):
            return value
    except Exception:
        pass
    try:
        getter = getattr(ctx, method)
        return getter() if callable(getter) else getter
    except Exception:
        pass
    if fallback is not None:
        try:
            return fallback()
        except Exception:
            return None
    return None


def _resolve_enum(module, enum_name, member):
    enum_cls = getattr(module, enum_name)
    return getattr(enum_cls, member)


def _model_type_name(ctx):
    try:
        info = ctx.get_model_info()
        if hasattr(info, "to_dict"):
            d = info.to_dict()
            if d.get("model_type_name"):
                return d["model_type_name"]
        elif isinstance(info, dict) and info.get("model_type_name"):
            return info["model_type_name"]
    except Exception:
        pass
    value = getattr(ctx, "model_type_name", None)
    if value:
        return value
    mt = _ctx_field(ctx, "model_type", "get_model_type")
    if mt is None:
        return "?"
    name_fn = getattr(upscaler, "model_type_name", None)
    if callable(name_fn):
        try:
            return name_fn(mt)
        except Exception:
            pass
    return str(mt)


# ---------------------------------------------------------------------------
# Descoberta do upscayl-bin, AppImage e modelos ncnn
# ---------------------------------------------------------------------------


def _cache_root():
    return Path.home() / ".cache" / "upscayl-compare"


def _appimage_key(appimage: Path) -> str:
    st = appimage.stat()
    tag = hashlib.sha1(f"{appimage.resolve()}-{st.st_size}-{st.st_mtime_ns}".encode()).hexdigest()[
        :12
    ]
    return f"{appimage.stem}-{tag}"


def _find_appimage(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("UPSCAYL_APPIMAGE")
    if env:
        candidates.append(Path(env).expanduser())
    for pattern in (
        "~/AppImages/upscayl.appimage",
        "~/AppImages/*[Uu]pscayl*.AppImage",
        "~/Applications/*[Uu]pscayl*.AppImage",
        "~/Downloads/*[Uu]pscayl*.AppImage",
        "/opt/*[Uu]pscayl*/*.AppImage",
    ):
        candidates.extend(
            Path(p).expanduser() for p in sorted(glob.glob(os.path.expanduser(pattern)))
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _appimage_extract(appimage: Path, pattern: str) -> Path:
    """Extrai `pattern` do AppImage para o cache e retorna o squashfs-root."""
    cache_dir = _cache_root() / _appimage_key(appimage)
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = cache_dir / "squashfs-root"
    proc = subprocess.run(
        [str(appimage), "--appimage-extract", pattern],
        cwd=str(cache_dir),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0 and not root.exists():
        raise RuntimeError(
            f"falha ao extrair {pattern!r} do AppImage {appimage}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return root


def ensure_upscayl_bin(explicit=None, appimage=None):
    """Retorna (caminho do upscayl-bin, descrição da origem) ou (None, motivo)."""
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path, f"--upscayl-bin ({path})"
        return None, f"upscayl-bin não executável em {path}"
    env = os.environ.get("UPSCAYL_BIN")
    if env:
        path = Path(env).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path, f"$UPSCAYL_BIN ({path})"
    found = shutil.which("upscayl-bin")
    if found:
        return Path(found), f"PATH ({found})"
    img = _find_appimage(appimage)
    if img is not None:
        try:
            root = _appimage_extract(img, "resources/bin/upscayl-bin")
            binary = root / "resources" / "bin" / "upscayl-bin"
            if binary.is_file():
                binary.chmod(binary.stat().st_mode | 0o111)
                return binary, f"AppImage {img}"
        except Exception as exc:
            return None, f"AppImage {img} falhou: {exc}"
    return None, (
        "upscayl-bin não encontrado (instale o Upscayl, coloque upscayl-bin no PATH, "
        "defina UPSCAYL_BIN/UPSCAYL_APPIMAGE ou passe --upscayl-bin/--upscayl-appimage)"
    )


def _add_candidates(found, model_dir: Path, source: str):
    """Lista modelos .param com .bin ao lado em model_dir."""
    if not model_dir or not model_dir.is_dir():
        return
    for param in sorted(model_dir.glob("*.param")):
        if param.with_suffix(".bin").is_file():
            found.setdefault(param.stem, {"name": param.stem, "dir": model_dir, "source": source})


def list_upscayl_models(explicit_dirs, appimage=None):
    """Retorna dict nome -> {name, dir, source} de modelos ncnn disponíveis."""
    found = {}
    for d in explicit_dirs or []:
        _add_candidates(found, Path(d).expanduser(), "argumento")
    for d in (
        REPO_ROOT / "models" / "upscayl",
        Path.home() / "Downloads" / "custom-models-main" / "models",
        Path.home() / ".inference-ncnn" / "models",
    ):
        _add_candidates(found, d, "auto")
    img = _find_appimage(appimage)
    if img is not None:
        try:
            root = _appimage_extract(img, "resources/models/*.param")
            model_dir = root / "resources" / "models"
            for param in sorted(model_dir.glob("*.param")):
                name = param.stem
                # Extrai o .bin sob demanda somente se o modelo for escolhido.
                found.setdefault(name, {"name": name, "dir": None, "source": f"AppImage {img}"})
        except Exception:
            pass
    return found


def ensure_upscayl_model(entry, appimage=None):
    """Garante .param/.bin extraídos (AppImage) e retorna o diretório do modelo."""
    if entry["dir"] is not None:
        return Path(entry["dir"])
    img = _find_appimage(appimage)
    if img is None:
        raise RuntimeError(
            f"modelo {entry['name']} vem de AppImage, mas nenhum AppImage foi achado"
        )
    name = entry["name"]
    root = _appimage_extract(img, f"resources/models/{name}.param")
    _appimage_extract(img, f"resources/models/{name}.bin")
    model_dir = root / "resources" / "models"
    if not (model_dir / f"{name}.param").is_file() or not (model_dir / f"{name}.bin").is_file():
        raise RuntimeError(f"AppImage não contém {name}.param/.bin em resources/models")
    return model_dir


def match_upscayl_model(gguf_path: Path, models: dict):
    """Escolhe o modelo ncnn mais provável para o GGUF, ou (None, motivo)."""
    stem_norm = _norm_name(gguf_path.stem)
    aliases = UPSCAYL_MODEL_ALIASES.get(stem_norm, [])
    for alias in aliases:
        for name in models:
            if _norm_name(name) == _norm_name(alias):
                return models[name], "alias"
    for name in models:
        if _norm_name(name) == stem_norm:
            return models[name], "nome exato"
    # Similaridade só como sugestão, nunca escolha automática (evita
    # comparar modelos diferentes sem o usuário perceber).
    best = difflib.get_close_matches(stem_norm, [_norm_name(n) for n in models], n=3, cutoff=0.75)
    names = {_norm_name(n): n for n in models}
    suggestions = ", ".join(names[b] for b in best) if best else ", ".join(sorted(models)[:8])
    return None, (
        f"nenhum modelo ncnn seguro para {gguf_path.name}; "
        f"use --upscayl-model (candidatos: {suggestions or 'nenhum encontrado'})"
    )


# ---------------------------------------------------------------------------
# Entrada sintética e I/O de imagem
# ---------------------------------------------------------------------------


def make_synthetic_image(width, height, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = x / max(width - 1, 1)
    img[..., 1] = y / max(height - 1, 1)
    img[..., 2] = (x + y) / max(width + height - 2, 1)
    noise = rng.random((height, width, 3)).astype(np.float32)
    return np.ascontiguousarray(0.75 * img + 0.25 * noise)


def load_rgb_float(path: Path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    arr /= np.float32(255.0)
    return img.copy(), arr


def normalize_output_shape(out: np.ndarray):
    if out.ndim == 4:
        out = out[0]
    if out.ndim == 2:
        out = out[..., np.newaxis]
    return out


def save_uint8(path: Path, arr_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr_u8.ndim == 2:
        Image.fromarray(arr_u8).save(path)
    elif arr_u8.shape[2] == 1:
        Image.fromarray(arr_u8[..., 0]).save(path)
    elif arr_u8.shape[2] == 4:
        Image.fromarray(arr_u8).save(path)
    else:
        Image.fromarray(arr_u8[..., :3]).save(path)


def float_to_uint8(out: np.ndarray):
    """Mesma convenção do save_image do binding ctypes (clip -> trunc)."""
    clipped = np.clip(out, 0.0, 1.0).astype(np.float32)
    return (clipped * np.float32(255.0)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Métricas: PSNR e SSIM (janela box 8x8 em luminância)
# ---------------------------------------------------------------------------


def _rgb_to_gray(u8: np.ndarray) -> np.ndarray:
    arr = u8.astype(np.float64) / 255.0
    if arr.ndim == 2:
        return arr
    c = arr.shape[2]
    if c == 1:
        return arr[..., 0]
    if c >= 3:
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return arr.mean(axis=2)


def _box_filter(x: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    h, w = x.shape
    s = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)))
    total = (
        s[win : win + h, win : win + w]
        - s[0:h, win : win + w]
        - s[win : win + h, 0:w]
        + s[0:h, 0:w]
    )
    return total / float(win * win)


def psnr_db(a_u8: np.ndarray, b_u8: np.ndarray):
    """PSNR em dB; None se as dimensões diferem; inf se idênticos."""
    if a_u8.shape != b_u8.shape:
        return None
    a = a_u8.astype(np.float64) / 255.0
    b = b_u8.astype(np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10(1.0 / mse))


def ssim(a_u8: np.ndarray, b_u8: np.ndarray, win: int = 8):
    """SSIM (Wang et al., janela box win x win, C1=0.01², C2=0.03²)."""
    if a_u8.shape != b_u8.shape:
        return None
    x = _rgb_to_gray(a_u8)
    y = _rgb_to_gray(b_u8)
    mu_x = _box_filter(x, win)
    mu_y = _box_filter(y, win)
    sigma_x2 = _box_filter(x * x, win) - mu_x * mu_x
    sigma_y2 = _box_filter(y * y, win) - mu_y * mu_y
    sigma_xy = _box_filter(x * y, win) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return float(np.mean(ssim_map))


def _psnr_text(value):
    if value is None:
        return "n/d"
    if math.isinf(value):
        return "∞ (idêntico)"
    return f"{value:.2f}"


def _ssim_text(value):
    return "n/d" if value is None else f"{value:.5f}"


def _psnr_json(value):
    if value is None:
        return None
    if math.isinf(value):
        return "inf"
    return value


def compare_metrics(ref_u8, other_u8):
    metrics = {
        "psnr_db": _psnr_json(psnr_db(ref_u8, other_u8)),
        "ssim": ssim(ref_u8, other_u8),
    }
    return metrics


def bicubic_baseline(input_img: Image.Image, out_w: int, out_h: int):
    resized = input_img.convert("RGB").resize((out_w, out_h), Image.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Execução da biblioteca
# ---------------------------------------------------------------------------


def build_lib_tiling(
    ctx, tile_spec, width, height, overlap, batch_size, pipeline_depth, scale_mode
):
    if tile_spec in (None, "", "0", "none", "off"):
        return None, "direct"
    if str(tile_spec).lower() == "auto":
        cfg = ctx.suggest_tiling(width, height, scale_mode)
        fields = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
        desc = (
            f"auto (tile={fields.get('tile_width', '?')}x{fields.get('tile_height', '?')}, "
            f"overlap={fields.get('tile_overlap', '?')}, batch={fields.get('batch_size', '?')}, "
            f"depth={fields.get('pipeline_depth', '?')})"
        )
        return cfg, desc
    try:
        tile = int(tile_spec)
    except ValueError:
        raise SystemExit(f"--tile-size inválido: {tile_spec!r} (use 0, auto ou um inteiro)")
    if tile <= 0:
        return None, "direct"
    cfg = upscaler.TilingConfig(
        tile_width=tile,
        tile_height=tile,
        tile_overlap=overlap,
        batch_size=batch_size,
        pipeline_depth=pipeline_depth,
    )
    desc = f"manual (tile={tile}x{tile}, overlap={overlap}, batch={batch_size}, depth={pipeline_depth})"
    return cfg, desc


def run_lib(image_float, ctx, scale_mode, tiling_cfg, warmup, runs):
    def once():
        if tiling_cfg is None:
            return ctx.upscale(image_float, scale_mode)
        return ctx.upscale_with_options(image_float, scale_mode=scale_mode, tiling=tiling_cfg)

    for _ in range(warmup):
        once()
    times = []
    out = None
    for _ in range(runs):
        start = time.perf_counter()
        out = once()
        times.append((time.perf_counter() - start) * 1000.0)
    return normalize_output_shape(out), times


# ---------------------------------------------------------------------------
# Execução do Upscayl (upscayl-bin)
# ---------------------------------------------------------------------------


def run_upscayl(
    upscayl_bin,
    input_path,
    out_path,
    model_dir,
    model_name,
    scale,
    tile,
    gpu,
    warmup,
    runs,
    verbose=False,
    timeout=600,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(upscayl_bin),
        "-i",
        str(input_path),
        "-o",
        str(out_path),
        "-z",
        str(scale),
        "-s",
        str(scale),
        "-m",
        str(model_dir),
        "-n",
        str(model_name),
        "-f",
        "png",
    ]
    if tile and int(tile) > 0:
        cmd.extend(["-t", str(int(tile))])
    if gpu is not None and int(gpu) >= 0:
        cmd.extend(["-g", str(int(gpu))])
    if verbose:
        cmd.append("-v")

    def once():
        if out_path.exists():
            out_path.unlink()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not out_path.exists():
            tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-8:])
            raise RuntimeError(f"upscayl-bin falhou (rc={proc.returncode}): {tail}")

    for _ in range(warmup):
        once()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        once()
        times.append((time.perf_counter() - start) * 1000.0)
    return out_path, times, cmd


# ---------------------------------------------------------------------------
# Tira de recortes para inspeção visual
# ---------------------------------------------------------------------------


def make_crop_sheet(crops, path: Path, crop_size: int, label_height: int = 22):
    """crops: lista de (label, arr_u8 HWC RGB). Recorta o centro e empilha."""
    prepared = []
    for label, arr in crops:
        if arr is None:
            continue
        if arr.ndim == 2:
            arr = np.repeat(arr[..., np.newaxis], 3, axis=2)
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        if arr.shape[2] > 3:
            arr = arr[..., :3]
        h, w = arr.shape[:2]
        size = min(crop_size, h, w)
        y0 = max((h - size) // 2, 0)
        x0 = max((w - size) // 2, 0)
        crop = arr[y0 : y0 + size, x0 : x0 + size]
        tile = Image.new("RGB", (size, size + label_height), (24, 24, 24))
        tile.paste(Image.fromarray(crop), (0, label_height))
        draw = ImageDraw.Draw(tile)
        draw.text((6, 4), label, fill=(235, 235, 235))
        prepared.append(tile)
    if not prepared:
        return False
    total_w = sum(t.width for t in prepared)
    sheet = Image.new("RGB", (total_w, max(t.height for t in prepared)), (24, 24, 24))
    x = 0
    for tile in prepared:
        sheet.paste(tile, (x, 0))
        x += tile.width
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compara upscaler-lib (GGUF) com Upscayl (upscayl-bin/ncnn): tempo e qualidade.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = parser.add_argument_group("entrada e modelo")
    src.add_argument(
        "--image", action="append", help="imagem de entrada (repetível; padrão: assets/foto.jpg)"
    )
    src.add_argument(
        "--gguf", help=f"modelo GGUF (padrão: {DEFAULT_GGUF.relative_to(REPO_ROOT)} se existir)"
    )
    src.add_argument(
        "--width",
        type=int,
        default=None,
        help="largura da imagem sintética (passar --width/--height ativa o modo sintético; padrão 256)",
    )
    src.add_argument(
        "--height",
        type=int,
        default=None,
        help="altura da imagem sintética (passar --width/--height ativa o modo sintético; padrão 256)",
    )
    src.add_argument("--seed", type=int, default=0, help="seed da imagem sintética")

    lib = parser.add_argument_group("upscaler-lib")
    lib.add_argument("--backend", choices=sorted(BACKEND_NAMES), default="auto")
    lib.add_argument("--device-id", type=int, default=-1)
    lib.add_argument("--scale-mode", choices=sorted(SCALE_MODE_NAMES), default="bicubic")
    lib.add_argument(
        "--tile-size", default="0", help="0=direct, auto=suggest_tiling, ou inteiro (ex.: 512)"
    )
    lib.add_argument("--tile-overlap", type=int, default=32)
    lib.add_argument("--batch-size", type=int, default=1)
    lib.add_argument("--pipeline-depth", type=int, default=2)
    lib.add_argument(
        "--warmup", type=int, default=1, help="execuções de aquecimento (lib e upscayl)"
    )
    lib.add_argument("--runs", type=int, default=3, help="repetições cronometradas")

    upc = parser.add_argument_group("Upscayl")
    upc.add_argument(
        "--no-upscayl",
        action="store_true",
        help="não executa o upscayl-bin (só lib + métricas básicas)",
    )
    upc.add_argument(
        "--require-upscayl", action="store_true", help="falha (exit 1) se o Upscayl não puder rodar"
    )
    upc.add_argument("--upscayl-bin", help="caminho do upscayl-bin")
    upc.add_argument(
        "--upscayl-appimage", help="AppImage do Upscayl (extração automática do binário/modelos)"
    )
    upc.add_argument(
        "--upscayl-model", help="nome do modelo ncnn (stem do .param); padrão: inferido do GGUF"
    )
    upc.add_argument(
        "--upscayl-model-scale",
        type=int,
        default=None,
        help="escala do modelo ncnn (padrão: escala do GGUF)",
    )
    upc.add_argument(
        "--upscayl-model-dir", action="append", help="diretório(s) com modelos ncnn (.param+.bin)"
    )
    upc.add_argument("--upscayl-image", help="PNG já gerado pela GUI do Upscayl (pula upscayl-bin)")
    upc.add_argument("--upscayl-tile", type=int, default=0, help="tile do upscayl-bin (0=auto)")
    upc.add_argument(
        "--upscayl-gpu", type=int, default=None, help="GPU id do upscayl-bin (padrão: auto)"
    )
    upc.add_argument("--upscayl-timeout", type=int, default=600, help="timeout por execução (s)")
    upc.add_argument("--upscayl-verbose", action="store_true")

    out = parser.add_argument_group("saída")
    out.add_argument(
        "--out-dir", default=str(DEFAULT_OUT_DIR), help="diretório de saída (PNGs/recortes)"
    )
    out.add_argument("--json", help="salva relatório JSON neste caminho")
    out.add_argument(
        "--crop-size", type=int, default=512, help="tamanho do recorte central na tira comparativa"
    )
    out.add_argument("--no-sheet", action="store_true", help="não gera a tira de recortes")
    return parser.parse_args(argv)


def _resolve_image_inputs(args, out_dir):
    paths = []
    for item in args.image or []:
        p = Path(item).expanduser()
        if not p.is_file():
            raise SystemExit(f"imagem não encontrada: {item}")
        paths.append(p)
    if paths:
        return paths
    synthetic_requested = args.width is not None or args.height is not None
    if not synthetic_requested and DEFAULT_IMAGE.is_file():
        return [DEFAULT_IMAGE]
    width = args.width if args.width is not None else 256
    height = args.height if args.height is not None else 256
    if width <= 0 or height <= 0:
        raise SystemExit("--width/--height devem ser positivos")
    # Upscayl precisa de um arquivo de entrada: salva a sintética no out-dir.
    synth_path = out_dir / f"synthetic_{width}x{height}_seed{args.seed}.png"
    save_uint8(synth_path, float_to_uint8(make_synthetic_image(width, height, args.seed)))
    return [synth_path]


def _resolve_gguf(args):
    if args.gguf:
        path = Path(args.gguf).expanduser()
    elif DEFAULT_GGUF.is_file():
        path = DEFAULT_GGUF
    elif (REPO_ROOT / "build" / "test_model.gguf").is_file():
        path = REPO_ROOT / "build" / "test_model.gguf"
    else:
        raise SystemExit(
            "nenhum GGUF encontrado: passe --gguf (ex.: models/realesr-general-x4v3.gguf) "
            "ou gere build/test_model.gguf com examples/create_test_model"
        )
    if not path.is_file():
        raise SystemExit(f"modelo GGUF não encontrado: {path}")
    return path


def main(argv=None):
    args = parse_args(argv)
    if upscaler is None:
        print(
            f"ERRO: não foi possível importar `upscaler` ({_LIB_IMPORT_ERROR}).\n"
            "Compile o projeto (cmake --build build) e rode com python3 do sistema.",
            file=sys.stderr,
        )
        return 1
    if args.runs < 1:
        raise SystemExit("--runs deve ser >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup deve ser >= 0")

    gguf_path = _resolve_gguf(args)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths = _resolve_image_inputs(args, out_dir)
    if args.upscayl_image and len(image_paths) > 1:
        raise SystemExit(
            "--upscayl-image só pode ser usado com uma única imagem de entrada "
            f"(recebidas {len(image_paths)}): a mesma imagem do Upscayl seria "
            "comparada com as saídas de entradas diferentes."
        )

    # Contexto da biblioteca
    backend_enum = _resolve_enum(upscaler, "BackendType", BACKEND_NAMES[args.backend])
    scale_mode_enum = _resolve_enum(upscaler, "ScaleMode", SCALE_MODE_NAMES[args.scale_mode])
    try:
        ctx = upscaler.Context()
        ctx.load_model(str(gguf_path), backend_enum, args.device_id)
    except Exception as exc:
        print(f"ERRO ao carregar {gguf_path}: {exc}", file=sys.stderr)
        return 1

    lib_model_type = _model_type_name(ctx)
    lib_backend_name = _ctx_field(ctx, "backend_name", "get_backend_name", fallback=lambda: "?")
    lib_scale = int(_ctx_field(ctx, "scale_factor", "get_scale_factor", fallback=lambda: 1) or 1)

    # Planejamento do Upscayl
    upscayl_plan = {
        "mode": "skip",
        "reason": None,
        "bin": None,
        "bin_source": None,
        "model_name": None,
        "model_dir": None,
        "model_source": None,
        "model_scale": None,
        "given_image": None,
    }
    if args.no_upscayl:
        upscayl_plan["reason"] = "--no-upscayl"
    elif args.upscayl_image:
        given = Path(args.upscayl_image).expanduser()
        if not given.is_file():
            upscayl_plan["reason"] = f"--upscayl-image não encontrada: {given}"
        else:
            upscayl_plan["mode"] = "given_image"
            upscayl_plan["given_image"] = given
    else:
        upscayl_bin, bin_source = ensure_upscayl_bin(args.upscayl_bin, args.upscayl_appimage)
        if upscayl_bin is None:
            upscayl_plan["reason"] = bin_source
        else:
            upscayl_plan["bin"] = upscayl_bin
            upscayl_plan["bin_source"] = bin_source
            models = list_upscayl_models(args.upscayl_model_dir, args.upscayl_appimage)
            if args.upscayl_model:
                picked = None
                for name in models:
                    if _norm_name(name) == _norm_name(args.upscayl_model):
                        picked = models[name]
                        break
                if picked is None:
                    # Nome explícito inexistente na descoberta: ainda pode funcionar se
                    # o diretório do modelo foi passado diretamente (o ncnn procura lá).
                    if args.upscayl_model_dir:
                        picked = {
                            "name": args.upscayl_model,
                            "dir": Path(args.upscayl_model_dir[0]).expanduser(),
                            "source": "argumento --upscayl-model",
                        }
                    else:
                        upscayl_plan["reason"] = (
                            f"modelo ncnn {args.upscayl_model!r} não encontrado; "
                            f"disponíveis: {', '.join(sorted(models)[:10]) or 'nenhum'}"
                        )
                if picked is not None:
                    upscayl_plan["model_name"] = picked["name"]
                    upscayl_plan["model_source"] = picked["source"]
                    upscayl_plan["_model_entry"] = picked
            else:
                picked, how = match_upscayl_model(gguf_path, models)
                if picked is None:
                    upscayl_plan["reason"] = how
                else:
                    upscayl_plan["model_name"] = picked["name"]
                    upscayl_plan["model_source"] = f"{picked['source']} ({how})"
                    upscayl_plan["_model_entry"] = picked
            if upscayl_plan.get("_model_entry") is not None:
                try:
                    upscayl_plan["model_dir"] = ensure_upscayl_model(
                        upscayl_plan["_model_entry"], args.upscayl_appimage
                    )
                    upscayl_plan["model_scale"] = (
                        args.upscayl_model_scale
                        if args.upscayl_model_scale is not None
                        else lib_scale
                    )
                    upscayl_plan["mode"] = "run"
                    upscayl_plan["reason"] = None
                except Exception as exc:
                    upscayl_plan["reason"] = f"falha ao preparar modelo ncnn: {exc}"

    if upscayl_plan["mode"] == "skip" and args.require_upscayl:
        print(
            f"ERRO: Upscayl indisponível ({upscayl_plan['reason']}) e --require-upscayl foi passado.",
            file=sys.stderr,
        )
        try:
            ctx.close() if hasattr(ctx, "close") else None
        except Exception:
            pass
        return 1

    print("=" * 94)
    print("Comparação: upscaler-lib (GGUF/ggml) vs. Upscayl (ncnn)")
    print("=" * 94)
    print(f"GGUF          : {gguf_path}")
    print(f"  arquitetura : {lib_model_type} · escala {lib_scale}x · backend {lib_backend_name}")
    if upscayl_plan["mode"] == "run":
        print(f"Upscayl       : {upscayl_plan['bin']} [{upscayl_plan['bin_source']}]")
        print(
            f"  modelo ncnn : {upscayl_plan['model_name']} "
            f"({upscayl_plan['model_source']}, escala {upscayl_plan['model_scale']}x)"
        )
        print(f"  diretório   : {upscayl_plan['model_dir']}")
        if upscayl_plan["model_scale"] != lib_scale:
            print(
                f"  AVISO: escala do modelo ncnn ({upscayl_plan['model_scale']}x) difere da lib "
                f"({lib_scale}x) — a saída do Upscayl terá outro tamanho."
            )
    elif upscayl_plan["mode"] == "given_image":
        print(f"Upscayl       : imagem fornecida {upscayl_plan['given_image']} (sem execução)")
    else:
        print(f"Upscayl       : pulado — {upscayl_plan['reason']}")
    print(f"Tempos        : warmup={args.warmup}, runs={args.runs} (mediana)")
    print()

    records = []
    any_lib_ok = False
    for img_index, img_path in enumerate(image_paths):
        stem = img_path.stem
        print("-" * 94)
        print(f"[{img_index + 1}/{len(image_paths)}] {img_path}")
        try:
            input_img, input_float = load_rgb_float(img_path)
        except Exception as exc:
            print(f"  ERRO ao abrir imagem: {exc}")
            records.append({"input": str(img_path), "status": "error", "error": f"load: {exc}"})
            continue
        in_h, in_w = input_float.shape[:2]
        print(f"  entrada: {in_w}x{in_h} RGB")

        record = {
            "input": str(img_path),
            "input_shape": [in_h, in_w, 3],
            "gguf": str(gguf_path),
            "lib_model_type": lib_model_type,
            "lib_backend": str(lib_backend_name),
            "lib_scale": lib_scale,
            "upscayl_mode": upscayl_plan["mode"],
            "upscayl_model": upscayl_plan["model_name"],
            "upscayl_model_scale": upscayl_plan["model_scale"],
            "lib": None,
            "upscayl": None,
            "metrics": {},
            "status": "error",
        }

        # --- upscaler-lib ---
        lib_u8 = None
        lib_out = None
        try:
            tiling_cfg, tiling_desc = build_lib_tiling(
                ctx,
                args.tile_size,
                in_w,
                in_h,
                args.tile_overlap,
                args.batch_size,
                args.pipeline_depth,
                scale_mode_enum,
            )
            lib_out, lib_times = run_lib(
                input_float, ctx, scale_mode_enum, tiling_cfg, args.warmup, args.runs
            )
            lib_u8 = float_to_uint8(lib_out)
            lib_path = out_dir / f"{stem}_upscaler.png"
            save_uint8(lib_path, lib_u8)
            any_lib_ok = True
            print(
                f"  lib    : {lib_u8.shape[1]}x{lib_u8.shape[0]}x{lib_u8.shape[2]} "
                f"mediana {statistics.median(lib_times):.1f} ms "
                f"(min {min(lib_times):.1f}, max {max(lib_times):.1f}) · tiling {tiling_desc}"
            )
            record["lib"] = {
                "status": "ok",
                "output_path": str(lib_path),
                "shape": [int(v) for v in lib_u8.shape],
                "tiling": tiling_desc,
                "times_ms": lib_times,
                "median_ms": statistics.median(lib_times),
                "mean_ms": statistics.mean(lib_times),
                "min_ms": min(lib_times),
                "max_ms": max(lib_times),
                "size_bytes": lib_path.stat().st_size,
            }
        except Exception as exc:
            print(f"  lib    : ERRO — {type(exc).__name__}: {exc}")
            record["lib"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        # --- Upscayl ---
        upc_u8 = None
        upc_record = None
        upc_a = None
        if upscayl_plan["mode"] == "run":
            upc_path = out_dir / f"{stem}_upscayl.png"
            try:
                _, upc_times, cmd = run_upscayl(
                    upscayl_plan["bin"],
                    img_path,
                    upc_path,
                    upscayl_plan["model_dir"],
                    upscayl_plan["model_name"],
                    upscayl_plan["model_scale"],
                    args.upscayl_tile,
                    args.upscayl_gpu,
                    args.warmup,
                    args.runs,
                    verbose=args.upscayl_verbose,
                    timeout=args.upscayl_timeout,
                )
                upc_a = np.asarray(Image.open(upc_path).convert("RGB"), dtype=np.uint8)
                upc_u8 = upc_a
                if lib_out is not None and upc_a.shape[:2] != lib_u8.shape[:2]:
                    # Se o upscayl-bin não gerou o tamanho esperado (ex.: -s diferente),
                    # tenta redimensionar? Não: reporta honestamente a divergência.
                    pass
                print(
                    f"  upscayl: {upc_a.shape[1]}x{upc_a.shape[0]}x{upc_a.shape[2]} "
                    f"mediana {statistics.median(upc_times):.1f} ms "
                    f"(min {min(upc_times):.1f}, max {max(upc_times):.1f}) · processo completo"
                )
                upc_record = {
                    "status": "ok",
                    "source": "upscayl-bin",
                    "output_path": str(upc_path),
                    "shape": [int(v) for v in upc_a.shape],
                    "command": [str(c) for c in cmd],
                    "times_ms": upc_times,
                    "median_ms": statistics.median(upc_times),
                    "mean_ms": statistics.mean(upc_times),
                    "min_ms": min(upc_times),
                    "max_ms": max(upc_times),
                    "size_bytes": upc_path.stat().st_size,
                }
            except Exception as exc:
                print(f"  upscayl: ERRO — {type(exc).__name__}: {exc}")
                upc_record = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        elif upscayl_plan["mode"] == "given_image":
            given = upscayl_plan["given_image"]
            try:
                given_img = Image.open(given).convert("RGB")
                upc_a = np.asarray(given_img, dtype=np.uint8)
                upc_u8 = upc_a
                print(
                    f"  upscayl: imagem fornecida {given.name} "
                    f"({upc_a.shape[1]}x{upc_a.shape[0]}x{upc_a.shape[2]}, sem tempo medido)"
                )
                upc_record = {
                    "status": "ok",
                    "source": "given_image",
                    "output_path": str(given),
                    "shape": [int(v) for v in upc_a.shape],
                    "times_ms": None,
                    "median_ms": None,
                    "size_bytes": Path(given).stat().st_size,
                }
            except Exception as exc:
                print(f"  upscayl: ERRO ao abrir --upscayl-image — {exc}")
                upc_record = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

        record["upscayl"] = upc_record

        # --- Métricas ---
        metrics = {}
        if lib_u8 is not None:
            bicuc_lib = bicubic_baseline(input_img, lib_u8.shape[1], lib_u8.shape[0])
            metrics["lib_vs_bicubic"] = compare_metrics(bicuc_lib, lib_u8)
        else:
            bicuc_lib = None
        bicuc_upc = None
        if upc_u8 is not None:
            if bicuc_lib is not None and upc_u8.shape == lib_u8.shape:
                bicuc_upc = bicuc_lib
            else:
                bicuc_upc = bicubic_baseline(input_img, upc_u8.shape[1], upc_u8.shape[0])
            metrics["upscayl_vs_bicubic"] = compare_metrics(bicuc_upc, upc_u8)
        if lib_u8 is not None and upc_u8 is not None:
            if lib_u8.shape == upc_u8.shape:
                metrics["lib_vs_upscayl"] = compare_metrics(upc_u8, lib_u8)
            else:
                metrics["lib_vs_upscayl"] = {
                    "status": "shape_mismatch",
                    "lib_shape": [int(v) for v in lib_u8.shape],
                    "upscayl_shape": [int(v) for v in upc_u8.shape],
                }
                print(
                    f"  AVISO: dimensões diferentes (lib {lib_u8.shape[1]}x{lib_u8.shape[0]} "
                    f"vs upscayl {upc_u8.shape[1]}x{upc_u8.shape[0]}) — métricas diretas puladas."
                )
        record["metrics"] = metrics

        # --- Diff e tira de recortes ---
        if lib_u8 is not None and upc_u8 is not None and lib_u8.shape == upc_u8.shape:
            diff = np.abs(lib_u8.astype(np.int16) - upc_u8.astype(np.int16))
            diff_u8 = np.clip(diff * 8, 0, 255).astype(np.uint8)
            diff_path = out_dir / f"{stem}_diff_x8.png"
            save_uint8(diff_path, diff_u8)
            print(f"  diff   : {diff_path} (|lib - upscayl| × 8; máx={int(diff.max())})")
            record["diff_path"] = str(diff_path)
        if not args.no_sheet and lib_u8 is not None:
            crops = [("upscaler-lib", lib_u8)]
            if upc_u8 is not None:
                crops.append(("Upscayl", upc_u8))
            if bicuc_lib is not None:
                crops.append(("Bicubic", bicuc_lib))
            sheet_path = out_dir / f"{stem}_crops.png"
            try:
                if make_crop_sheet(crops, sheet_path, args.crop_size):
                    print(f"  recortes: {sheet_path} (centro {args.crop_size}px lado a lado)")
                    record["crops_path"] = str(sheet_path)
            except Exception as exc:
                print(f"  recortes: falhou ({exc})")

        # --- Resumo de qualidade/tempo ---
        print("  qualidade:")
        header = f"    {'comparação':26s} {'PSNR':>14s} {'SSIM':>12s}"
        print(header)
        rows = [
            ("lib vs bicúbico", metrics.get("lib_vs_bicubic")),
            ("Upscayl vs bicúbico", metrics.get("upscayl_vs_bicubic")),
        ]
        if "lib_vs_upscayl" in metrics:
            if metrics["lib_vs_upscayl"].get("status") == "shape_mismatch":
                rows.append(("lib vs Upscayl", {"psnr_db": None, "ssim": None}))
            else:
                rows.append(("lib vs Upscayl", metrics["lib_vs_upscayl"]))
        for label, m in rows:
            if m is None:
                continue
            print(
                f"    {label:26s} {_psnr_text(m.get('psnr_db')):>14s} {_ssim_text(m.get('ssim')):>12s}"
            )

        lib_rec = record["lib"]
        if (
            upc_record is not None
            and upc_record.get("status") == "ok"
            and upc_record.get("median_ms")
            and lib_rec
            and lib_rec.get("status") == "ok"
            and lib_rec.get("median_ms")
        ):
            ratio = upc_record["median_ms"] / lib_rec["median_ms"]
            if ratio >= 1.0:
                verdict = f"lib é {ratio:.2f}x mais rápida"
            else:
                verdict = f"lib é {1.0 / ratio:.2f}x mais lenta"
            print(
                f"  velocidade: lib {lib_rec['median_ms']:.1f} ms vs "
                f"upscayl {upc_record['median_ms']:.1f} ms → {verdict} "
                "(upscayl inclui startup do processo)"
            )
            record["speedup_vs_upscayl"] = ratio

        record["status"] = "ok" if lib_rec and lib_rec.get("status") == "ok" else "error"
        records.append(record)
        print()

    # --- Resumo geral ---
    print("=" * 94)
    print("Resumo")
    print("=" * 94)
    for rec in records:
        if rec.get("status") != "ok":
            print(f"  {rec['input']}: ERRO")
            continue
        lib = rec["lib"]
        upc = rec.get("upscayl") or {}
        line = f"  {Path(rec['input']).name}: lib {lib['median_ms']:.1f} ms"
        if upc.get("status") == "ok" and upc.get("median_ms"):
            line += f" · upscayl {upc['median_ms']:.1f} ms (lib {rec.get('speedup_vs_upscayl', 0):.2f}x)"
        m = rec["metrics"].get("lib_vs_upscayl")
        if m and m.get("psnr_db") is not None:
            line += f" · lib vs upscayl PSNR {_psnr_text(m['psnr_db'])} dB, SSIM {_ssim_text(m['ssim'])}"
        print(line)
    print(f"\nSaídas em: {out_dir}")
    print(
        "Obs.: tempos do Upscayl incluem startup do processo e carregamento do modelo em cada chamada."
    )

    if args.json:
        payload = {
            "metadata": {
                "gguf": str(gguf_path),
                "lib_model_type": lib_model_type,
                "lib_backend": str(lib_backend_name),
                "lib_scale": lib_scale,
                "backend_arg": args.backend,
                "scale_mode": args.scale_mode,
                "tile_size": args.tile_size,
                "warmup": args.warmup,
                "runs": args.runs,
                "upscayl": {
                    "mode": upscayl_plan["mode"],
                    "reason": upscayl_plan["reason"],
                    "bin": str(upscayl_plan["bin"]) if upscayl_plan["bin"] else None,
                    "bin_source": upscayl_plan["bin_source"],
                    "model_name": upscayl_plan["model_name"],
                    "model_source": upscayl_plan["model_source"],
                    "model_scale": upscayl_plan["model_scale"],
                    "given_image": (
                        str(upscayl_plan["given_image"]) if upscayl_plan["given_image"] else None
                    ),
                    "tile": args.upscayl_tile,
                },
            },
            "images": records,
        }
        json_path = Path(args.json).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"JSON salvo em: {json_path}")

    try:
        ctx.close() if hasattr(ctx, "close") else None
    except Exception:
        pass
    if args.require_upscayl and upscayl_plan["mode"] in ("run", "given_image"):
        if not any((rec.get("upscayl") or {}).get("status") == "ok" for rec in records):
            print(
                "ERRO: --require-upscayl foi passado, mas o Upscayl não rodou "
                "com sucesso em nenhuma imagem.",
                file=sys.stderr,
            )
            return 1
    return 0 if any_lib_ok else 1


if __name__ == "__main__":
    sys.exit(main())
