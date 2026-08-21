# SPDX-License-Identifier: Apache-2.0
"""End-to-end parity: Gemma4 ``adapter`` path vs ``mlx_vlm.Model.__call__``.

The adapter cannot call the mlx-vlm vision tower as a unit: vLLM's Gemma4
processor emits pre-patchified ``pixel_values`` plus ``pixel_position_ids``,
while ``VisionModel.__call__`` takes raw ``(B, 3, H, W)`` images and
patchifies them itself.  ``encode_multimodal`` therefore drives the tower
stage by stage, which is exactly the kind of reimplementation that drifts
silently — so this test feeds *the same pixels* through both paths and
compares logits.

The default checkpoint is an E2B model, whose text backbone carries
per-layer embeddings (PLE); that covers ``call_lm``'s ``per_layer_inputs``
branch, which the larger 26B/31B checkpoints skip entirely.

Scope note: both paths run plain causal attention.  Gemma4's
``use_bidirectional_attention="vision"`` overlay is applied by mlx-vlm only
when the caller passes ``mm_token_type_ids``, and the Metal paged path
cannot express it at all (see ``Gemma4MultimodalAdapter``), so it is out of
scope here rather than silently asserted away.

Marked ``slow`` — opt in with ``pytest -m slow``.  Skips when the model is
not pre-pulled into the HF cache; pre-pull locally with::

    hf download mlx-community/gemma-4-e2b-it-4bit

Override via ``GEMMA4_PARITY_MODEL`` env var.
"""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
from PIL import Image
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal import (
    MultiModalFeatureSpec,
    PlaceholderRange,
    merge_multimodal_embeddings,
)
from vllm_metal.multimodal.gemma4 import Gemma4MultimodalAdapter

MODEL_ID = os.environ.get("GEMMA4_PARITY_MODEL", "mlx-community/gemma-4-e2b-it-4bit")


def _model_available(model_id: str) -> bool:
    """True for a local model directory, or a repo with weights in the cache."""
    if os.path.isdir(model_id):
        return True

    from huggingface_hub import scan_cache_dir
    from huggingface_hub.errors import CacheNotFound

    try:
        info = scan_cache_dir()
    except CacheNotFound:
        return False
    for repo in info.repos:
        if repo.repo_id != model_id:
            continue
        for rev in repo.revisions:
            if rev.size_on_disk > 100 * 1024 * 1024:
                return True
    return False


if not _model_available(MODEL_ID):
    pytest.skip(
        f"{MODEL_ID} not available; pre-pull with `hf download {MODEL_ID}` "
        "or point GEMMA4_PARITY_MODEL at a local model directory",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def loaded():
    from mlx_vlm import load

    model, processor = load(MODEL_ID)
    return model, processor


def _dummy_image() -> Image.Image:
    """Deterministic pixels so parity runs are reproducible."""
    rng = np.random.default_rng(0)
    return Image.fromarray((rng.random((192, 192, 3)) * 255).astype(np.uint8))


def _is_unified(model) -> bool:
    """True for the encoder-free ``gemma4_unified`` composite (12B)."""
    return getattr(model, "vision_tower", None) is None


def _encode_prompt(model, processor, image):
    """Encode 'describe the image' plus ``image`` with mlx-vlm's processor."""
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt = apply_chat_template(
        processor, model.config, "describe the image", num_images=1
    )
    proc = processor(text=[prompt], images=[image], return_tensors="np")
    input_ids = mx.array(np.asarray(proc["input_ids"]))
    pixel_values = mx.array(np.asarray(proc["pixel_values"]))
    position_ids = (
        mx.array(np.asarray(proc["image_position_ids"])).astype(mx.int32)
        if "image_position_ids" in proc
        else None
    )
    return input_ids, pixel_values, position_ids


def _build_image_inputs(model, processor):
    """Encode 'describe the image' + one deterministic dummy image."""
    return _encode_prompt(model, processor, _dummy_image())


def _vllm_image_inputs(model, pixel_values, position_ids):
    """Return the ``(pixel_values, position_ids)`` pair vLLM would supply.

    The unified processor already emits vLLM's patchified layout, so it is
    passed through.  The tower variant's processor emits raw images, which
    this file reconstructs into that same layout.
    """
    if _is_unified(model):
        assert position_ids is not None, "unified processor must emit positions"
        return (
            torch.from_numpy(np.asarray(pixel_values)[0]),
            torch.from_numpy(np.asarray(position_ids)[0]),
        )
    return _to_vllm_processor_format(pixel_values, model.vision_tower)


def _reference_image_features(model, pixel_values, position_ids) -> mx.array:
    """Image features straight from mlx-vlm, bypassing the adapter."""
    if _is_unified(model):
        features = model.get_image_features(pixel_values, position_ids)
    else:
        features = model.embed_vision(model.vision_tower(pixel_values))[0]
    mx.eval(features)
    return features


def _load_vllm_asset(name: str, ext: str) -> Image.Image:
    """Fetch one of vLLM's public vision assets, skipping when offline."""
    from vllm.assets.image import ImageAsset

    try:
        return ImageAsset(name).pil_image_ext(ext).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any transport failure means skip
        pytest.skip(f"vLLM asset {name!r} unavailable ({type(exc).__name__}): {exc}")


def _to_vllm_processor_format(
    pixel_values: mx.array, tower: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw ``(1, 3, H, W)`` pixels into vLLM's Gemma4 image inputs.

    Mirrors the HF Gemma4 image processor: patchify to
    ``(patches, patch_size**2 * 3)``, emit ``(x, y)`` per patch, then pad
    to the tower's patch budget with ``(-1, -1)`` position rows.  The
    rescale ``2 * (x - 0.5)`` is NOT applied here — the patch embedder
    does it — so the values stay in the processor's ``[0, 1]`` range.
    """
    patch = int(tower.patch_size)
    pixels_np = np.asarray(pixel_values)
    _, channels, height, width = pixels_np.shape
    grid_h, grid_w = height // patch, width // patch

    patches = pixels_np.reshape(1, channels, grid_h, patch, grid_w, patch)
    patches = patches.transpose(0, 2, 4, 3, 5, 1)  # (1, gh, gw, p, p, c)
    patches = patches.reshape(grid_h * grid_w, channels * patch * patch)

    gx, gy = np.meshgrid(np.arange(grid_w), np.arange(grid_h), indexing="xy")
    positions = np.stack([gx.flatten(), gy.flatten()], axis=-1).astype(np.int64)

    num_padding = int(tower.max_patches) - patches.shape[0]
    if num_padding > 0:
        patches = np.concatenate(
            [patches, np.zeros((num_padding, patches.shape[1]), patches.dtype)]
        )
        positions = np.concatenate(
            [positions, np.full((num_padding, 2), -1, dtype=np.int64)]
        )

    return torch.from_numpy(patches), torch.from_numpy(positions)


def _build_feature(
    pixel_values: torch.Tensor,
    pixel_position_ids: torch.Tensor,
    offset: int,
    length: int,
) -> MultiModalFeatureSpec:
    """Wrap the processor output the way vLLM's field factory does."""
    cfg = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
    pixel_elem = cfg.build_elems("pixel_values", pixel_values.unsqueeze(0))[0]
    position_elem = cfg.build_elems(
        "pixel_position_ids", pixel_position_ids.unsqueeze(0)
    )[0]
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {"pixel_values": pixel_elem, "pixel_position_ids": position_elem}
        ),
        modality="image",
        identifier="img-0",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


class _CallRecorder:
    """Pass-through wrapper that captures the kwargs ``call_lm`` supplies."""

    def __init__(self, language_model: Any) -> None:
        self._language_model = language_model
        self.model = language_model.model  # read by the adapter's PLE branch
        self.kwargs: dict[str, Any] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.kwargs = dict(kwargs)
        return self._language_model(*args, **kwargs)


def _reference_logits(model, input_ids, pixel_values, position_ids) -> mx.array:
    kwargs: dict[str, Any] = {"pixel_values": pixel_values}
    if _is_unified(model):
        kwargs["image_position_ids"] = position_ids
    out: Any = model(input_ids, **kwargs)
    logits = getattr(out, "logits", out)
    mx.eval(logits)
    return logits


def _adapter_logits(model, input_ids, pixel_values, position_ids) -> mx.array:
    adapter = Gemma4MultimodalAdapter.from_loaded_model(model)
    image_token_id = int(model.config.image_token_id)

    ids_np = np.asarray(input_ids)[0]
    is_image_np = ids_np == image_token_id
    placeholder_positions = np.where(is_image_np)[0]
    assert placeholder_positions.size > 0, "processor produced no image placeholders"

    patches, positions = _vllm_image_inputs(model, pixel_values, position_ids)
    feature = _build_feature(
        patches,
        positions,
        int(placeholder_positions[0]),
        int(placeholder_positions.size),
    )
    encode_result = adapter.encode_multimodal([feature])[0]

    inputs_embeds = adapter.embed_tokens(input_ids)
    is_image_mx = mx.array(is_image_np)
    spliced = merge_multimodal_embeddings(
        inputs_embeds, [encode_result.hidden_states], is_image_mx
    )

    positions_mx, delta = adapter.get_mrope_input_positions(ids_np.tolist(), [feature])
    assert delta == 0, "Gemma4 uses plain 1-D positions; delta must stay 0"

    # Record what call_lm hands the LM so the test can assert the PLE
    # branch was actually taken rather than assumed.
    language_model = model.language_model
    recorder = _CallRecorder(language_model)
    adapter._language_model = recorder

    n_layers = len(language_model.model.layers)
    out: Any = adapter.call_lm(
        input_ids,
        spliced,
        [None] * n_layers,
        positions_mx,
    )

    seen = recorder.kwargs
    has_ple = bool(getattr(language_model.model, "hidden_size_per_layer_input", 0))
    if has_ple:
        assert seen["per_layer_inputs"] is not None, (
            "checkpoint carries per-layer embeddings but call_lm passed none"
        )
    else:
        assert seen["per_layer_inputs"] is None, (
            "checkpoint has no per-layer embeddings but call_lm passed some"
        )
    logits = getattr(out, "logits", out)
    mx.eval(logits)
    return logits


@pytest.mark.slow
def test_call_lm_logits_match_reference(loaded):
    model, processor = loaded
    input_ids, pixel_values, position_ids = _build_image_inputs(model, processor)

    ref = _reference_logits(model, input_ids, pixel_values, position_ids)
    got = _adapter_logits(model, input_ids, pixel_values, position_ids)

    assert got.shape == ref.shape, (
        f"adapter logits shape {got.shape} differs from reference {ref.shape}"
    )

    diff = mx.abs(got - ref)
    abs_max = float(mx.max(diff).item())
    rel = diff / (mx.abs(ref) + 1e-6)
    rel_max = float(mx.max(rel).item())

    ref_argmax = int(mx.argmax(ref[0, -1]).item())
    got_argmax = int(mx.argmax(got[0, -1]).item())

    assert got_argmax == ref_argmax, (
        f"next-token argmax mismatch: adapter={got_argmax} ref={ref_argmax} "
        f"(abs_max={abs_max:.4g}, rel_max={rel_max:.4g})"
    )

    # Same tolerance as the Qwen3-VL parity test: 4-bit quant plus a
    # different accumulation order leaves ~1e-2 absolute noise.
    assert abs_max < 5e-2, (
        f"logits abs_max {abs_max:.4g} exceeds 5e-2 (rel_max={rel_max:.4g})"
    )


@pytest.mark.slow
def test_processor_format_matches_transformers(loaded):
    """Pin ``_to_vllm_processor_format`` to the real Gemma4 processor.

    The adapter is fed by vLLM's processor, but this file reconstructs
    that format from mlx-vlm's raw pixels so both paths see the same
    image.  If the reconstruction were wrong, the parity tests would
    compare one interpretation against another, so check it against
    transformers' own processor — the class vLLM wraps.

    ``Gemma4Processor`` is imported directly rather than through
    ``AutoProcessor``: mlx-vlm registers its own gemma4 processor (which
    returns raw images) into the auto registry at import time.
    """
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

    model, processor = loaded
    if _is_unified(model):
        pytest.skip(
            "the unified processor already emits vLLM's layout, so this file "
            "reconstructs nothing for it and there is no claim to pin"
        )
    _, pixel_values, _ = _build_image_inputs(model, processor)

    try:
        hf_processor = Gemma4Processor.from_pretrained(MODEL_ID)
    except OSError as exc:
        # Some MLX conversions ship only the files mlx-vlm needs, so the
        # full transformers processor cannot be built from them.  The
        # format claim is checkpoint-independent, so skip rather than fail.
        pytest.skip(f"{MODEL_ID} has no complete transformers processor: {exc}")

    reference = hf_processor(
        text=["<|image|> describe"], images=[_dummy_image()], return_tensors="np"
    )
    ref_pixels = np.asarray(reference["pixel_values"])[0]
    # vLLM renames this field to ``pixel_position_ids``.
    ref_positions = np.asarray(reference["image_position_ids"])[0]

    pixels, positions = _to_vllm_processor_format(pixel_values, model.vision_tower)
    got_pixels = pixels.numpy()
    got_positions = positions.numpy()

    assert got_pixels.shape == ref_pixels.shape
    assert got_positions.shape == ref_positions.shape
    assert (got_positions == ref_positions).all(), "patch position ids differ"
    # Both processors rescale to [0, 1]; the two resize paths can disagree
    # by a quantization step, so allow 2/255 rather than exact equality.
    assert float(np.abs(got_pixels - ref_pixels).max()) <= 2 / 255


@pytest.mark.slow
def test_encode_multimodal_matches_tower_call(loaded):
    """The stage-by-stage encode must equal the tower's own ``__call__``.

    Pinpoints drift in ``_encode_image`` itself, so a failure here says
    "vision pipeline" rather than "somewhere in the forward".
    """
    model, processor = loaded
    _, pixel_values, position_ids = _build_image_inputs(model, processor)
    _assert_encode_matches_reference(model, pixel_values, position_ids)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("asset_name", "ext"),
    [
        pytest.param("stop_sign", "jpg", id="rgb-landscape"),
        pytest.param("17-150x600", "jpg", id="aspect-1to4"),
        pytest.param("Grayscale_8bits_palette_sample_image", "png", id="grayscale"),
        pytest.param("handelsblatt-preview", "png", id="rgba-dense-text"),
    ],
)
def test_encode_multimodal_matches_tower_on_vllm_assets(loaded, asset_name, ext):
    """Run the same check over vLLM's own vision assets.

    The dummy image above is square and RGB, so it exercises one shape of
    the patch grid.  These assets cover the cases the encode path actually
    branches on: a 1:4 portrait crop, a grayscale (mode ``L``) source, and
    an RGBA page of dense text.  Each resolves to a different pooled token
    count, so ``output_length = patches // pooling_kernel_size**2`` and the
    padding-stripping mask are exercised rather than assumed.
    """
    model, processor = loaded
    image = _load_vllm_asset(asset_name, ext)
    _, pixel_values, position_ids = _encode_prompt(model, processor, image)
    _assert_encode_matches_reference(model, pixel_values, position_ids)


def _assert_encode_matches_reference(model, pixel_values, position_ids) -> None:
    """Assert ``encode_multimodal`` reproduces mlx-vlm's own image features."""
    reference = _reference_image_features(model, pixel_values, position_ids)

    adapter = Gemma4MultimodalAdapter.from_loaded_model(model)
    patches, positions = _vllm_image_inputs(model, pixel_values, position_ids)
    feature = _build_feature(patches, positions, 0, int(reference.shape[0]))
    got = adapter.encode_multimodal([feature])[0].hidden_states
    mx.eval(got)

    assert got.shape == reference.shape
    abs_max = float(mx.max(mx.abs(got - reference)).item())
    assert abs_max < 5e-2, f"vision embeds abs_max {abs_max:.4g} exceeds 5e-2"
