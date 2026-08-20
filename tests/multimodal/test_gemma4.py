# SPDX-License-Identifier: Apache-2.0
"""Tests for Gemma4 multimodal helpers and adapter capabilities."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
import torch
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.gemma4 import Gemma4MultimodalAdapter

_HIDDEN_SIZE = 8
_PATCH_PIXELS = 12
_POOLING_KERNEL_SIZE = 3
_NUM_PATCHES = 18  # → output_length = 18 // 9 = 2
_OUTPUT_LENGTH = _NUM_PATCHES // _POOLING_KERNEL_SIZE**2
_EMBED_SCALE = 4.0
_IMAGE_TOKEN_ID = 30
_AUDIO_TOKEN_ID = 31
_VIDEO_TOKEN_ID = 32
_TEXT_TOKEN_ID = 10


class _RecordingLanguageModel:
    def __init__(self, *, hidden_size_per_layer_input: int = 0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.ple_calls: list[mx.array] = []

        def _get_per_layer_inputs(tokens: mx.array) -> mx.array:
            self.ple_calls.append(tokens)
            return mx.zeros((*tokens.shape, 2, hidden_size_per_layer_input))

        self.model = SimpleNamespace(
            embed_tokens=lambda input_ids: mx.ones(
                (*input_ids.shape, _HIDDEN_SIZE), dtype=mx.float32
            ),
            embed_scale=_EMBED_SCALE,
            hidden_size_per_layer_input=hidden_size_per_layer_input,
            get_per_layer_inputs=_get_per_layer_inputs,
        )

    def __call__(
        self,
        inputs: mx.array | None,
        *,
        inputs_embeds: mx.array,
        cache: list[Any],
        per_layer_inputs: mx.array | None,
    ) -> Any:
        self.calls.append(
            {
                "inputs": inputs,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "per_layer_inputs": per_layer_inputs,
            }
        )
        return SimpleNamespace(logits=mx.zeros((1, inputs_embeds.shape[1], 4)))


class _InputProj:
    """Callable projection exposing ``weight.dtype`` like ``nn.Linear``."""

    def __init__(self, dtype: mx.Dtype = mx.float16) -> None:
        self.weight = SimpleNamespace(dtype=dtype)
        self.calls: list[mx.array] = []

    def __call__(self, patches: mx.array) -> mx.array:
        self.calls.append(patches)
        return mx.zeros((*patches.shape[:-1], _HIDDEN_SIZE), dtype=mx.float32)


class _RecordingTower:
    """Stub mirroring the mlx-vlm Gemma4 VisionModel submodule API."""

    def __init__(self, *, n_valid: int | None = None) -> None:
        """``n_valid=None`` keeps every pooled row (no padding stripped)."""
        self.pooling_kernel_size = _POOLING_KERNEL_SIZE
        self.default_output_length = 280
        self.config = SimpleNamespace(standardize=False)
        self._n_valid = n_valid
        input_proj = _InputProj()
        self.position_calls: list[tuple[mx.array, mx.array]] = []
        self.encoder_calls: list[dict[str, Any]] = []
        self.pooler_calls: list[dict[str, Any]] = []

        def _position_embeddings(pos: mx.array, padding: mx.array) -> mx.array:
            self.position_calls.append((pos, padding))
            return mx.zeros((*pos.shape[:-1], _HIDDEN_SIZE), dtype=mx.float32)

        self.patch_embedder = SimpleNamespace(
            input_proj=input_proj,
            _position_embeddings=_position_embeddings,
        )

    def encoder(
        self, hidden: mx.array, positions: mx.array, mask: mx.array
    ) -> mx.array:
        self.encoder_calls.append(
            {"hidden": hidden, "positions": positions, "mask": mask}
        )
        return hidden

    def pooler(
        self,
        hidden: mx.array,
        positions: mx.array,
        padding: mx.array,
        output_length: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        self.pooler_calls.append(
            {
                "hidden": hidden,
                "positions": positions,
                "padding": padding,
                "output_length": output_length,
            }
        )
        assert output_length is not None
        limit = output_length if self._n_valid is None else self._n_valid
        valid = mx.array(
            [[i < limit for i in range(output_length)]], dtype=mx.bool_
        )
        return mx.ones((1, output_length, _HIDDEN_SIZE), dtype=mx.float32), valid


class _RecordingEmbedVision:
    def __init__(self) -> None:
        self.calls: list[mx.array] = []

    def __call__(self, hidden: mx.array) -> mx.array:
        self.calls.append(hidden)
        return hidden * 2.0


def _adapter(
    *,
    tower: _RecordingTower | None = None,
    embed_vision: _RecordingEmbedVision | None = None,
    language_model: _RecordingLanguageModel | None = None,
) -> Gemma4MultimodalAdapter:
    if language_model is None:
        language_model = _RecordingLanguageModel()
    return Gemma4MultimodalAdapter(
        vision_tower=tower,
        embed_vision=embed_vision,
        language_model=language_model,
        embed_tokens_fn=language_model.model.embed_tokens,
        embed_scale=_EMBED_SCALE,
        image_token_id=_IMAGE_TOKEN_ID,
        audio_token_id=_AUDIO_TOKEN_ID,
        video_token_id=_VIDEO_TOKEN_ID,
    )


def _feature(
    *,
    offset: int = 0,
    length: int = _OUTPUT_LENGTH,
    num_patches: int = _NUM_PATCHES,
    num_padding: int = 0,
    modality: str = "image",
    batched_axis: bool = False,
) -> MultiModalFeatureSpec:
    field_config = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
    pixel_values = torch.full((1, num_patches, _PATCH_PIXELS), 0.75)
    positions = torch.stack(
        [
            torch.arange(num_patches, dtype=torch.int64),
            torch.zeros(num_patches, dtype=torch.int64),
        ],
        dim=-1,
    ).unsqueeze(0)
    if num_padding:
        positions[0, num_patches - num_padding :] = -1
    if not batched_axis:
        pixel_values = pixel_values[0]
        positions = positions[0]
        pixel_values = pixel_values.unsqueeze(0)
        positions = positions.unsqueeze(0)
    pixel_elem = field_config.build_elems("pixel_values", pixel_values)[0]
    position_elem = field_config.build_elems("pixel_position_ids", positions)[0]
    data = MultiModalKwargsItem(
        {"pixel_values": pixel_elem, "pixel_position_ids": position_elem}
    )
    return MultiModalFeatureSpec(
        data=data,
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


class TestCapabilities:
    def test_flags(self) -> None:
        adapter = _adapter()
        assert adapter.forward_ready is True
        assert adapter.uses_mrope is False
        assert adapter.requires_explicit_positions is False

    def test_from_loaded_model_reads_composite(self) -> None:
        language_model = _RecordingLanguageModel()
        model = SimpleNamespace(
            vision_tower=_RecordingTower(),
            embed_vision=_RecordingEmbedVision(),
            language_model=language_model,
            config=SimpleNamespace(
                image_token_id=_IMAGE_TOKEN_ID,
                audio_token_id=_AUDIO_TOKEN_ID,
                video_token_id=_VIDEO_TOKEN_ID,
            ),
        )
        adapter = Gemma4MultimodalAdapter.from_loaded_model(model)
        assert adapter.text_model() is language_model
        embeds = adapter.embed_tokens(mx.array([[_TEXT_TOKEN_ID]]))
        assert float(embeds[0, 0, 0].item()) == pytest.approx(_EMBED_SCALE)

    def test_from_loaded_model_missing_embed_tokens_raises(self) -> None:
        model = SimpleNamespace(
            vision_tower=_RecordingTower(),
            embed_vision=_RecordingEmbedVision(),
            language_model=SimpleNamespace(model=SimpleNamespace()),
            config=SimpleNamespace(),
        )
        with pytest.raises(RuntimeError, match="embed_tokens missing"):
            Gemma4MultimodalAdapter.from_loaded_model(model)


class TestVisionTowerValidation:
    """``_encode_image`` drives mlx_vlm tower internals (including the
    private ``_position_embeddings``), so drift must surface at load time."""

    def test_accepts_expected_tower(self) -> None:
        Gemma4MultimodalAdapter._validate_vision_tower(_RecordingTower())

    def test_rejects_text_backbone_without_tower(self) -> None:
        with pytest.raises(RuntimeError, match="vision_tower missing"):
            Gemma4MultimodalAdapter._validate_vision_tower(None)

    @pytest.mark.parametrize(
        ("path", "match"),
        [
            pytest.param(
                "pooling_kernel_size", "pooling_kernel_size missing", id="scalar"
            ),
            pytest.param("pooler", "pooler missing", id="stage"),
        ],
    )
    def test_rejects_missing_member(self, path: str, match: str) -> None:
        tower = _RecordingTower()
        setattr(tower, path, None)  # instance attr shadows the class member
        with pytest.raises(RuntimeError, match=match):
            Gemma4MultimodalAdapter._validate_vision_tower(tower)

    def test_rejects_renamed_private_position_embeddings(self) -> None:
        tower = _RecordingTower()
        tower.patch_embedder = SimpleNamespace(
            input_proj=tower.patch_embedder.input_proj
        )
        with pytest.raises(RuntimeError, match=r"_position_embeddings missing"):
            Gemma4MultimodalAdapter._validate_vision_tower(tower)

    def test_rejects_non_callable_stage(self) -> None:
        tower = _RecordingTower()
        tower.encoder = "not-callable"
        with pytest.raises(RuntimeError, match="encoder is not callable"):
            Gemma4MultimodalAdapter._validate_vision_tower(tower)

    def test_rejects_position_embeddings_with_fewer_arguments(self) -> None:
        # ``_encode_image`` passes positions and padding positionally.
        tower = _RecordingTower()
        tower.patch_embedder = SimpleNamespace(
            input_proj=tower.patch_embedder.input_proj,
            _position_embeddings=lambda positions: positions,
        )
        with pytest.raises(RuntimeError, match="positional arguments"):
            Gemma4MultimodalAdapter._validate_vision_tower(tower)

    def test_rejects_pooler_that_swallows_output_length(self) -> None:
        # A **kwargs catch-all would drop output_length and pool to the
        # tower's default token count instead of this image's.
        tower = _RecordingTower()
        tower.pooler = lambda hidden, positions, padding, **kwargs: (
            hidden,
            padding,
        )
        with pytest.raises(RuntimeError, match="output_length"):
            Gemma4MultimodalAdapter._validate_vision_tower(tower)

    def test_accepts_var_positional_stage(self) -> None:
        # ``*args`` forwarding wrappers are legitimate; only a genuinely
        # narrower signature is drift.
        tower = _RecordingTower()
        tower.patch_embedder = SimpleNamespace(
            input_proj=tower.patch_embedder.input_proj,
            _position_embeddings=lambda *args: args[0],
        )
        Gemma4MultimodalAdapter._validate_vision_tower(tower)


class TestEmbedTokens:
    def test_applies_embed_scale(self) -> None:
        adapter = _adapter()
        embeds = adapter.embed_tokens(mx.array([[1, 2, 3]]))
        assert embeds.shape == (1, 3, _HIDDEN_SIZE)
        assert float(embeds[0, 0, 0].item()) == pytest.approx(_EMBED_SCALE)


class TestMropePositions:
    def test_replicates_1d_arange(self) -> None:
        positions, delta = _adapter().get_mrope_input_positions([5, 6, 7], [])
        assert positions.shape == (3, 1, 3)
        assert delta == 0
        for axis in range(3):
            assert positions[axis, 0].tolist() == [0, 1, 2]

    def test_empty_tokens(self) -> None:
        positions, delta = _adapter().get_mrope_input_positions([], [])
        assert positions.shape == (3, 1, 0)
        assert delta == 0


class TestCallLm:
    def test_forwards_embeds_without_ple(self) -> None:
        language_model = _RecordingLanguageModel()
        adapter = _adapter(language_model=language_model)
        input_ids = mx.array([[_TEXT_TOKEN_ID, _IMAGE_TOKEN_ID]])
        inputs_embeds = mx.zeros((1, 2, _HIDDEN_SIZE))
        cache = [object()]
        positions = mx.zeros((3, 1, 2), dtype=mx.int32)

        adapter.call_lm(input_ids, inputs_embeds, cache, positions)

        (call,) = language_model.calls
        assert call["inputs"] is None
        assert call["inputs_embeds"] is inputs_embeds
        assert call["cache"] is cache
        assert call["per_layer_inputs"] is None
        assert not language_model.ple_calls

    def test_ple_zeroes_multimodal_tokens(self) -> None:
        language_model = _RecordingLanguageModel(hidden_size_per_layer_input=4)
        adapter = _adapter(language_model=language_model)
        input_ids = mx.array(
            [
                [
                    _TEXT_TOKEN_ID,
                    _IMAGE_TOKEN_ID,
                    _AUDIO_TOKEN_ID,
                    _VIDEO_TOKEN_ID,
                    _TEXT_TOKEN_ID + 1,
                ]
            ]
        )
        adapter.call_lm(
            input_ids,
            mx.zeros((1, 5, _HIDDEN_SIZE)),
            [],
            mx.zeros((3, 1, 5), dtype=mx.int32),
        )

        (call,) = language_model.calls
        assert call["per_layer_inputs"] is not None
        (ple_tokens,) = language_model.ple_calls
        assert ple_tokens.tolist() == [
            [_TEXT_TOKEN_ID, 0, 0, 0, _TEXT_TOKEN_ID + 1]
        ]

    def test_rejects_deepstack(self) -> None:
        adapter = _adapter()
        with pytest.raises(RuntimeError, match="deepstack"):
            adapter.call_lm(
                mx.array([[1]]),
                mx.zeros((1, 1, _HIDDEN_SIZE)),
                [],
                mx.zeros((3, 1, 1), dtype=mx.int32),
                deepstack_visual_embeds=[mx.zeros((1, _HIDDEN_SIZE))],
            )


class TestEncodeMultimodal:
    def test_encodes_patchified_image(self) -> None:
        tower = _RecordingTower()
        embed_vision = _RecordingEmbedVision()
        adapter = _adapter(tower=tower, embed_vision=embed_vision)

        (result,) = adapter.encode_multimodal([_feature()])

        assert result.hidden_states.shape == (_OUTPUT_LENGTH, _HIDDEN_SIZE)
        assert result.deepstack_visual_embeds is None

        # Rescale 2*(x-0.5) applied before the projection: 0.75 → 0.5.
        (patches,) = tower.patch_embedder.input_proj.calls
        assert patches.dtype == mx.float16
        assert float(patches[0, 0, 0].item()) == pytest.approx(0.5)

        # Pooling reduces by kernel² and strips nothing when all valid.
        (pooler_call,) = tower.pooler_calls
        assert pooler_call["output_length"] == _OUTPUT_LENGTH

        # embed_vision projects the pooled states (stub doubles them).
        assert float(result.hidden_states[0, 0].item()) == pytest.approx(2.0)

    def test_clamps_padding_positions_before_one_hot(self) -> None:
        tower = _RecordingTower(n_valid=1)
        adapter = _adapter(tower=tower, embed_vision=_RecordingEmbedVision())

        (result,) = adapter.encode_multimodal(
            [_feature(length=1, num_padding=_POOLING_KERNEL_SIZE**2)]
        )

        assert result.hidden_states.shape == (1, _HIDDEN_SIZE)
        (pos, padding) = tower.position_calls[0]
        assert int(mx.min(pos).item()) == 0  # -1 rows clamped
        assert padding[0].tolist()[-1] is True  # padding mask preserved
        # The encoder still sees the raw positions (with -1 rows).
        assert int(mx.min(tower.encoder_calls[0]["positions"]).item()) == -1

    def test_encodes_each_feature_independently(self) -> None:
        # Two images of different patch counts in one request: each must be
        # encoded on its own, in order, with its own pooled row count.
        tower = _RecordingTower()
        adapter = _adapter(tower=tower, embed_vision=_RecordingEmbedVision())

        big_patches = _NUM_PATCHES + _POOLING_KERNEL_SIZE**2  # one more pooled row
        results = adapter.encode_multimodal(
            [
                _feature(offset=0),
                _feature(
                    offset=10,
                    length=_OUTPUT_LENGTH + 1,
                    num_patches=big_patches,
                ),
            ]
        )

        assert len(results) == 2
        assert results[0].hidden_states.shape == (_OUTPUT_LENGTH, _HIDDEN_SIZE)
        assert results[1].hidden_states.shape == (_OUTPUT_LENGTH + 1, _HIDDEN_SIZE)
        # Per-feature output_length, not a shared constant.
        assert [call["output_length"] for call in tower.pooler_calls] == [
            _OUTPUT_LENGTH,
            _OUTPUT_LENGTH + 1,
        ]
        # Each image goes through the tower once.
        assert len(tower.encoder_calls) == 2

    def test_never_reports_deepstack(self) -> None:
        # Gemma4 has no deepstack residuals; the runner keys its per-layer
        # concat off this field, so it must stay None.
        adapter = _adapter(
            tower=_RecordingTower(), embed_vision=_RecordingEmbedVision()
        )
        (result,) = adapter.encode_multimodal([_feature()])
        assert result.deepstack_visual_embeds is None

    def test_batched_leading_axis_squeezed(self) -> None:
        tower = _RecordingTower()
        adapter = _adapter(tower=tower, embed_vision=_RecordingEmbedVision())
        (result,) = adapter.encode_multimodal([_feature(batched_axis=True)])
        assert result.hidden_states.shape == (_OUTPUT_LENGTH, _HIDDEN_SIZE)

    def test_embed_count_mismatch_raises(self) -> None:
        adapter = _adapter(
            tower=_RecordingTower(), embed_vision=_RecordingEmbedVision()
        )
        with pytest.raises(ValueError, match="mm_position.get_num_embeds"):
            adapter.encode_multimodal([_feature(length=_OUTPUT_LENGTH + 1)])

    def test_patch_count_mismatch_raises(self) -> None:
        adapter = _adapter(
            tower=_RecordingTower(), embed_vision=_RecordingEmbedVision()
        )
        field_config = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        pixel_elem = field_config.build_elems(
            "pixel_values", torch.zeros((1, _NUM_PATCHES, _PATCH_PIXELS))
        )[0]
        position_elem = field_config.build_elems(
            "pixel_position_ids",
            torch.zeros((1, _NUM_PATCHES + 9, 2), dtype=torch.int64),
        )[0]
        feature = MultiModalFeatureSpec(
            data=MultiModalKwargsItem(
                {"pixel_values": pixel_elem, "pixel_position_ids": position_elem}
            ),
            modality="image",
            identifier="image-mismatch",
            mm_position=PlaceholderRange(offset=0, length=_OUTPUT_LENGTH),
        )
        with pytest.raises(ValueError, match="patches"):
            adapter.encode_multimodal([feature])

    @pytest.mark.parametrize("modality", ["audio", "video"])
    def test_non_image_modalities_rejected(self, modality: str) -> None:
        adapter = _adapter(
            tower=_RecordingTower(), embed_vision=_RecordingEmbedVision()
        )
        with pytest.raises(NotImplementedError, match="image features only"):
            adapter.encode_multimodal([_feature(modality=modality)])

    def test_missing_tower_raises(self) -> None:
        with pytest.raises(RuntimeError, match="vision tower not loaded"):
            _adapter().encode_multimodal([_feature()])
