# SPDX-License-Identifier: Apache-2.0
"""Gemma4 multimodal adapter for vLLM Metal."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import torch
from vllm.multimodal.inputs import MultiModalKwargsItem

from vllm_metal.multimodal.feature_spec import MultiModalFeatureSpec
from vllm_metal.pytorch_backend.tensor_bridge import torch_to_mlx


@dataclass(frozen=True)
class Gemma4VisionEncodeResult:
    """Vision tower output for one Gemma4 multimodal feature."""

    hidden_states: mx.array
    deepstack_visual_embeds: None = None


class Gemma4MultimodalAdapter:
    """Model-owned multimodal helpers for the Gemma4 execution path.

    Known deviation — bidirectional image attention:
        Checkpoints that declare ``use_bidirectional_attention="vision"``
        (26B/31B; the E2B/E4B configs leave it unset and are causal by
        design) let tokens inside one image block attend to each other —
        transformers and mlx-vlm apply that overlay to every layer, and
        upstream vLLM applies it on ``sliding_attention`` layers via an
        ``mm_prefix_range`` in the attention metadata.  The Metal paged
        path derives each query's visible range from its position alone
        (``pagedattention.metal``: ``effective_context_len = context_len -
        q_len + q_pos_in_seq + 1``) and the kernel takes no mask argument,
        so image tokens here attend causally.  Closing the gap needs a
        kernel-side range parameter, not an adapter change.

        Measured impact (2026-08-20, gemma-4-26B-A4B-it-heretic-4bit,
        greedy): over 30 image questions the two settings disagreed on 3
        answers, 2 favouring bidirectional and 1 favouring causal (26/30
        vs 28/30 correct), plus 1 more favouring causal on a separate
        counting prompt — i.e. the wording of most outputs changes but no
        measurable accuracy difference either way at this sample size.
    """

    forward_ready: bool = True
    """Runner gate for the multimodal forward path; False forces the runner
    to reject mm requests rather than invoke an incomplete adapter."""

    uses_mm_prefix: bool = False
    """Instance-set in ``from_loaded_model``: True only for the
    encoder-free unified variant (12B), whose cross-patch mixing lives in
    the LM's bidirectional image-block mask — without the kernel overlay
    it answers image questions plausibly but wrongly.  The tower variants
    stay causal even when their config declares
    ``use_bidirectional_attention="vision"`` (26B/31B): measured
    2026-08-21 on 26B, the overlay changed 0 of 12 answers while adding
    +64% latency per warm image request (0.56s -> 0.92s median), on top
    of the 30-question A/B where accuracy did not separate (26/30 vs
    28/30, disagreements 2-2).  The doc-level deviation note stands.
    """

    uses_mrope: bool = False
    """Gemma4 uses plain 1-D rotary positions (mlx_lm ``rope(x, offset=)``
    API); mm segments stay on the paged context's int-offset arange path."""

    requires_explicit_positions: bool = False
    """Gemma4 attention derives rotary offsets from the paged context /
    cache offsets, not from model-level position state; text-only batches
    stay on the plain text path."""

    def __init__(
        self,
        *,
        vision_tower: Any | None = None,
        vision_embedder: Any | None = None,
        embed_vision: Any | None = None,
        language_model: Any | None = None,
        embed_tokens_fn: Callable[[Any], Any] | None = None,
        embed_scale: float | None = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
        video_token_id: int | None = None,
    ) -> None:
        self._vision_tower = vision_tower
        self._vision_embedder = vision_embedder
        self._embed_vision = embed_vision
        self._language_model = language_model
        self._embed_tokens_fn = embed_tokens_fn
        self._embed_scale = embed_scale
        self._image_token_id = image_token_id
        self._audio_token_id = audio_token_id
        self._video_token_id = video_token_id

    @classmethod
    def from_loaded_model(cls, model: Any) -> Gemma4MultimodalAdapter:
        """Create an adapter from an mlx-vlm Gemma4 composite.

        Two vision stacks ship under this family, and the loaded composite
        says which one is present: the tower variant (E2B/E4B/26B/31B)
        exposes ``vision_tower``, while the unified variant (12B,
        ``gemma4_unified``) is encoder-free and exposes
        ``vision_embedder``.  Everything downstream — text backbone,
        embedding scale, per-layer inputs, positions — is shared, so only
        the image encode branches.
        """
        vision_tower = getattr(model, "vision_tower", None)
        vision_embedder = getattr(model, "vision_embedder", None)
        embed_vision = model.embed_vision
        language_model = model.language_model
        cls._validate_vision_stack(vision_tower, vision_embedder)
        embed_tokens_fn = cls._resolve_embed_tokens(language_model)
        # Gemma scales input embeddings by sqrt(hidden_size); mlx_vlm keeps
        # the factor on the text backbone rather than inside embed_tokens,
        # so the adapter must apply it to match get_input_embeddings.
        embed_scale = float(language_model.model.embed_scale)
        config = model.config
        text_config = getattr(config, "text_config", config)
        adapter = cls(
            vision_tower=vision_tower,
            vision_embedder=vision_embedder,
            embed_vision=embed_vision,
            language_model=language_model,
            embed_tokens_fn=embed_tokens_fn,
            embed_scale=embed_scale,
            image_token_id=getattr(config, "image_token_id", None),
            audio_token_id=getattr(config, "audio_token_id", None),
            video_token_id=getattr(config, "video_token_id", None),
        )
        # Unified only: the tower variants measurably gain nothing from the
        # overlay (see the class attribute docstring), so they keep the
        # cheaper causal path.
        adapter.uses_mm_prefix = vision_embedder is not None and (
            getattr(text_config, "use_bidirectional_attention", None) == "vision"
        )
        return adapter

    # Vision-tower members driven directly by ``_encode_image``.  vLLM hands
    # this adapter pre-patchified pixels, so the tower's own ``__call__``
    # (which patchifies raw images itself) cannot be reused and the stages
    # are invoked one by one — including ``_position_embeddings``, which is
    # private to mlx_vlm.  Checking them at load time turns an upstream
    # rename into a clear init-time error instead of an AttributeError
    # mid-forward.
    _REQUIRED_TOWER_MEMBERS: tuple[tuple[str, bool], ...] = (
        ("patch_embedder.input_proj.weight", False),
        ("patch_embedder._position_embeddings", True),
        ("encoder", True),
        ("pooler", True),
        ("pooling_kernel_size", False),
    )

    # Members driven by the encoder-free ``vision_embedder`` path (12B).
    # That variant needs no tower: the processor already emits pooled
    # patches, so the stages are a LayerNorm/Linear stack plus additive
    # position embeddings.
    _REQUIRED_EMBEDDER_MEMBERS: tuple[tuple[str, bool], ...] = (
        ("patch_dense.weight", False),
        ("pos_embedding", False),
    )

    @classmethod
    def _validate_vision_stack(cls, vision_tower: Any, vision_embedder: Any) -> None:
        """Fail loudly when neither known vision stack is present."""
        if vision_tower is not None:
            cls._validate_vision_tower(vision_tower)
            return
        if vision_embedder is not None:
            cls._validate_vision_embedder(vision_embedder)
            return
        raise RuntimeError(
            "neither vision_tower nor vision_embedder is present on the "
            "loaded Gemma4 composite; the multimodal adapter requires the "
            "mlx_vlm VLM model, not the mlx_lm text backbone."
        )

    @classmethod
    def _validate_vision_embedder(cls, vision_embedder: Any) -> None:
        """Fail loudly when the encoder-free embedder drifts."""
        if not callable(vision_embedder):
            raise RuntimeError(
                "vision_embedder is not callable; mlx_vlm version drift detected."
            )
        for path, must_be_callable in cls._REQUIRED_EMBEDDER_MEMBERS:
            member: Any = vision_embedder
            for attribute in path.split("."):
                member = getattr(member, attribute, None)
                if member is None:
                    raise RuntimeError(
                        f"vision_embedder.{path} missing; mlx_vlm version "
                        "drift detected."
                    )
            if must_be_callable and not callable(member):
                raise RuntimeError(
                    f"vision_embedder.{path} is not callable; mlx_vlm "
                    "version drift detected."
                )

    @classmethod
    def _validate_vision_tower(cls, vision_tower: Any) -> None:
        """Fail loudly when the mlx_vlm vision tower drifts from expectations."""
        if vision_tower is None:
            raise RuntimeError(
                "vision_tower missing on the loaded Gemma4 composite; the "
                "multimodal adapter requires the mlx_vlm VLM model, not the "
                "mlx_lm text backbone."
            )
        for path, must_be_callable in cls._REQUIRED_TOWER_MEMBERS:
            member: Any = vision_tower
            for attribute in path.split("."):
                member = getattr(member, attribute, None)
                if member is None:
                    raise RuntimeError(
                        f"vision_tower.{path} missing; mlx_vlm version drift "
                        "detected. The Gemma4 adapter drives the tower stage "
                        "by stage because vLLM supplies pre-patchified pixels."
                    )
            if must_be_callable and not callable(member):
                raise RuntimeError(
                    f"vision_tower.{path} is not callable; mlx_vlm version "
                    "drift detected."
                )
        cls._validate_call_shapes(vision_tower)

    @staticmethod
    def _validate_call_shapes(vision_tower: Any) -> None:
        """Check how the tower stages are called, not just that they exist.

        ``_encode_image`` passes positions+padding positionally to
        ``_position_embeddings`` and ``output_length`` by keyword to
        ``pooler``; a signature change would otherwise surface as a
        TypeError mid-forward (or, for a ``**kwargs`` catch-all, as a
        silently ignored ``output_length``).
        """
        checks: tuple[tuple[str, Any, int, str | None], ...] = (
            (
                "patch_embedder._position_embeddings",
                vision_tower.patch_embedder._position_embeddings,
                2,
                None,
            ),
            ("pooler", vision_tower.pooler, 3, "output_length"),
        )
        for path, member, min_positional, required_kwarg in checks:
            try:
                parameters = inspect.signature(member).parameters
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot inspect vision_tower.{path} signature: {exc}"
                ) from exc
            positional = [
                name
                for name, param in parameters.items()
                if param.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            has_var_positional = any(
                param.kind is inspect.Parameter.VAR_POSITIONAL
                for param in parameters.values()
            )
            if len(positional) < min_positional and not has_var_positional:
                raise RuntimeError(
                    f"vision_tower.{path} takes {len(positional)} positional "
                    f"arguments, expected at least {min_positional}; mlx_vlm "
                    "version drift detected."
                )
            if required_kwarg is not None and required_kwarg not in parameters:
                raise RuntimeError(
                    f"vision_tower.{path} does not declare "
                    f"{required_kwarg!r}; mlx_vlm version drift detected. "
                    "A **kwargs catch-all would swallow it and pool to the "
                    "wrong token count."
                )

    @staticmethod
    def _resolve_embed_tokens(language_model: Any) -> Callable[[Any], Any]:
        """Return ``language_model.model.embed_tokens`` or raise.

        Resolving at load time turns any rename/restructure into a clear
        init-time error instead of an attribute-error mid-forward.
        """
        inner = getattr(language_model, "model", None)
        if inner is None:
            raise RuntimeError(
                "language_model.model attribute missing; mlx_vlm version "
                "drift detected. Expected the Gemma4 text backbone."
            )
        embed_tokens = getattr(inner, "embed_tokens", None)
        if embed_tokens is None or not callable(embed_tokens):
            raise RuntimeError(
                "language_model.model.embed_tokens missing or not callable; "
                "mlx_vlm version drift detected."
            )
        return embed_tokens

    def text_model(self) -> Any:
        return self._language_model

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        if self._embed_tokens_fn is None or self._embed_scale is None:
            raise RuntimeError(
                "embed_tokens_fn not resolved; construct via "
                "Gemma4MultimodalAdapter.from_loaded_model."
            )
        return self._embed_tokens_fn(input_ids) * self._embed_scale

    def encode_multimodal(
        self,
        features: list[MultiModalFeatureSpec],
    ) -> list[Gemma4VisionEncodeResult]:
        """Encode pre-patchified image features into LM hidden space.

        vLLM's Gemma4 processor emits ``pixel_values`` already patchified
        as ``(patches, patch_size**2 * 3)`` in ``[0, 1]`` plus per-patch
        ``pixel_position_ids`` (``(-1, -1)`` on padding rows), so the
        mlx-vlm ``VisionModel.__call__`` — which expects raw ``(B, 3, H,
        W)`` images and patchifies internally — cannot be reused whole.
        This mirrors upstream vLLM's ``Gemma4 _process_image_input``
        stage by stage against the mlx-vlm tower's submodules:
        rescale + ``input_proj`` + position embeddings → encoder →
        pooler (strip padding) → ``embed_vision``.
        """
        if self._embed_vision is None or (
            self._vision_tower is None and self._vision_embedder is None
        ):
            raise RuntimeError(
                "vision stack not loaded; encode_multimodal unavailable. "
                "Construct via Gemma4MultimodalAdapter.from_loaded_model."
            )

        outputs: list[Gemma4VisionEncodeResult] = []
        for feature in features:
            if feature.modality != "image":
                raise NotImplementedError(
                    f"Feature {feature.identifier!r}: encode_multimodal "
                    "currently supports image features only; got "
                    f"modality={feature.modality!r}."
                )
            if feature.data is None:
                raise ValueError(
                    f"Feature {feature.identifier!r}: feature.data is "
                    "required for vision encoding."
                )

            pixel_values = self._feature_array(feature, "pixel_values", ndim=2)
            position_ids = self._feature_array(
                feature, "pixel_position_ids", ndim=2
            ).astype(mx.int32)
            if pixel_values.shape[0] != position_ids.shape[0]:
                raise ValueError(
                    f"Feature {feature.identifier!r}: pixel_values has "
                    f"{pixel_values.shape[0]} patches but pixel_position_ids "
                    f"has {position_ids.shape[0]}."
                )

            hidden_states = self._encode_image(pixel_values, position_ids)

            num_embeds = feature.mm_position.get_num_embeds()
            if int(hidden_states.shape[0]) != num_embeds:
                raise ValueError(
                    f"Feature {feature.identifier!r}: vision tower produced "
                    f"{int(hidden_states.shape[0])} embeddings, but "
                    f"mm_position.get_num_embeds()={num_embeds}."
                )
            outputs.append(Gemma4VisionEncodeResult(hidden_states=hidden_states))

        return outputs

    def _encode_image(self, pixel_values: mx.array, position_ids: mx.array) -> mx.array:
        """Encode one patchified image; return ``(tokens, hidden)``."""
        if self._vision_tower is not None:
            return self._encode_image_tower(pixel_values, position_ids)
        return self._encode_image_unified(pixel_values, position_ids)

    def _encode_image_unified(
        self, pixel_values: mx.array, position_ids: mx.array
    ) -> mx.array:
        """Encoder-free path for ``gemma4_unified`` (12B).

        Mirrors upstream vLLM's ``Gemma4Unified _process_image_input``:
        the processor already emits pooled patches, so the embedder's
        LayerNorm/Linear stack plus additive position embeddings is the
        whole vision path, and padding rows (position ``(-1, -1)``) are
        stripped after projection instead of by a pooler mask.
        """
        embedder = self._vision_embedder
        embed_vision = self._embed_vision
        assert embedder is not None and embed_vision is not None

        pv = pixel_values[None]  # (1, patches, patch_pixels)
        pos = position_ids[None]  # (1, patches, 2)
        projected = embed_vision(embedder(pv, pos))

        padding = mx.all(pos == -1, axis=-1)
        n_valid = int((~padding[0]).astype(mx.int32).sum().item())
        return projected[0, :n_valid]

    def _encode_image_tower(
        self, pixel_values: mx.array, position_ids: mx.array
    ) -> mx.array:
        """Run one patchified image through the tower; return (tokens, hidden).

        Follows ``transformers`` ``Gemma4VisionPatchEmbedder.forward``
        (rescale ``2 * (x - 0.5)`` happens inside the embedder, so the
        processor output is plain ``[0, 1]``) and upstream vLLM's
        ``_process_image_input`` (dynamic ``output_length = patches //
        pooling_kernel_size**2``, padding stripped via the pooler's valid
        mask).
        """
        # ``encode_multimodal`` rejects an unloaded tower before reaching
        # here; bind locally so the optional members narrow.
        tower = self._vision_tower
        embed_vision = self._embed_vision
        assert tower is not None and embed_vision is not None
        embedder = tower.patch_embedder
        weight_dtype = embedder.input_proj.weight.dtype

        patches = position_ids.shape[0]
        pv = pixel_values[None]  # (1, patches, patch_pixels)
        pos = position_ids[None]  # (1, patches, 2)
        padding = mx.all(pos == -1, axis=-1)  # (1, patches)

        # Patch embedding: rescale + linear + additive position embeddings.
        # ``_position_embeddings`` one-hots the raw positions, so clamp the
        # ``-1`` padding rows first; the same helper zeroes them afterward.
        hidden = embedder.input_proj(
            (2.0 * (pv - 0.5)).astype(weight_dtype)
        ) + embedder._position_embeddings(mx.maximum(pos, 0), padding)

        # Bidirectional attention over valid patches; same -1e4 fill as
        # ``VisionModel.__call__`` (padded query rows must not become
        # all ``-inf``).
        valid = ~padding
        attn_mask = mx.expand_dims(valid, 1) * mx.expand_dims(valid, 2)
        mask_fill = mx.array(-1e4, dtype=hidden.dtype)
        attn_mask = mx.where(attn_mask, mx.array(0.0, dtype=hidden.dtype), mask_fill)[
            :, None
        ]

        hidden = tower.encoder(hidden, pos, attn_mask)

        output_length = patches // tower.pooling_kernel_size**2
        pooled, valid_mask = tower.pooler(
            hidden, pos, padding, output_length=output_length
        )
        # With ``output_length = patches // kernel**2`` the pooler always
        # takes its averaging path (the pass-through branch needs
        # ``patches == output_length``, impossible for kernel > 1), whose
        # returned mask is True on valid pooled rows.
        n_valid = int(valid_mask[0].astype(mx.int32).sum().item())
        pooled = pooled[:, :n_valid]

        if getattr(tower.config, "standardize", False):
            pooled = (pooled - tower.std_bias) * tower.std_scale

        return embed_vision(pooled)[0]

    def _feature_array(
        self, feature: MultiModalFeatureSpec, key: str, *, ndim: int
    ) -> mx.array:
        """Fetch a per-feature tensor as MLX, squeezing a leading batch axis."""
        value = self._as_mlx(self._feature_value(feature.data, key))
        if len(value.shape) == ndim + 1 and value.shape[0] == 1:
            value = value[0]
        if len(value.shape) != ndim:
            raise ValueError(
                f"Feature {feature.identifier!r}: {key} must be {ndim}-D "
                f"(optionally with a leading batch axis); got {value.shape}."
            )
        return value

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        """Return ``((3, 1, seq_len) int32 positions, mrope_position_delta)``.

        Gemma4 uses plain 1-D rotary positions (no Qwen-style mRoPE); the
        contract's 3-axis shape is satisfied by replicating the 1-D arange
        with a zero delta.
        """
        del mm_features
        seq_len = len(input_tokens)
        if not seq_len:
            return mx.zeros((3, 1, 0), dtype=mx.int32), 0
        positions = mx.arange(seq_len, dtype=mx.int32)
        return mx.broadcast_to(positions[None, None, :], (3, 1, seq_len)), 0

    def call_lm(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> Any:
        """Invoke the Gemma4 language model with runner-built embeds.

        Gemma4's LM takes no ``position_ids``; rotary offsets come from the
        paged context.  ``per_layer_inputs`` (the Gemma3n-style PLE path on
        2B/4B checkpoints) is recomputed here from ``input_ids``, which the
        runner passes alongside the spliced embeds.
        """
        del visual_pos_masks, position_ids
        if self._language_model is None:
            raise RuntimeError(
                "language_model not loaded; call_lm unavailable. "
                "Construct via Gemma4MultimodalAdapter.from_loaded_model."
            )
        if deepstack_visual_embeds is not None:
            raise RuntimeError("Gemma4 does not expose deepstack visual residuals.")
        return self._language_model(
            None,
            inputs_embeds=inputs_embeds,
            cache=cache,
            per_layer_inputs=self._per_layer_inputs(input_ids),
        )

    def _per_layer_inputs(self, input_ids: mx.array) -> mx.array | None:
        """Compute PLE inputs from token ids, zeroing multimodal slots.

        Mirrors ``mlx_vlm.Model.get_input_embeddings``: per-layer embeddings
        are looked up for text tokens only; image/audio/video placeholder
        ids map to row 0.  Returns None for checkpoints without PLE
        (26B/31B), where the backbone skips the projection entirely.
        """
        # ``call_lm`` rejects an unloaded language model before reaching here.
        language_model = self._language_model
        assert language_model is not None
        backbone = language_model.model
        if not getattr(backbone, "hidden_size_per_layer_input", 0):
            return None
        mm_mask = mx.zeros(input_ids.shape, dtype=mx.bool_)
        for token_id in (
            self._image_token_id,
            self._audio_token_id,
            self._video_token_id,
        ):
            if token_id is not None:
                mm_mask = mm_mask | (input_ids == token_id)
        tokens = mx.where(mm_mask, mx.zeros_like(input_ids), input_ids)
        return backbone.get_per_layer_inputs(tokens)

    @staticmethod
    def _as_mlx(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return torch_to_mlx(value)
        return value

    @staticmethod
    def _feature_value(data: MultiModalKwargsItem, key: str) -> Any:
        return data[key].data
