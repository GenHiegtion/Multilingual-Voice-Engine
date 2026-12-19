"""Adapter wrapping VoxCPM model inference with per-block locking and prompt caching."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections import OrderedDict
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("voice_engine.core.voxcpm_adapter")

__all__ = ["PromptCacheLRU", "VoxCPMAdapter", "build_chained_cache"]


def _to_numpy_audio(data: Any) -> np.ndarray:
    """Safely convert model output piece (tensor, tuple, array) to float32 NumPy array."""
    if isinstance(data, tuple):
        data = data[0]
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "squeeze") and getattr(data, "ndim", 0) > 1:
        data = data.squeeze(0)
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "numpy"):
        data = data.numpy()
    return np.asarray(data, dtype=np.float32)


def build_chained_cache(
    base_cache: dict[str, Any],
    prev_text: str,
    prev_feats: list[Any],
) -> dict[str, Any] | None:
    """Build a ``ref_continuation`` cache that continues from the previous block.

    Keeps the original reference audio (timbre anchor) and uses only the single
    previous block as continuation context, so the context never grows with text length.
    Returns None when chaining does not apply (non-reference cache or no features).
    """
    if not prev_feats or base_cache.get("mode") != "reference" or "ref_audio_feat" not in base_cache:
        return None

    import torch

    return {
        "ref_audio_feat": base_cache["ref_audio_feat"],
        "prompt_text": prev_text,
        "audio_feat": torch.stack(prev_feats, dim=0),
        "mode": "ref_continuation",
    }


class PromptCacheLRU:
    """Thread-safe LRU cache for VoxCPM prompt caches and reference audio features."""

    def __init__(self, capacity: int = 16) -> None:
        self.capacity = max(1, capacity)
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve cached prompt cache by key, moving it to MRU."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        """Store prompt cache by key, evicting LRU entry if capacity is exceeded."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            if len(self._cache) > self.capacity:
                evicted_key, _ = self._cache.popitem(last=False)
                log.debug("PromptCacheLRU evicted oldest entry for key: %s", evicted_key)

    def clear(self) -> None:
        """Clear all entries in the cache."""
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


class VoxCPMAdapter:
    """Thread-safe adapter wrapping VoxCPM instance with per-block locking."""

    def __init__(self, voxcpm: Any, cache_capacity: int = 16) -> None:
        self._voxcpm = voxcpm
        self._lock = threading.Lock()
        self.prompt_cache = PromptCacheLRU(capacity=cache_capacity)

    @property
    def lock(self) -> threading.Lock:
        """Underlying threading lock protecting model inference."""
        return self._lock

    @property
    def raw_model(self) -> Any:
        """Reference to the underlying VoxCPM model instance."""
        return self._voxcpm

    @staticmethod
    def apply_seed(seed: int | None) -> None:
        """Seed every torch RNG so the next block draws the same noise for the same seed."""
        if seed is None:
            return
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
            with contextlib.suppress(Exception):
                torch.mps.manual_seed(seed)

    @staticmethod
    def chain_cache(
        base_cache: dict[str, Any], prev_text: str, prev_feats: list[Any]
    ) -> dict[str, Any] | None:
        """Continuation cache from a finished block; see ``build_chained_cache``."""
        return build_chained_cache(base_cache, prev_text, prev_feats)

    def get_or_build_prompt_cache(
        self,
        cache_key: str,
        reference_wav_path: str | Path | None = None,
        prompt_wav_path: str | Path | None = None,
        prompt_text: str | None = None,
    ) -> dict[str, Any] | None:
        """Retrieve existing prompt cache or build and cache a new one."""
        cached = self.prompt_cache.get(cache_key)
        if cached is not None:
            log.debug("PromptCacheLRU hit for key: %s", cache_key)
            return cached

        if not hasattr(self._voxcpm, "tts_model") or not hasattr(
            self._voxcpm.tts_model, "build_prompt_cache"
        ):
            return None

        ref_str = str(reference_wav_path) if reference_wav_path is not None else None
        prompt_str = str(prompt_wav_path) if prompt_wav_path is not None else None

        if ref_str is None and prompt_str is None:
            return None

        log.debug("Building new prompt cache for key: %s", cache_key)
        try:
            cache = self._voxcpm.tts_model.build_prompt_cache(
                prompt_text=prompt_text,
                prompt_wav_path=prompt_str,
                reference_wav_path=ref_str,
            )
            self.prompt_cache.put(cache_key, cache)
            return cache
        except Exception as exc:
            log.warning("Failed to build prompt cache for %s: %s", cache_key, exc)
            return None

    def generate_block(
        self,
        text: str,
        cancel_event: threading.Event | None = None,
        prompt_cache: dict[str, Any] | None = None,
        timeout_step: float = 0.05,
        collect_feats: list[Any] | None = None,
        **kwargs: Any,
    ) -> Generator[np.ndarray, None, None]:
        """Synthesize a single text block with per-block lock acquisition.

        Waits for lock in non-blocking increments checking ``cancel_event``.
        Releases the lock and closes inner generators unconditionally on exit.

        When ``collect_feats`` is given and a prompt cache is used, the latent patch
        generated at each step (shape ``(patch, dim)``) is appended to it so the caller
        can chain this block as context for the next one.
        """
        # Wait for lock acquisition while remaining responsive to cancellation
        while not self._lock.acquire(timeout=timeout_step):
            if cancel_event is not None and cancel_event.is_set():
                log.info("Generation cancelled while waiting for inference lock.")
                return

        try:
            # Check cancel event immediately after acquiring lock
            if cancel_event is not None and cancel_event.is_set():
                log.info("Generation cancelled immediately after acquiring lock.")
                return

            inner: Any = None
            # If prompt cache is provided and tts_model has _generate_with_prompt_cache
            if (
                prompt_cache is not None
                and hasattr(self._voxcpm, "tts_model")
                and hasattr(self._voxcpm.tts_model, "_generate_with_prompt_cache")
            ):
                cfg_val = kwargs.get("cfg_value", 2.0)
                timesteps = kwargs.get("inference_timesteps", 10)
                min_len = kwargs.get("min_len", 2)
                max_len = kwargs.get("max_len", 4096)
                generate_result = self._voxcpm.tts_model._generate_with_prompt_cache(
                    target_text=text,
                    prompt_cache=prompt_cache,
                    min_len=min_len,
                    max_len=max_len,
                    inference_timesteps=timesteps,
                    cfg_value=cfg_val,
                    retry_badcase=False,
                    streaming=True,
                )
                try:
                    for item in generate_result:
                        if cancel_event is not None and cancel_event.is_set():
                            log.info("Generation cancelled during chunk streaming.")
                            return
                        if collect_feats is not None and isinstance(item, tuple) and len(item) >= 3:
                            feat_seq = item[2]
                            if feat_seq:
                                newest = feat_seq[-1].detach().cpu()
                                collect_feats.append(newest.reshape(*newest.shape[-2:]))
                        yield _to_numpy_audio(item)
                finally:
                    if hasattr(generate_result, "close") and callable(generate_result.close):
                        generate_result.close()
            else:
                # Use public generate_streaming API or fallback to _generate
                kwargs_copy = dict(kwargs)
                kwargs_copy.setdefault("retry_badcase", False)
                kwargs_copy.setdefault("normalize", False)

                if hasattr(self._voxcpm, "generate_streaming") and callable(self._voxcpm.generate_streaming):
                    inner = self._voxcpm.generate_streaming(text=text, **kwargs_copy)
                elif hasattr(self._voxcpm, "_generate") and callable(self._voxcpm._generate):
                    inner = self._voxcpm._generate(text=text, streaming=True, **kwargs_copy)
                else:
                    raise RuntimeError("VoxCPM model does not support streaming inference.")

                try:
                    for chunk in inner:
                        if cancel_event is not None and cancel_event.is_set():
                            log.info("Generation cancelled during chunk streaming.")
                            return
                        yield _to_numpy_audio(chunk)
                finally:
                    if hasattr(inner, "close") and callable(inner.close):
                        inner.close()
        finally:
            self._lock.release()
