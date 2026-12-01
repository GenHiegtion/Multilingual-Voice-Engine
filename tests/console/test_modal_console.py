"""The console's copy of the GPU app's names and autoscaler values must match src/modal_app.py."""

from __future__ import annotations

import pytest

pytest.importorskip("modal")

import modal_app  # noqa: E402  (after the skip: needs the Modal SDK)
import modal_console  # noqa: E402


def test_gpu_app_name_matches() -> None:
    assert modal_console.GPU_APP_NAME == modal_app.APP_NAME
    assert modal_app.VoiceCloning.__name__ == modal_console.GPU_CLASS_NAME


def test_deploy_defaults_match_modal_app() -> None:
    assert dict(modal_console.DEPLOY_DEFAULTS) == {
        "min_containers": modal_app.MIN_CONTAINERS,
        "max_containers": modal_app.MAX_CONTAINERS,
        "scaledown_window": modal_app.SCALEDOWN_WINDOW_SECONDS,
        "buffer_containers": 0,
    }
