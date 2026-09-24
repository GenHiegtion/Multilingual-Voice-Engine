"""Unit tests for Gradio UI tabs construction and audio formatting."""

from __future__ import annotations

import numpy as np

from voice_engine.core.engine import VoiceEngine
from voice_engine.ui.app import LANG_CHOICES, create_ui
from voice_engine.ui.tabs import (
    build_info_tab,
    build_settings_tab,
    build_tts_tab,
    build_ultimate_clone_tab,
    build_voice_clone_tab,
    build_voice_design_tab,
    format_audio_for_gradio,
)


def test_format_audio_for_gradio():
    """Verify format_audio_for_gradio returns sample rate and int16 array."""
    float_audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    sr, int16_audio = format_audio_for_gradio(float_audio, sample_rate=48000)
    assert sr == 48000
    assert int16_audio.dtype == np.int16
    assert len(int16_audio) == 3


def test_create_ui_structure(test_engine: VoiceEngine):
    """Verify create_ui builds a valid Gradio Blocks instance with all tabs."""
    demo = create_ui(engine=test_engine)
    assert demo is not None
    # Verify export aliases exist
    assert callable(build_tts_tab)
    assert callable(build_voice_design_tab)
    assert callable(build_voice_clone_tab)
    assert callable(build_ultimate_clone_tab)
    assert callable(build_settings_tab)
    assert callable(build_info_tab)
    assert len(LANG_CHOICES) >= 8
