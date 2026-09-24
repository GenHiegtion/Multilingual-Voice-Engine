"""Tab builder components for Voice-Engine Studio UI."""

from voice_engine.ui.tabs.clone import build_voice_clone_tab
from voice_engine.ui.tabs.continuation import build_ultimate_clone_tab
from voice_engine.ui.tabs.design import build_voice_design_tab
from voice_engine.ui.tabs.diagnostics import build_info_tab, build_settings_tab
from voice_engine.ui.tabs.tts import build_tts_tab, format_audio_for_gradio

__all__ = [
    "format_audio_for_gradio",
    "build_tts_tab",
    "build_voice_design_tab",
    "build_voice_clone_tab",
    "build_ultimate_clone_tab",
    "build_settings_tab",
    "build_info_tab",
]
