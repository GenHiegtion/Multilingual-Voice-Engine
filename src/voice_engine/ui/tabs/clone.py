"""Fast Voice Cloning tab builder for Voice-Engine Studio UI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voice_engine.core.recorder import save_generation_session
from voice_engine.ui.tabs.tts import format_audio_for_gradio

if TYPE_CHECKING:
    import numpy as np

    from voice_engine.core.engine import VoiceEngine


def build_voice_clone_tab(engine: VoiceEngine, lang_choices: list[tuple[str, str]]) -> None:
    """Construct Tab 3: Fast Voice Cloning."""
    import gradio as gr

    def synthesize_voice_clone(
        text: str,
        ref_audio: str | None,
        style_desc: str | None,
        lang: str,
        speed: float,
        cfg_val: float,
        timesteps: int,
        seed: int | None,
    ) -> tuple[int, np.ndarray]:
        if not text.strip():
            raise gr.Error("Please enter text to synthesize.")
        if not ref_audio:
            raise gr.Error("Please upload a reference audio file.")
        try:
            wav, metrics = engine.synthesize(
                text=text,
                reference_wav=ref_audio,
                voice_description=style_desc if style_desc and style_desc.strip() else None,
                language=lang,
                speed=float(speed),
                cfg_value=cfg_val,
                timesteps=int(timesteps),
                seed=int(seed) if seed is not None and seed >= 0 else None,
                return_metrics=True,
            )
            save_generation_session(
                feature="voice_clone",
                input_params={
                    "text": text,
                    "reference_audio": Path(ref_audio).name if ref_audio else None,
                    "style_description": style_desc if style_desc and style_desc.strip() else None,
                    "language": lang,
                    "speed": float(speed),
                    "cfg_value": cfg_val,
                    "timesteps": int(timesteps),
                    "seed": int(seed) if seed is not None and seed >= 0 else None,
                },
                audio_data=wav,
                sample_rate=engine.sample_rate,
                metrics=metrics,
            )
            return format_audio_for_gradio(wav, engine.sample_rate)
        except Exception as exc:
            raise gr.Error(f"Voice Clone Error: {exc}") from exc

    with gr.Tab("🎛️ Voice Cloning"):
        with gr.Row():
            with gr.Column(scale=3):
                vc_audio = gr.Audio(label="Reference Audio (WAV)", type="filepath")
                vc_text = gr.Textbox(
                    label="Target Text",
                    placeholder="Enter text to speak using the cloned voice...",
                    lines=3,
                )
                vc_style = gr.Textbox(
                    label="Optional Style / Emotion Guidance",
                    placeholder="Enthusiastic, cheerful, professional",
                )
                with gr.Row():
                    vc_lang = gr.Dropdown(choices=lang_choices, value="auto", label="Language")
                    vc_seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0)
                with gr.Accordion("Advanced Settings", open=False), gr.Row():
                    vc_speed = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        label="Speed Modifier",
                    )
                    vc_cfg = gr.Slider(minimum=1.0, maximum=5.0, value=2.0, step=0.1, label="CFG Scale")
                    vc_steps = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Timesteps")
                vc_btn = gr.Button("Clone Voice & Synthesize", variant="primary")

            with gr.Column(scale=2):
                vc_output = gr.Audio(label="Cloned Audio Output", type="numpy")

        vc_btn.click(
            fn=synthesize_voice_clone,
            inputs=[vc_text, vc_audio, vc_style, vc_lang, vc_speed, vc_cfg, vc_steps, vc_seed],
            outputs=[vc_output],
        )
