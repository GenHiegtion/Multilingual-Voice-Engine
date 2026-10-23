"""Standard Text-to-Speech tab builder for Voice-Engine Studio UI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from voice_engine.core.recorder import save_generation_session

if TYPE_CHECKING:
    from voice_engine.core.engine import VoiceEngine


def format_audio_for_gradio(audio: np.ndarray, sample_rate: int = 48000) -> tuple[int, np.ndarray]:
    """Convert float32 [-1, 1] audio array to int16 format expected by Gradio."""
    if audio.dtype != np.int16:
        clipped = np.clip(audio, -1.0, 1.0)
        int16_audio = (clipped * 32767.0).astype(np.int16)
    else:
        int16_audio = audio
    return sample_rate, int16_audio


def build_tts_tab(engine: VoiceEngine, lang_choices: list[tuple[str, str]]) -> None:
    """Construct Tab 1: Standard Text-to-Speech."""
    import gradio as gr

    def synthesize_standard(
        text: str,
        voice_desc: str | None,
        lang: str,
        speed: float,
        cfg_val: float,
        timesteps: int,
        seed: int | None,
    ) -> tuple[int, np.ndarray]:
        if not text.strip():
            raise gr.Error("Please enter text to synthesize.")
        desc = voice_desc.strip() if voice_desc and voice_desc.strip() else None
        try:
            wav, metrics = engine.synthesize(
                text=text,
                language=lang,
                voice_description=desc,
                speed=float(speed),
                cfg_value=cfg_val,
                timesteps=int(timesteps),
                seed=int(seed) if seed is not None and seed >= 0 else None,
                return_metrics=True,
            )
            save_generation_session(
                feature="tts",
                input_params={
                    "text": text,
                    "voice_description": desc,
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
            raise gr.Error(f"TTS Error: {exc}") from exc

    with gr.Tab("🗣️ Text-to-Speech"):
        with gr.Row():
            with gr.Column(scale=3):
                tts_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Enter text to synthesize into speech...",
                    lines=3,
                )
                tts_desc = gr.Textbox(
                    label="Voice Description (Optional)",
                    placeholder="e.g. A cheerful female, calm radio host (leave blank for default)...",
                    lines=2,
                )
                with gr.Row():
                    tts_lang = gr.Dropdown(
                        choices=lang_choices,
                        value="auto",
                        label="Language",
                    )
                    tts_seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0)
                with gr.Accordion("Advanced Synthesis Settings", open=False), gr.Row():
                    tts_speed = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        label="Speed Modifier",
                    )
                    tts_cfg = gr.Slider(minimum=1.0, maximum=5.0, value=2.0, step=0.1, label="CFG Scale")
                    tts_steps = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Timesteps")
                tts_btn = gr.Button("Generate Speech", variant="primary")

            with gr.Column(scale=2):
                tts_output = gr.Audio(label="Synthesized Audio", type="numpy")

        tts_btn.click(
            fn=synthesize_standard,
            inputs=[tts_input, tts_desc, tts_lang, tts_speed, tts_cfg, tts_steps, tts_seed],
            outputs=[tts_output],
        )
