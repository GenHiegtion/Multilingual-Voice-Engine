"""Voice Design tab builder for Voice-Engine Studio UI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from voice_engine.core.recorder import save_generation_session
from voice_engine.ui.tabs.tts import format_audio_for_gradio

if TYPE_CHECKING:
    import numpy as np

    from voice_engine.core.engine import VoiceEngine


def build_voice_design_tab(engine: VoiceEngine, lang_choices: list[tuple[str, str]]) -> None:
    """Construct Tab 2: Voice Design."""
    import gradio as gr

    def synthesize_voice_design(
        text: str,
        description: str,
        lang: str,
        speed: float,
        cfg_val: float,
        timesteps: int,
        seed: int | None,
    ) -> tuple[int, np.ndarray]:
        if not text.strip():
            raise gr.Error("Please enter text to synthesize.")
        if not description.strip():
            raise gr.Error("Please provide a voice description.")
        try:
            wav, metrics = engine.synthesize(
                text=text,
                voice_description=description,
                language=lang,
                speed=float(speed),
                cfg_value=cfg_val,
                timesteps=int(timesteps),
                seed=int(seed) if seed is not None and seed >= 0 else None,
                return_metrics=True,
            )
            save_generation_session(
                feature="voice_design",
                input_params={
                    "text": text,
                    "voice_description": description,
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
            raise gr.Error(f"Voice Design Error: {exc}") from exc

    with gr.Tab("🎨 Voice Design"):
        with gr.Row():
            with gr.Column(scale=3):
                vd_text = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Hello, welcome to our interactive voice demonstration!",
                    lines=3,
                )
                vd_desc = gr.Textbox(
                    label="Voice Description (Natural Language Prompt)",
                    placeholder="A warm, confident female radio broadcaster speaking clearly",
                    lines=2,
                )
                with gr.Row():
                    vd_lang = gr.Dropdown(choices=lang_choices, value="auto", label="Language")
                    vd_seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0)
                with gr.Accordion("Advanced Settings", open=False), gr.Row():
                    vd_speed = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        label="Speed Modifier",
                    )
                    vd_cfg = gr.Slider(minimum=1.0, maximum=5.0, value=2.0, step=0.1, label="CFG Scale")
                    vd_steps = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Timesteps")
                vd_btn = gr.Button("Design Voice & Synthesize", variant="primary")

            with gr.Column(scale=2):
                vd_output = gr.Audio(label="Designed Voice Output", type="numpy")

        vd_btn.click(
            fn=synthesize_voice_design,
            inputs=[vd_text, vd_desc, vd_lang, vd_speed, vd_cfg, vd_steps, vd_seed],
            outputs=[vd_output],
        )
