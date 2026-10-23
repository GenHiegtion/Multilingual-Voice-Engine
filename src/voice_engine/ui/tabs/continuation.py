"""Ultimate Cloning (Continuation) tab builder for Voice-Engine Studio UI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voice_engine.core.recorder import save_generation_session
from voice_engine.ui.tabs.tts import format_audio_for_gradio

if TYPE_CHECKING:
    import numpy as np

    from voice_engine.core.engine import VoiceEngine


def build_ultimate_clone_tab(engine: VoiceEngine, lang_choices: list[tuple[str, str]]) -> None:
    """Construct Tab 4: Ultimate Cloning (Continuation)."""
    import gradio as gr

    def synthesize_ultimate_clone(
        text: str,
        ref_audio: str | None,
        prompt_text: str,
        lang: str,
        speed: float,
        cfg_val: float,
        timesteps: int,
        seed: int | None,
    ) -> tuple[int, np.ndarray]:
        if not text.strip():
            raise gr.Error("Please enter target continuation text.")
        if not ref_audio:
            raise gr.Error("Please upload reference audio.")
        if not prompt_text.strip():
            raise gr.Error("Please provide the exact transcript of the reference audio.")
        try:
            wav, metrics = engine.synthesize(
                text=text,
                prompt_wav=ref_audio,
                prompt_text=prompt_text.strip(),
                language=lang,
                speed=float(speed),
                cfg_value=cfg_val,
                timesteps=int(timesteps),
                seed=int(seed) if seed is not None and seed >= 0 else None,
                return_metrics=True,
            )
            save_generation_session(
                feature="ultimate_clone",
                input_params={
                    "text": text,
                    "reference_audio": Path(ref_audio).name if ref_audio else None,
                    "prompt_text": prompt_text.strip(),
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
            raise gr.Error(f"Ultimate Clone Error: {exc}") from exc

    with gr.Tab("🎙️ Ultimate Cloning"):
        with gr.Row():
            with gr.Column(scale=3):
                uc_audio = gr.Audio(label="Reference Audio (WAV)", type="filepath")
                uc_prompt_text = gr.Textbox(
                    label="Reference Audio Exact Transcript",
                    placeholder="Exact verbatim transcript of the uploaded reference audio...",
                    lines=2,
                )
                uc_text = gr.Textbox(
                    label="Target Continuation Text",
                    placeholder="Speech text following reference speaker style...",
                    lines=3,
                )
                with gr.Row():
                    uc_lang = gr.Dropdown(choices=lang_choices, value="auto", label="Language")
                    uc_seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0)
                with gr.Accordion("Advanced Settings", open=False), gr.Row():
                    uc_speed = gr.Slider(
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        label="Speed Modifier",
                    )
                    uc_cfg = gr.Slider(minimum=1.0, maximum=5.0, value=2.0, step=0.1, label="CFG Scale")
                    uc_steps = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Timesteps")
                uc_btn = gr.Button("Perform Ultimate Cloning", variant="primary")

            with gr.Column(scale=2):
                uc_output = gr.Audio(label="Ultimate Clone Output", type="numpy")

        uc_btn.click(
            fn=synthesize_ultimate_clone,
            inputs=[uc_text, uc_audio, uc_prompt_text, uc_lang, uc_speed, uc_cfg, uc_steps, uc_seed],
            outputs=[uc_output],
        )
