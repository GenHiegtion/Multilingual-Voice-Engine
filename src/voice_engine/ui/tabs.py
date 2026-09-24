"""Gradio tab builder functions for Voice-Engine Studio UI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from voice_engine.core.config import Settings, resolve_model_path
from voice_engine.core.device import resolve_device, resolve_optimize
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
                        value="en",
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
                    vd_lang = gr.Dropdown(choices=lang_choices, value="en", label="Language")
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
                    vc_lang = gr.Dropdown(choices=lang_choices, value="en", label="Language")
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
                    uc_lang = gr.Dropdown(choices=lang_choices, value="en", label="Language")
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


def build_settings_tab(cfg: Settings, engine: VoiceEngine) -> None:
    """Construct Tab 5: Settings & Diagnostics."""
    import gradio as gr

    dev = resolve_device(cfg.device)
    opt = resolve_optimize(dev)
    resolved_model = resolve_model_path(cfg.model_name)
    is_local = Path(resolved_model).exists()
    model_status = "**(Local Checkpoint)**" if is_local else "(HuggingFace Hub)"

    with gr.Tab("⚙️ Settings & Info"):
        gr.Markdown(
            f"""
            ### 💻 System & Model Status
            - **Configured Model:** `{cfg.model_name}`
            - **Resolved Model Path:** `{resolved_model}` {model_status}
            - **Configured Device:** `{cfg.device}`
            - **Resolved Device:** `{dev}`
            - **Torch Compile (optimize):** `{opt}` *(MPS/CPU: False, CUDA: True)*
            - **Sample Rate:** `{engine.sample_rate} Hz`
            - **Max Audio Limit:** `{cfg.max_audio_seconds}s`
            - **Request Timeout:** `{cfg.request_timeout}s`

            ### 🌐 Supported Languages (8)
            `en` (English), `vi` / `vn` (Vietnamese), `zh` (Chinese), `fr` (French),
            `es` (Spanish), `pt` (Portuguese), `hi` (Hindi), `ar` (Arabic)
            """
        )
