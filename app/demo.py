"""Gradio demo: upload or record Arabic speech, get the transcription, a confidence score and alternatives.

    python app/demo.py --model outputs/whisper_small/final
    python app/demo.py --model openai/whisper-small --share        # zero-shot baseline, public link

Shows, per request: transcription (in the same normalised format the model was trained/evaluated on), average
confidence, per-chunk segments with time stamps, n-best alternatives (beam search), real-time factor, and
warnings (long audio chunked, silence skipped, possible repeated/hallucinated output).
"""
from __future__ import annotations

import argparse
import glob
import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import gradio as gr  # noqa: E402

from arasr.infer import Transcriber  # noqa: E402
from arasr.text import PAPER  # noqa: E402

_CACHE: dict = {}


def get_transcriber(model: str) -> Transcriber:
    if model not in _CACHE:
        _CACHE.clear()  # keep one model in memory
        _CACHE[model] = Transcriber(model)
    return _CACHE[model]


def build_demo(model: str, extra_models: list[str]) -> gr.Blocks:
    def run(audio_path, model_choice, beam_size, n_best, clean_output):
        if not audio_path:
            return "Please upload or record some audio first.", "", [], "", ""
        tr = get_transcriber(model_choice)
        res = tr.transcribe(audio_path, beam_size=int(beam_size), n_best=int(n_best),
                            norm=PAPER if clean_output else None, no_repeat_ngram_size=0)
        conf = "n/a" if res.confidence is None else f"{100 * res.confidence:.0f}%"
        rows = [[f"{s.start:.1f}-{s.end:.1f}", s.text, "n/a" if s.confidence is None else f"{100 * s.confidence:.0f}%"]
                for s in res.segments]
        alts = "\n".join(f"{i + 1}. {t}   ({'n/a' if c is None else f'{100 * c:.0f}%'})" for i, (t, c) in enumerate(res.n_best)) \
            if len(res.n_best) > 1 else "(set beam size >= 2 and n-best >= 2 to see alternatives; single-chunk audio only)"
        info = (f"audio {res.duration_s:.1f} s | processing {res.elapsed_s:.1f} s | real-time factor {res.rtf:.2f} | "
                f"device {tr.device}")
        warn = "\n".join(f"- {f}" for f in res.flags)
        return res.text, conf, rows, alts, (info + ("\n\nWarnings:\n" + warn if warn else ""))

    with gr.Blocks(title="Arabic speech recognition (Whisper fine-tuned)") as demo:
        gr.Markdown("# Arabic speech recognition\nUpload an audio file or record with the microphone. "
                    "Output has no diacritics or punctuation (the format the model was trained on). "
                    "Dialects the model has not been adapted to can fail; check the confidence and the warnings.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech")
                model_dd = gr.Dropdown(choices=[model] + extra_models, value=model, label="Model (fine-tuned vs zero-shot)")
                beam = gr.Slider(1, 8, value=1, step=1, label="Beam size (1 = greedy)")
                nbest = gr.Slider(1, 5, value=1, step=1, label="Alternatives (n-best, needs beam >= n)")
                clean = gr.Checkbox(value=True, label="Normalise output (no diacritics / punctuation)")
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                tb_kw = dict(label="Transcription", lines=4, rtl=True)
                _params = inspect.signature(gr.Textbox.__init__).parameters
                if "show_copy_button" in _params:      # Gradio 4/5
                    tb_kw["show_copy_button"] = True
                elif "buttons" in _params:             # Gradio 6+
                    tb_kw["buttons"] = ["copy"]
                text = gr.Textbox(**tb_kw)
                conf = gr.Textbox(label="Average confidence")
                segs = gr.Dataframe(headers=["time (s)", "text", "confidence"], label="Segments", wrap=True)
                alts = gr.Textbox(label="Alternative hypotheses", lines=4, rtl=True)
                info = gr.Textbox(label="Details and warnings", lines=4)
        btn.click(run, [audio, model_dd, beam, nbest, clean], [text, conf, segs, alts, info])
        examples = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "examples", "*.wav")))
        if examples:
            gr.Examples(examples=[[e] for e in examples], inputs=[audio], label="Examples")
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/whisper_small/final")
    ap.add_argument("--extra-models", nargs="*", default=["openai/whisper-small"], help="other models shown in the dropdown")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_demo(a.model, [m for m in a.extra_models if m != a.model]).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
