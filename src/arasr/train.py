"""Fine-tune Whisper for Arabic, following the recipe of Talafha et al. (INTERSPEECH 2023), Sec. 4.1:

  * AdamW, learning rate 1e-5, 500 warm-up steps, early stopping with patience 3
  * feature-extraction (convolutional front end) frozen
  * token-level cross-entropy (Whisper's original objective), decoding length 225
  * 16 kHz audio, normalised transcripts (no diacritics / punctuation / Latin)

Deliberate deviations (compute): Whisper-small instead of large-v2, effective batch 32 instead of 256,
a step budget instead of up to 100 epochs, optional LoRA for medium/large. See docs/DOCUMENTATION.md.

    python -m arasr.train --config configs/whisper_small.yaml

NOTE: this module needs torch + transformers (+ peft for LoRA) and a GPU for reasonable speed.
"""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import random
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import yaml

from .audio import Augmenter
from .data import (ManifestDataset, describe_records, filter_records, read_manifest, total_hours)
from .metrics import cer, wer
from .text import config_from_dict, normalize

log = logging.getLogger("arasr.train")


# ----------------------------------------------------------------------------- collator
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        inputs = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(inputs, return_tensors="pt")
        labels = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(labels, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # the model prepends the decoder start token itself, so drop it from the labels if present
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def make_compute_metrics(processor, norm_cfg):
    tok = processor.tokenizer

    def compute_metrics(pred) -> Dict[str, float]:
        pred_ids, label_ids = pred.predictions, pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        pred_ids = np.where(pred_ids == -100, tok.pad_token_id, pred_ids)
        label_ids = np.where(label_ids == -100, tok.pad_token_id, label_ids)
        hyps = [normalize(t, norm_cfg) for t in tok.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [normalize(t, norm_cfg) for t in tok.batch_decode(label_ids, skip_special_tokens=True)]
        return {"wer": wer(refs, hyps), "cer": cer(refs, hyps)}

    return compute_metrics


# ----------------------------------------------------------------------------- helpers
def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict):
    from transformers import WhisperForConditionalGeneration

    m = cfg["model"]
    sa = m.get("spec_augment", {}) or {}
    model = WhisperForConditionalGeneration.from_pretrained(
        m["name"], apply_spec_augment=bool(sa.get("enabled", True)),
        mask_time_prob=float(sa.get("mask_time_prob", 0.05)), mask_feature_prob=float(sa.get("mask_feature_prob", 0.0)))
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = m.get("language", "arabic")
    model.generation_config.task = "transcribe"
    if m.get("freeze_conv_frontend", True):          # paper: feature-extraction layer frozen
        enc = model.model.encoder
        for name in ("conv1", "conv2"):
            if hasattr(enc, name):
                getattr(enc, name).requires_grad_(False)
    lora = m.get("lora", {}) or {}
    if lora.get("enabled"):
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=int(lora.get("r", 32)), lora_alpha=int(lora.get("alpha", 64)),
                                                 lora_dropout=float(lora.get("dropout", 0.05)), bias="none",
                                                 target_modules=["q_proj", "v_proj"]))
        # needed so gradient checkpointing works when the encoder inputs do not require grad
        model.base_model.model.model.encoder.conv1.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True))
        model.print_trainable_parameters()
    return model


def build_training_args(cfg: dict, use_cuda: bool):
    import torch
    from transformers import Seq2SeqTrainingArguments

    t = cfg["train"]
    params = inspect.signature(Seq2SeqTrainingArguments).parameters
    prec = t.get("precision", "auto")
    bf16 = use_cuda and (prec == "bf16" or (prec == "auto" and torch.cuda.is_bf16_supported()))
    fp16 = use_cuda and not bf16 and prec in ("auto", "fp16")
    kw = dict(
        output_dir=t["output_dir"], per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"], gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=float(t["learning_rate"]), warmup_steps=int(t["warmup_steps"]), max_steps=int(t["max_steps"]),
        weight_decay=float(t.get("weight_decay", 0.0)), lr_scheduler_type=t.get("lr_scheduler", "linear"),
        gradient_checkpointing=bool(t.get("gradient_checkpointing", True)), fp16=fp16, bf16=bf16,
        save_strategy="steps", save_steps=int(t["eval_steps"]), eval_steps=int(t["eval_steps"]),
        logging_steps=int(t.get("logging_steps", 25)), save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="wer", greater_is_better=False, predict_with_generate=True,
        generation_max_length=int(t.get("generation_max_length", 225)), report_to=["tensorboard"],
        dataloader_num_workers=int(t.get("num_workers", 2)), remove_unused_columns=False, label_names=["labels"],
        seed=int(cfg.get("seed", 13)),
    )
    kw["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "steps"
    if "gradient_checkpointing_kwargs" in params and kw["gradient_checkpointing"]:
        kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return Seq2SeqTrainingArguments(**kw)


def load_split(path: str, cfg: dict, name: str) -> List[dict]:
    d = cfg["data"]
    recs = filter_records(read_manifest(path), d.get("min_audio_s", 0.5), d.get("max_audio_s", 30.0),
                          norm=config_from_dict(cfg.get("text")))
    log.info("%s: %d utterances, %.2f h", name, len(recs), total_hours(recs))
    return recs



# ----------------------------------------------------------------------------- checkpoint safety net
def upload_checkpoint(api, repo: str, ckpt_dir: str, path_in_repo: str = "latest-checkpoint") -> bool:
    """Copy a Trainer checkpoint (weights + optimizer + scheduler, i.e. everything needed to resume) to a private
    Hub repo. Never raises: a failed upload must not kill a multi-hour training run."""
    try:
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=ckpt_dir, repo_id=repo, repo_type="model", path_in_repo=path_in_repo,
                          delete_patterns="*", commit_message=f"checkpoint {os.path.basename(ckpt_dir)}")
        log.info("uploaded %s -> %s/%s", ckpt_dir, repo, path_in_repo)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("checkpoint upload failed (training continues): %s", e)
        return False


def make_hub_callback(repo: str, api=None):
    from transformers import TrainerCallback
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()

    class HubCheckpointUploader(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                upload_checkpoint(api, repo, os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))
            return control

    return HubCheckpointUploader()

# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-small", action="store_true", help="skip the >=10 h training-data check (smoke tests only)")
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--hub-repo", default=None, help="private Hub repo (user/name): every saved checkpoint is copied there so a dead session cannot lose progress")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    import torch
    from transformers import EarlyStoppingCallback, Seq2SeqTrainer, WhisperProcessor

    set_seed(int(cfg.get("seed", 13)))
    d, t = cfg["data"], cfg["train"]
    norm = config_from_dict(cfg.get("text"))
    train_recs = load_split(d["train_manifest"], cfg, "train")
    dev_recs = load_split(d["dev_manifest"], cfg, "dev")
    hours = total_hours(train_recs)
    min_h = float(d.get("min_train_hours", 10))
    if hours < min_h and not args.allow_small:
        raise SystemExit(f"Training data is {hours:.2f} h < required {min_h} h. Use more data (or --allow-small for smoke tests).")
    if int(t.get("eval_max_samples", 0)):
        dev_recs = dev_recs[: int(t["eval_max_samples"])]

    processor = WhisperProcessor.from_pretrained(cfg["model"]["name"], language=cfg["model"].get("language", "arabic"), task="transcribe")
    model = build_model(cfg)
    aug_cfg = d.get("augment", {}) or {}
    augmenter = Augmenter(speeds=tuple(aug_cfg.get("speeds", (0.9, 1.0, 1.1))), noise_prob=float(aug_cfg.get("noise_prob", 0.2)),
                          snr_db=tuple(aug_cfg.get("snr_db", (10, 30)))) if aug_cfg.get("enabled", True) else None
    train_ds = ManifestDataset(train_recs, processor, train=True, augmenter=augmenter, norm=norm, seed=int(cfg.get("seed", 13)))
    dev_ds = ManifestDataset(dev_recs, processor, train=False, norm=norm)

    targs = build_training_args(cfg, use_cuda=torch.cuda.is_available())
    tr_params = inspect.signature(Seq2SeqTrainer.__init__).parameters
    proc_kw = {"processing_class": processor.feature_extractor} if "processing_class" in tr_params else {"tokenizer": processor.feature_extractor}
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                             data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor, model.config.decoder_start_token_id),
                             compute_metrics=make_compute_metrics(processor, norm),
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=int(t.get("early_stopping_patience", 3)))]
                             + ([make_hub_callback(args.hub_repo)] if args.hub_repo else []),
                             **proc_kw)

    t0 = time.time()
    trainer.train(resume_from_checkpoint=args.resume)
    train_seconds = time.time() - t0

    final_dir = os.path.join(t["output_dir"], "final")
    best = trainer.model
    if cfg["model"].get("lora", {}).get("enabled"):
        best = best.merge_and_unload()                     # fold adapters in: a plain Whisper checkpoint
    best.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    shutil.copy(args.config, os.path.join(final_dir, "train_config.yaml"))

    summary = {
        "model": cfg["model"]["name"], "train_utterances": len(train_recs), "train_hours": round(hours, 3),
        "dev_utterances": len(dev_recs), "train_seconds": round(train_seconds, 1),
        "train_gpu_hours": round(train_seconds / 3600 * max(torch.cuda.device_count(), 1), 3),
        "global_step": trainer.state.global_step, "best_dev_wer": trainer.state.best_metric,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "parameters_millions": round(sum(p.numel() for p in best.parameters()) / 1e6, 1),
        "train_data": describe_records(train_recs),
    }
    with open(os.path.join(final_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("saved %s\n%s", final_dir, json.dumps({k: v for k, v in summary.items() if k != "train_data"}, indent=2))


if __name__ == "__main__":
    main()
