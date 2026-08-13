#!/usr/bin/env python3
"""Pretrain the lightweight soft-character BiGRU on train-only transcripts.

The script reconstructs clean character sequences from corrupted soft character
posteriors. It saves both a compact semantic-context checkpoint and an official
DeepSolo checkpoint augmented only with the pretrained semantic-context keys.
No image or test-set annotation is read.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from adet.modeling.model.softchar_bigru_vsam_amgfn import (
    SoftCharBiGRUVSAMAMGFN,
)


PRETRAINED_COMPONENTS = (
    "char_embedding.",
    "prompt_position",
    "context_encoder.",
    "from_context.",
    "semantic_classifier.",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", action="append", required=True)
    parser.add_argument(
        "--base-checkpoint",
        dest="base_checkpoint",
        required=True,
        help="Visual-model initialization to which the pretrained BiGRU is merged.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--mask-ratio", type=float, default=0.35)
    parser.add_argument("--smooth-ratio", type=float, default=0.05)
    parser.add_argument("--blank-weight", type=float, default=0.10)
    parser.add_argument("--masked-weight", type=float, default=2.0)
    parser.add_argument("--validation-size", type=int, default=10000)
    parser.add_argument("--validation-batches", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--num-classes", type=int, default=38)
    parser.add_argument("--blank-index", type=int, default=37)
    parser.add_argument("--sequence-length", type=int, default=25)
    parser.add_argument("--max-position", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--char-embed-dim", type=int, default=128)
    parser.add_argument("--gru-hidden-dim", type=int, default=128)
    parser.add_argument("--gru-num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_records(paths, sequence_length, num_classes, blank_index):
    records = []
    source_counts = {}
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        accepted = 0
        for annotation in payload.get("annotations", []):
            rec = annotation.get("rec")
            if not isinstance(rec, list) or len(rec) != sequence_length:
                continue
            if any(not isinstance(value, int) for value in rec):
                continue
            if any(value < 0 or value >= num_classes for value in rec):
                continue
            if all(value == blank_index for value in rec):
                continue
            records.append(rec)
            accepted += 1
        source_counts[str(path)] = accepted
        del payload
    if not records:
        raise RuntimeError("no valid transcription records were loaded")
    return np.asarray(records, dtype=np.uint8), source_counts


def build_module(args):
    module = SoftCharBiGRUVSAMAMGFN(
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes,
        char_embed_dim=args.char_embed_dim,
        gru_hidden_dim=args.gru_hidden_dim,
        gru_num_layers=args.gru_num_layers,
        detach_visual_probs=True,
        char_temperature=1.0,
        freeze_context=False,
        posterior_only=True,
        train_mask_ratio=0.0,
        dropout=args.dropout,
        max_position=args.max_position,
        num_heads=8,
        use_amgfn=True,
    )
    for parameter in module.parameters():
        parameter.requires_grad = False
    for name, parameter in module.named_parameters():
        if any(name == prefix or name.startswith(prefix) for prefix in PRETRAINED_COMPONENTS):
            parameter.requires_grad = True
    return module


def corrupt_targets(target, args):
    one_hot = F.one_hot(target, num_classes=args.num_classes).float()
    posterior = (
        (1.0 - args.smooth_ratio) * one_hot
        + args.smooth_ratio / float(args.num_classes)
    )
    nonblank = target.ne(args.blank_index)
    selected = nonblank & (torch.rand_like(target.float()) < args.mask_ratio)
    mask_kind = torch.rand_like(target.float())

    uniform = torch.full_like(posterior, 1.0 / float(args.num_classes))
    random_ids = torch.randint(
        low=0,
        high=args.blank_index,
        size=target.shape,
        device=target.device,
    )
    random_one_hot = F.one_hot(
        random_ids, num_classes=args.num_classes
    ).to(dtype=posterior.dtype)

    use_uniform = selected & mask_kind.lt(0.5)
    use_random = selected & mask_kind.ge(0.5) & mask_kind.lt(0.8)
    posterior = torch.where(use_uniform.unsqueeze(-1), uniform, posterior)
    posterior = torch.where(use_random.unsqueeze(-1), random_one_hot, posterior)
    return posterior, selected


def semantic_logits(module, posterior):
    sequence_length = posterior.size(1)
    soft_characters = torch.matmul(posterior, module.char_embedding.weight)
    soft_prompts = (
        soft_characters + module.prompt_position[:, :sequence_length]
    )
    context_sequence, _ = module.context_encoder(soft_prompts)
    semantic_sequence = module.from_context(context_sequence)
    return module.semantic_classifier(semantic_sequence)


def reconstruction_loss(logits, target, selected, args):
    per_position = F.cross_entropy(
        logits.reshape(-1, args.num_classes),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    nonblank = target.ne(args.blank_index)
    weights = torch.where(
        nonblank,
        torch.ones_like(per_position),
        torch.full_like(per_position, args.blank_weight),
    )
    weights = torch.where(
        selected,
        weights * args.masked_weight,
        weights,
    )
    return (per_position * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def validate(module, validation_records, args, device):
    module.eval()
    cpu_state = torch.random.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None
    )
    torch.manual_seed(args.seed + 991)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + 991)

    loss_sum = 0.0
    character_correct = 0
    character_total = 0
    masked_correct = 0
    masked_total = 0
    word_correct = 0
    word_total = 0
    max_samples = min(
        len(validation_records),
        args.validation_batches * args.batch_size,
    )
    for start in range(0, max_samples, args.batch_size):
        target = validation_records[start : start + args.batch_size].to(
            device=device, dtype=torch.long
        )
        posterior, selected = corrupt_targets(target, args)
        logits = semantic_logits(module, posterior)
        loss_sum += reconstruction_loss(
            logits, target, selected, args
        ).item() * target.size(0)
        prediction = logits.argmax(dim=-1)
        nonblank = target.ne(args.blank_index)
        character_correct += (prediction.eq(target) & nonblank).sum().item()
        character_total += nonblank.sum().item()
        masked_correct += (prediction.eq(target) & selected).sum().item()
        masked_total += selected.sum().item()
        word_correct += prediction.eq(target).all(dim=1).sum().item()
        word_total += target.size(0)

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    module.train()
    return {
        "loss": loss_sum / max(word_total, 1),
        "character_accuracy": character_correct / max(character_total, 1),
        "masked_character_accuracy": masked_correct / max(masked_total, 1),
        "word_accuracy": word_correct / max(word_total, 1),
        "samples": word_total,
    }


def selected_state_dict(module):
    return {
        name: tensor.detach().cpu()
        for name, tensor in module.state_dict().items()
        if any(name == prefix or name.startswith(prefix) for prefix in PRETRAINED_COMPONENTS)
    }


def main():
    args = parse_args()
    if args.num_classes < 2 or args.blank_index != args.num_classes - 1:
        raise ValueError("blank_index must be the final class in a vocabulary with at least two classes")
    if not 0.0 < args.mask_ratio < 1.0:
        raise ValueError("mask ratio must be in (0, 1)")
    if not 0.0 <= args.smooth_ratio < 1.0:
        raise ValueError("smooth ratio must be in [0, 1)")

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    records, source_counts = load_train_records(
        args.train_json,
        args.sequence_length,
        args.num_classes,
        args.blank_index,
    )
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(records))
    validation_size = min(
        args.validation_size,
        max(1, len(records) // 100),
    )
    validation_indices = order[:validation_size]
    training_indices = order[validation_size:]
    if len(training_indices) == 0:
        raise RuntimeError("no training records remain after validation split")
    training_records = torch.from_numpy(records[training_indices].copy())
    validation_records = torch.from_numpy(records[validation_indices].copy())
    del records

    module = build_module(args).to(device)
    trainable_parameters = [
        parameter for parameter in module.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.steps, 1),
        eta_min=args.learning_rate * 0.05,
    )

    best_metrics = None
    best_state = None
    module.train()
    for step in range(1, args.steps + 1):
        batch_indices = torch.randint(
            low=0,
            high=len(training_records),
            size=(args.batch_size,),
        )
        target = training_records[batch_indices].to(
            device=device, dtype=torch.long
        )
        posterior, selected = corrupt_targets(target, args)
        logits = semantic_logits(module, posterior)
        loss = reconstruction_loss(logits, target, selected, args)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, max_norm=1.0
        )
        optimizer.step()
        scheduler.step()

        should_validate = (
            step == 1
            or step == args.steps
            or step % args.log_every == 0
        )
        if should_validate:
            metrics = validate(module, validation_records, args, device)
            is_best = (
                best_metrics is None
                or metrics["masked_character_accuracy"]
                > best_metrics["masked_character_accuracy"]
            )
            if is_best:
                best_metrics = dict(metrics)
                best_metrics["step"] = step
                best_state = selected_state_dict(module)
            print(
                json.dumps(
                    {
                        "step": step,
                        "train_loss": loss.item(),
                        "gradient_norm": float(gradient_norm),
                        "learning_rate": scheduler.get_last_lr()[0],
                        "validation": metrics,
                        "is_best": is_best,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("pretraining did not produce a checkpoint")

    context_checkpoint = {
        "semantic_context": best_state,
        "metrics": best_metrics,
        "metadata": {
            "num_classes": args.num_classes,
            "blank_index": args.blank_index,
            "sequence_length": args.sequence_length,
            "max_position": args.max_position,
            "encoder": "two-layer BiGRU",
        },
    }
    context_path = output_dir / "softchar_text_denoiser.pth"
    torch.save(context_checkpoint, context_path)

    base = torch.load(args.base_checkpoint, map_location="cpu")
    if not isinstance(base, dict) or "model" not in base:
        raise RuntimeError("base checkpoint does not contain a model state dict")
    merged = dict(base)
    merged_model = dict(base["model"])
    for name, tensor in best_state.items():
        merged_model[
            "detection_transformer.semantic_fusion." + name
        ] = tensor
    merged["model"] = merged_model
    merged["softchar_text_pretrain"] = {
        "metrics": best_metrics,
        "encoder": "two-layer BiGRU",
    }
    merged_path = output_dir / "base_plus_softchar_text_denoiser.pth"
    torch.save(merged, merged_path)

    result = {
        "status": "completed",
        "records_total": len(training_records) + len(validation_records),
        "records_train": len(training_records),
        "records_validation": len(validation_records),
        "source_counts": source_counts,
        "best_validation": best_metrics,
        "trainable_parameters": sum(
            parameter.numel() for parameter in trainable_parameters
        ),
        "context_checkpoint": str(context_path),
        "merged_checkpoint": str(merged_path),
        "merged_checkpoint_bytes": os.path.getsize(merged_path),
    }
    with (output_dir / "pretrain_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print("RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
