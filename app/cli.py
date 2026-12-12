"""Unified CLI orchestrator for data generation, SFT/DPO/GRPO training, GGUF export, and eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import settings
from app.data.pipeline import build_and_export_datasets
from app.eval.agentic_runner import run_3arm_benchmark
from app.eval.reporter import write_benchmark_reports
from app.eval.scenarios import get_held_out_prompts
from app.export.gguf_exporter import export_hf_to_gguf
from app.export.merger import merge_peft_adapter
from app.export.ollama_deployer import OllamaDeployer
from app.training.dpo_trainer import DPOTrainParams, run_dpo
from app.training.grpo_trainer import GRPOTrainParams, run_grpo
from app.training.sft_trainer import SFTTrainParams, run_sft


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser supporting modular stages and budget overrides."""
    parser = argparse.ArgumentParser(
        prog="llm-finetuning",
        description="End-to-end post-training, GGUF/Ollama export, and agentic FinOps benchmark CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("data", help="Generate & curate fictitious SFT/DPO e-commerce datasets")
    p_data.add_argument("--seed", type=int, default=settings.seed)

    def _add_train_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--stage", choices=["sft", "dpo", "grpo", "all"], default="all")
        p.add_argument("--epochs", type=float, default=settings.sft_epochs)
        p.add_argument("--max-steps", type=int, default=-1)
        p.add_argument("--dpo-epochs", type=float, default=settings.dpo_epochs)
        p.add_argument("--dpo-max-steps", type=int, default=-1)
        p.add_argument("--lora-r", type=int, default=settings.lora_r)
        p.add_argument("--no-dora", action="store_true", help="Disable DoRA (keep rsLoRA all-linear)")
        p.add_argument("--force-cpu", action="store_true")
        p.add_argument("--seed", type=int, default=settings.seed)

    p_train = sub.add_parser("train", help="Run Stage 1 SFT and Stage 2 DPO (optional Stage 3 GRPO)")
    _add_train_args(p_train)

    p_export = sub.add_parser("export", help="Merge PEFT adapter, export GGUF Q8_0, deploy to Ollama")
    p_export.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Path to PEFT adapter directory (defaults to dpo_adapter if present, else sft_adapter)",
    )

    sub.add_parser("eval", help="Run live 3-arm multi-turn agentic benchmark against Ollama")

    p_all = sub.add_parser("all", help="Run full pipeline: data -> train -> export -> eval")
    _add_train_args(p_all)

    return parser


def _run_data(seed: int) -> None:
    data_dir = settings.resolve_path(settings.data_dir)
    manifest = build_and_export_datasets(
        data_dir,
        seed=seed,
        held_out_prompts=get_held_out_prompts(),
    )
    print(json.dumps(manifest["counts"], indent=2))


def _run_train(args: argparse.Namespace) -> Path:
    data_dir = settings.resolve_path(settings.data_dir)
    art_dir = settings.resolve_path(settings.artifacts_dir)
    sft_dir = art_dir / "sft_adapter"
    dpo_dir = art_dir / "dpo_adapter"
    grpo_dir = art_dir / "grpo_adapter"

    final_adapter = dpo_dir
    if args.stage in ("sft", "all"):
        sft_params = SFTTrainParams(
            output_dir=str(sft_dir),
            epochs=args.epochs,
            max_steps=args.max_steps,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            use_dora=not args.no_dora,
            seed=args.seed,
        )
        sft_res = run_sft(
            data_dir / "sft_train.jsonl",
            data_dir / "sft_val.jsonl",
            sft_dir,
            params=sft_params,
            force_cpu=args.force_cpu,
        )
        print("SFT complete:", json.dumps(sft_res, indent=2))
        final_adapter = sft_dir

    if args.stage in ("dpo", "all"):
        dpo_params = DPOTrainParams(
            output_dir=str(dpo_dir),
            epochs=args.dpo_epochs,
            max_steps=args.dpo_max_steps,
            seed=args.seed,
        )
        dpo_res = run_dpo(
            sft_dir,
            data_dir / "dpo_train.jsonl",
            data_dir / "dpo_val.jsonl",
            dpo_dir,
            params=dpo_params,
            force_cpu=args.force_cpu,
        )
        print("DPO complete:", json.dumps(dpo_res, indent=2))
        final_adapter = dpo_dir

    if args.stage == "grpo":
        base_adapter = dpo_dir if dpo_dir.exists() else sft_dir
        grpo_res = run_grpo(
            base_adapter,
            data_dir / "dpo_train.jsonl",
            grpo_dir,
            params=GRPOTrainParams(output_dir=str(grpo_dir), seed=args.seed),
            force_cpu=args.force_cpu,
        )
        print("GRPO complete:", json.dumps(grpo_res, indent=2))
        final_adapter = grpo_dir

    return final_adapter


def _run_export(adapter_dir: Path | None = None) -> None:
    art_dir = settings.resolve_path(settings.artifacts_dir)
    if adapter_dir is None:
        dpo_dir = art_dir / "dpo_adapter"
        adapter_dir = dpo_dir if dpo_dir.exists() else (art_dir / "sft_adapter")

    merged_dir = art_dir / "merged_model"
    gguf_path = art_dir / "gguf" / f"novagear-seller-ft-{settings.gguf_outtype}.gguf"
    modelfile_path = art_dir / "ollama" / "Modelfile"

    print(f"Merging adapter from {adapter_dir} -> {merged_dir}")
    merge_peft_adapter(settings.base_model_id, adapter_dir, merged_dir)

    print(f"Exporting merged checkpoint to GGUF ({settings.gguf_outtype}) -> {gguf_path}")
    export_hf_to_gguf(merged_dir, gguf_path, outtype=settings.gguf_outtype)

    deployer = OllamaDeployer(
        base_url=settings.ollama_base_url,
        container_name=settings.ollama_container_name,
    )
    print(f"Ensuring base Q8_0 model '{settings.ollama_base_model}' in Ollama...")
    deployer.ensure_base_model(settings.ollama_base_model)
    print(f"Registering fine-tuned model '{settings.ollama_finetuned_model}' in Ollama...")
    deployer.deploy_finetuned_model(
        gguf_path, modelfile_path, model_tag=settings.ollama_finetuned_model
    )
    print("Ollama registered models:", deployer.list_models())


def _run_eval() -> None:
    reports_dir = settings.resolve_path(settings.reports_dir)
    results = run_3arm_benchmark(
        ollama_url=settings.ollama_base_url,
        base_tag=settings.ollama_base_model,
        finetuned_tag=settings.ollama_finetuned_model,
    )
    json_path, md_path = write_benchmark_reports(results, reports_dir)
    print(f"Benchmark complete. Reports saved to:\n- {json_path}\n- {md_path}")
    print(json.dumps(results["arms"], indent=2))
    print("FinOps summary:", json.dumps(results["finops"], indent=2))


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "data":
        _run_data(args.seed)
    elif args.command == "train":
        _run_train(args)
    elif args.command == "export":
        _run_export(args.adapter_dir)
    elif args.command == "eval":
        _run_eval()
    elif args.command == "all":
        _run_data(args.seed)
        final_adapter = _run_train(args)
        _run_export(final_adapter)
        _run_eval()


if __name__ == "__main__":
    main()
