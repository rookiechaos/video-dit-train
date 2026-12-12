import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.distillation import distilled_sampling_steps
from src.model import DiTConfig
from src.scaling import count_model_parameters, scale_model_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a training config for a target DiT parameter count")
    parser.add_argument("--config", type=Path, required=True, help="Base training YAML")
    parser.add_argument("--target-params", type=int, required=True, help="Desired total number of model parameters")
    parser.add_argument("--output", type=Path, required=True, help="Path for the new training YAML")
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory for the scaled training run")
    args = parser.parse_args()

    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(not isinstance(config.get(key), dict) for key in ("model", "train")):
            raise ValueError("The base YAML must contain model and train mappings.")
        base = DiTConfig.from_mapping(config["model"])
        train_cfg = config["train"]
        if args.run_dir.resolve() == Path(train_cfg["output_dir"]).resolve():
            raise ValueError("--run-dir must differ from the base training output directory.")
        head_multiple = train_cfg.get("sequence_parallel_size", 1) if train_cfg.get("sequence_parallel") == "ulysses" else 1
        scaled = scale_model_config(base, args.target_params, head_multiple=head_multiple)
        base_count = count_model_parameters(base)
        scaled_count = count_model_parameters(scaled)
        config["model"].update(hidden_dim=scaled.hidden_dim, depth=scaled.depth, num_heads=scaled.num_heads)
        train_cfg["output_dir"] = str(args.run_dir)

        # Sampler metadata belongs to trained weights and cannot be transferred by resizing a recipe.
        config.pop("post_training", None)
        # Only active Euler training warm-starts from a shape-matched teacher.
        training_distillation = {"distillation": config.get("distillation")}
        disable_warm_start = scaled != base and distilled_sampling_steps(training_distillation) is not None
        if disable_warm_start:
            config["distillation"]["init_from_teacher"] = False

        rendered = yaml.safe_dump(config, sort_keys=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(rendered)
    except (OSError, ValueError, TypeError, KeyError, AssertionError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    print(f"Parameters: {base_count:,} -> {scaled_count:,} (target {args.target_params:,})")
    print(f"Model: width={scaled.hidden_dim}, depth={scaled.depth}, heads={scaled.num_heads}")
    if disable_warm_start:
        print("Euler distillation will initialize the resized student from scratch.")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
