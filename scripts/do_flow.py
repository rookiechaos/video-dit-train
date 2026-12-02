import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.research.common import load_model, load_tensors, save_tensors
from src.research.do_flow import forecast_do_flow


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a Video DiT window with budgeted Do-Flow guidance")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="Context, noise, and explicit action/confounder branches")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", choices=("model", "ema"), default="ema")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--intervention-min-time", type=float, default=0.75)
    parser.add_argument("--max-extra-eval-fraction", type=float, default=0.25)
    args = parser.parse_args()

    try:
        model = load_model(args.checkpoint, args.weights, args.device, require_cfg=True)
        bundle = load_tensors(args.input, args.device)
        prediction, report = forecast_do_flow(
            model, bundle["context"], bundle["actions"], bundle["noise"], bundle["confounder_actions"],
            bundle["joint_actions"], bundle["prior_weights"], sampling_steps=args.steps,
            guidance_scale=args.guidance_scale, intervention_min_time=args.intervention_min_time,
            max_extra_eval_fraction=args.max_extra_eval_fraction, log_likelihoods=bundle.get("log_likelihoods"),
        )
        save_tensors(args.output, {"prediction": prediction.cpu(), "report": report}, inputs=(args.input, args.checkpoint))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
