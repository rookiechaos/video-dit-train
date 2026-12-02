import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.research.common import load_model, load_tensors, save_tensors
from src.research.twinflow import twinflow_edit


def main() -> None:
    parser = argparse.ArgumentParser(description="TwinFlow action-conditioned latent video editing")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--inversion-steps", type=int, default=12)
    parser.add_argument("--denoise-steps", type=int, default=12)
    parser.add_argument("--probe-states", type=int, default=2)
    parser.add_argument("--probe-epsilon", type=float, default=0.05)
    parser.add_argument("--response-threshold", type=float, default=0.02)
    parser.add_argument("--preservation", type=float, default=1.0)
    parser.add_argument("--context-frames", type=int, default=0)
    parser.add_argument("--probe-seed", type=int, default=0)
    parser.add_argument("--kv-injection", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    try:
        request = load_tensors(args.input)
        model = load_model(args.checkpoint, args.weights, args.device)
        result = twinflow_edit(
            model,
            request["latent"],
            request["factual_actions"],
            request["counterfactual_actions"],
            request["target_mask"],
            inversion_steps=args.inversion_steps,
            denoise_steps=args.denoise_steps,
            probe_states=args.probe_states,
            probe_epsilon=args.probe_epsilon,
            response_threshold=args.response_threshold,
            preservation=args.preservation,
            context_frames=args.context_frames,
            probe_seed=args.probe_seed,
            kv_injection=args.kv_injection,
        )
        report = {
            **result.report,
            "checkpoint": str(args.checkpoint),
            "input": str(args.input),
            "weights": args.weights,
            "device": str(model.pos_temporal.device),
        }
        save_tensors(args.output, {
            "inverted_latent": result.inverted_latent.cpu(),
            "factual_latent": result.factual_latent.cpu(),
            "counterfactual_latent": result.counterfactual_latent.cpu(),
            "target_mask": result.target_mask.cpu(),
            "descendant_mask": result.descendant_mask.cpu(),
            "response": result.response.cpu(),
            "report": report,
        }, inputs=(args.checkpoint, args.input))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
