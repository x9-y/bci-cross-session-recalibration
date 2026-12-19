"""Entry point for FALCON H1 few-shot calibration submission."""

import argparse

from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.evaluator import FalconEvaluator
from streaming_decoder import H1CalibratedDecoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=str, required=True, choices=["local", "remote"])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--calibration-path", type=str, default=None)
    parser.add_argument("--split", type=str, choices=["h1"], default="h1")
    parser.add_argument("--phase", choices=["minival", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    config = FalconConfig(task=getattr(FalconTask, args.split))
    decoder = H1CalibratedDecoder(
        task_config=config,
        model_path=args.model_path,
        calibration_path=args.calibration_path,
        batch_size=args.batch_size,
    )
    evaluator = FalconEvaluator(
        eval_remote=args.evaluation == "remote",
        split=args.split,
    )
    result = evaluator.evaluate(decoder, phase=args.phase)
    print("result:", result)


if __name__ == "__main__":
    main()
