# Legacy compatibility wrapper for batch inference.
# The batched pipeline has been refactored into llava.inference.pipeline.

from llava.inference.cli import build_parser, normalize_args
from llava.inference.pipeline import eval_model


def main():
    parser = build_parser()
    parser.description = "Batched LLaVA-prior segmentation. Increase --batch-size to trade memory for speed."
    args = parser.parse_args()
    args.batch_size = max(1, args.batch_size)
    eval_model(args)


if __name__ == "__main__":
    main()
