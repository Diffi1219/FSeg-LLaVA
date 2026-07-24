# Legacy compatibility wrapper.
# The inference pipeline has been refactored into llava/inference/.
# This file re-exports the public API for backward compatibility.

from llava.inference.cli import build_parser, normalize_args, build_image_records
from llava.inference.pipeline import eval_model, ImageRecord, init_sam, load_image
from llava.inference.prompts import build_queries, infer_conv_mode, read_classes
from llava.inference.postprocess import _extract_class_logits, _restore_maps, run_sam_postprocess
