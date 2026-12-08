# Main inference pipeline for LLaVA-prior segmentation.
import gc
import os as _os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

from llava.PAR import PAR
from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX
from llava.activation import fill_tensor_from_dicts
from llava.inference.prompts import build_queries, infer_conv_mode, _prepare_prompt, _query_items, read_classes
from llava.inference.postprocess import _extract_class_logits, _restore_maps, run_sam_postprocess
from llava.inference.cli import build_image_records, normalize_args, ImageRecord
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def init_sam(sam_checkpoint: str, model_type: str = "vit_h", device: str = "auto") -> SamPredictor:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    return SamPredictor(sam)


def load_image(image_file: str) -> Image.Image:
    if image_file.startswith(("http://", "https://")):
        response = requests.get(image_file, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    return Image.open(image_file).convert("RGB")


def _pad_input_ids(input_ids_list: Sequence[torch.Tensor], tokenizer, device):
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    max_len = max(input_ids.shape[0] for input_ids in input_ids_list)
    batch = torch.full((len(input_ids_list), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(input_ids_list), max_len), dtype=torch.long, device=device)
    for row, input_ids in enumerate(input_ids_list):
        length = input_ids.shape[0]
        batch[row, :length] = input_ids.to(device)
        attention_mask[row, :length] = 1
    return batch, attention_mask


def _skip_prefill_attentions(module, inputs, kwargs):
    # The segmentation step uses image hidden states and generated-token attentions.
    # It discards prompt attentions, whose storage grows quadratically with prompt length.
    if kwargs.get("inputs_embeds") is not None:
        kwargs["output_attentions"] = False
    return inputs, kwargs


def _run_class_query_chunk(
    query_items: Sequence[Tuple[str, str]],
    image_tensor: torch.Tensor,
    image_size: Tuple[int, int],
    metadata: dict,
    args,
    model,
    tokenizer,
    conv_mode: str,
    patch_h: int,
    patch_w: int,
    per_image: dict,
):
    image_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    prompts = [_prepare_prompt(query, model, image_token, conv_mode) for query, _ in query_items]
    input_ids_list = [tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt") for prompt in prompts]
    batched_input_ids, attention_mask = _pad_input_ids(input_ids_list, tokenizer, model.device)
    vision_spans = []
    for prompt, input_ids in zip(prompts, input_ids_list):
        vision_token_start = len(tokenizer(prompt.split("<image>")[0], return_tensors="pt")["input_ids"][0])
        vision_token_start += batched_input_ids.shape[1] - input_ids.shape[0]
        vision_token_end = vision_token_start + model.get_vision_tower().num_patches
        vision_spans.append((vision_token_start, vision_token_end))

    generate_kwargs = {
        "images": image_tensor,
        "image_sizes": [image_size],
        "max_new_tokens": args.max_new_tokens,
        "return_dict_in_generate": True,
        "output_attentions": True,
        "output_hidden_states": True,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if len(query_items) > 1:
        generate_kwargs["attention_mask"] = attention_mask

    with torch.inference_mode():
        output_ids, clip_features = model.generate(batched_input_ids, **generate_kwargs)

    for batch_idx, (_, class_name) in enumerate(query_items):
        vision_token_start, vision_token_end = vision_spans[batch_idx]
        logits, attn_mask = _extract_class_logits(
            output_ids, batch_idx, tokenizer,
            vision_token_start, vision_token_end,
            patch_h, patch_w, args.tth, args.alpha,
        )
        if logits is None:
            continue
        clip_feature = clip_features[batch_idx: batch_idx + 1]
        logits_grid, logits_full, _, clip_grid = _restore_maps(logits, attn_mask, clip_feature, args, metadata, patch_h, patch_w)
        per_image["logit_dict"][class_name] = logits_grid.detach().cpu()
        per_image["logit_dict_full"][class_name] = logits_full.detach().cpu()
        per_image["clip_feature_dict"][class_name] = clip_grid.detach().cpu()

    del output_ids, clip_features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_class_query_chunk_with_oom_fallback(
    query_items, image_tensor, image_size, metadata, args, model, tokenizer, conv_mode, patch_h, patch_w, per_image,
):
    retry_chunks = None
    try:
        _run_class_query_chunk(query_items, image_tensor, image_size, metadata, args, model, tokenizer, conv_mode, patch_h, patch_w, per_image)
    except torch.cuda.OutOfMemoryError:
        if len(query_items) == 1:
            raise
        mid = len(query_items) // 2
        left = query_items[:mid]
        right = query_items[mid:]
        print(f"CUDA OOM at class batch size {len(query_items)}; retrying as {len(left)} + {len(right)}.")
        retry_chunks = (left, right)

    if retry_chunks is not None:
        gc.collect()
        torch.cuda.empty_cache()
        left, right = retry_chunks
        _run_class_query_chunk_with_oom_fallback(left, image_tensor, image_size, metadata, args, model, tokenizer, conv_mode, patch_h, patch_w, per_image)
        _run_class_query_chunk_with_oom_fallback(right, image_tensor, image_size, metadata, args, model, tokenizer, conv_mode, patch_h, patch_w, per_image)


def _infer_class_batch(record: ImageRecord, args, model, tokenizer, image_processor, sam_predictor, queries, label_dict, conv_mode):
    image = load_image(record.image_path)
    image_size = image.size
    images_tensor, metadata_list = process_images([image], image_processor, model.config)
    if not isinstance(images_tensor, torch.Tensor) or images_tensor.ndim != 4:
        raise ValueError("Class-batch mode requires image preprocessing to return a 4D tensor.")

    images_tensor = images_tensor.to(model.device, dtype=torch.float16)
    images_tensor_h, images_tensor_w = images_tensor.shape[-2:]
    patch_h, patch_w = images_tensor_h // 14, images_tensor_w // 14
    metadata = metadata_list[0]
    per_image = {
        "logit_dict": {},
        "logit_dict_full": {},
        "clip_feature_dict": {},
    }
    items = _query_items(queries, label_dict)
    class_batch_size = max(1, args.batch_size)

    for start in range(0, len(items), class_batch_size):
        chunk = items[start: start + class_batch_size]
        class_names = ", ".join(class_name for _, class_name in chunk)
        print(f"    classes [{start + len(chunk)}/{len(items)}]: {class_names}")
        _run_class_query_chunk_with_oom_fallback(
            chunk, images_tensor, image_size, metadata,
            args, model, tokenizer, conv_mode, patch_h, patch_w, per_image,
        )

    del images_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    original_width, original_height = metadata["original_size"]
    logit_dict = per_image["logit_dict"]
    logit_dict_full = per_image["logit_dict_full"]
    if logit_dict:
        logits_prediction, _, _, bg_mask = fill_tensor_from_dicts(logit_dict, label_dict, patch_h, patch_w, args.tth, args.alpha)
    else:
        logits_prediction = {}
        bg_mask = None
    if logit_dict_full:
        logits_prediction_full, _, lvm_mask_full, _ = fill_tensor_from_dicts(logit_dict_full, label_dict, original_height, original_width, args.tth, args.alpha)
    else:
        logits_prediction_full = {}
        lvm_mask_full = np.zeros((original_height, original_width), dtype=int)

    run_sam_postprocess(
        record, image, label_dict,
        logits_prediction, logits_prediction_full, lvm_mask_full, bg_mask,
        per_image["clip_feature_dict"], sam_predictor, args,
        images_tensor_h, images_tensor_w, original_height, original_width,
    )


def eval_model(args):
    args = normalize_args(args)
    if args.load_4bit and not torch.cuda.is_available():
        raise RuntimeError("--load-4bit requires CUDA.")
    disable_torch_init()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir_nobg).mkdir(parents=True, exist_ok=True)

    label_dict = args.dataset_cls_dict if hasattr(args, "dataset_cls_dict") else read_classes(args.class_file)
    queries = args.query if hasattr(args, "query") else build_queries(label_dict.keys())

    args.par = PAR(num_iter=args.par_iters, dilations=[1, 2, 4]).cuda() if torch.cuda.is_available() else None
    model_name = get_model_name_from_path(args.model_path)
    model_kwargs = {}
    if args.vision_tower is not None:
        model_kwargs["mm_vision_tower"] = args.vision_tower
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, args.model_base, model_name,
        attn_implementation="eager",
        image_aspect_ratio=args.image_aspect_ratio,
        device_map={"": 0} if args.load_4bit else "auto",
        load_4bit=args.load_4bit,
        **model_kwargs,
    )
    model.config.tokenizer_padding_side = "left"
    model.register_forward_pre_hook(_skip_prefill_attentions, with_kwargs=True)
    conv_mode = infer_conv_mode(model_name, args.conv_mode)
    sam_predictor = init_sam(args.sam_checkpoint, args.sam_model_type, args.sam_device)

    records = build_image_records(args)
    if getattr(args, "start", None) is not None or getattr(args, "limit", None) is not None:
        start = args.start or 0
        end = None if args.limit is None else start + args.limit
        records = records[start:end]
    if args.skip_existing:
        records = [record for record in records if not _os.path.exists(record.output_path_nobg)]

    for index, record in enumerate(records, start=1):
        print(f"[{index}/{len(records)}] processing {record.image_id}")
        _infer_class_batch(record, args, model, tokenizer, image_processor, sam_predictor, queries, label_dict, conv_mode)
