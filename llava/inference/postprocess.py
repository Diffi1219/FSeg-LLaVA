# Post-processing: logit extraction, mask computation, and SAM refinement.
import gc
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llava.activation import fill_tensor_from_dicts, mask_to_sam_points, process_attention_maps, reshape_feature_to_original
from llava.mm_utils import mask_to_boxes


EXCLUDE_WORDS = {"yes", ",", "it", "contains", "has", "or", ".", "a", "is", "image", "in", "the", "class"}


def _decode_tokens(sequence: torch.Tensor, tokenizer) -> List[str]:
    tokens = [tokenizer.decode(token, add_special_tokens=False).strip() for token in sequence.tolist()]
    return tokens[1:-1]


def _attn_for_batch(attn_tuple, batch_idx: int, vision_token_start: int, vision_token_end: int):
    attn = torch.stack(list(attn_tuple))
    if attn.dim() == 5:
        attn = attn[:, batch_idx, :, -1, :]
    elif attn.dim() == 4:
        attn = attn[:, batch_idx, :, :]
    else:
        raise ValueError(f"Unexpected attention shape: {tuple(attn.shape)}")
    return attn[2:-2, :, vision_token_start:vision_token_end]


def _extract_class_logits(
    output_ids,
    batch_idx: int,
    tokenizer,
    vision_token_start: int,
    vision_token_end: int,
    patch_h: int,
    patch_w: int,
    threshold: float,
    alpha: float,
):
    sequence = output_ids["sequences"][batch_idx]
    decoded_tokens = _decode_tokens(sequence, tokenizer)
    decoded_text = tokenizer.decode(sequence, skip_special_tokens=True).strip()
    if "yes" not in decoded_text.lower():
        return None, None

    filtered_indices = [idx for idx, word in enumerate(decoded_tokens) if word.lower() not in EXCLUDE_WORDS]
    sentence_ends = [idx for idx, word in enumerate(decoded_tokens) if word == "."]
    first_sentence_end = sentence_ends[0] if sentence_ends else len(decoded_tokens)

    start_layer, end_layer = 7, 14
    input_states = torch.stack([
        state[batch_idx, vision_token_start:vision_token_end, :]
        for state in output_ids["hidden_states"][0][start_layer:end_layer]
    ])

    output_states = list(output_ids["hidden_states"][1:])
    output_attentions = list(output_ids["attentions"][1:])
    distance_maps = []
    class_tokens = []

    for token_idx in filtered_indices:
        if token_idx >= len(output_states):
            continue
        token_states = torch.stack([
            state[batch_idx] for state in output_states[token_idx][start_layer:end_layer]
        ])
        if token_states.dim() == 3:
            token_states = token_states.squeeze(1)
        token_distance = F.cosine_similarity(input_states, token_states.unsqueeze(1), dim=-1, eps=1e-8)
        token_distance = torch.mean(token_distance, dim=0).unsqueeze(0)
        if token_idx < first_sentence_end:
            distance_maps.append(token_distance)
            class_tokens.append(decoded_tokens[token_idx])
        elif decoded_tokens[token_idx] in class_tokens:
            distance_maps.append(token_distance)

    if not distance_maps:
        return None, None

    logits_per_token = torch.mean(torch.stack(distance_maps, dim=0), dim=0)
    if len(sentence_ends) > 1:
        attn_maps = []
        for token_idx in range(sentence_ends[0] + 1, min(len(decoded_tokens), len(output_attentions))):
            attn_maps.append(_attn_for_batch(output_attentions[token_idx], batch_idx, vision_token_start, vision_token_end))
        if attn_maps:
            attn_maps = torch.stack(attn_maps, dim=0).mean(dim=0)
            attn_maps = attn_maps.reshape(1, -1, attn_maps.shape[-2], attn_maps.shape[-1])
            selected_maps = process_attention_maps(attn_maps, patch_h, patch_w, threshold=0.24, top_k=30)["selected_maps"]
        else:
            selected_maps = None
    else:
        selected_maps = None

    logit_threshold = min(float(alpha * torch.max(logits_per_token.flatten(0))), threshold)
    logits_mask = torch.ones_like(logits_per_token)
    logits_mask[logits_per_token < logit_threshold] = 0

    if selected_maps is not None:
        selected_maps = torch.mean(selected_maps, dim=0, keepdim=True)
        selected_threshold = torch.mean(selected_maps.flatten(0))
        selected_maps = (selected_maps > selected_threshold).to(logits_per_token.dtype)
        selected_maps[logits_mask == 1] = 1
        logits_per_token[selected_maps == 0] = 0
    else:
        selected_maps = logits_mask

    return logits_per_token, selected_maps


def _restore_maps(logits, attn_mask, clip_features, args, metadata, patch_h: int, patch_w: int):
    original_width, original_height = metadata["original_size"]
    logits_grid = logits.reshape(1, 1, patch_h, patch_w)
    attn_grid = attn_mask.reshape(1, 1, patch_h, patch_w)
    clip_grid = clip_features.transpose(2, 1).reshape(1, clip_features.shape[-1], patch_h, patch_w)

    if args.image_aspect_ratio == "pad":
        logits_full = reshape_feature_to_original(logits_grid, metadata, upsampler="bilinear")
        attn_full = reshape_feature_to_original(attn_grid, metadata, upsampler="nearest")
    else:
        logits_full = F.interpolate(logits_grid, size=(original_height, original_width), mode="bilinear")
        attn_full = F.interpolate(attn_grid, size=(original_height, original_width), mode="nearest")
    return logits_grid, logits_full, attn_full, clip_grid


def _write_empty_masks(record, height: int, width: int):
    empty_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.imwrite(record.output_path, empty_mask)
    cv2.imwrite(record.output_path_nobg, empty_mask)


def compute_prototype_mask(label_dict, bg_mask, logits_prediction, clip_feature_dict,
                           images_tensor_h, images_tensor_w, original_height, original_width):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bg_mask = bg_mask.unsqueeze(0).unsqueeze(0).flatten(2).to(device)
    final_mask = torch.zeros(len(label_dict.keys()) + 1, images_tensor_h // 14, images_tensor_w // 14, device=device)
    bg_clip_feature = None

    for key, value in label_dict.items():
        if key not in logits_prediction:
            continue
        key_mask = logits_prediction[key].flatten(2).to(device)
        key_clip_feature = clip_feature_dict[key].flatten(2).to(device)
        key_prototype = torch.sum(key_clip_feature * key_mask, dim=-1) / (torch.sum(key_mask, dim=-1) + 1e-8)
        key_prototype = key_prototype.unsqueeze(-1).to(key_clip_feature.dtype)

        key_clip_norm = F.normalize(key_clip_feature, p=2, dim=1)
        proto_norm = F.normalize(key_prototype, p=2, dim=1)
        key_dis = torch.bmm(key_clip_norm.transpose(2, 1), proto_norm).squeeze(-1)
        final_mask[value + 1] = key_dis.reshape(images_tensor_h // 14, images_tensor_w // 14)
        bg_clip_feature = key_clip_feature

    if bg_clip_feature is not None:
        bg_prototype = torch.sum(bg_clip_feature * bg_mask, dim=-1) / (torch.sum(bg_mask, dim=-1) + 1e-8)
        bg_prototype = bg_prototype.unsqueeze(-1).to(bg_clip_feature.dtype)
        bg_feature_norm = F.normalize(bg_clip_feature, p=2, dim=1)
        bg_proto_norm = F.normalize(bg_prototype, p=2, dim=1)
        bg_dis = torch.bmm(bg_feature_norm.transpose(2, 1), bg_proto_norm).squeeze(-1)
        final_mask[0] = bg_dis.reshape(images_tensor_h // 14, images_tensor_w // 14)

    final_mask = F.interpolate(final_mask.unsqueeze(0), size=(original_height, original_width), mode="bilinear")
    final_mask = torch.argmax(final_mask.squeeze(0), dim=0)
    return final_mask.cpu().numpy()


def run_sam_postprocess(
    record, image, label_dict, logits_prediction, logits_prediction_full,
    lvm_mask_full, bg_mask, clip_feature_dict, sam_predictor, args,
    images_tensor_h, images_tensor_w, original_height, original_width,
):
    if len(logits_prediction) == 0:
        _write_empty_masks(record, original_height, original_width)
        return

    prototype_mask = compute_prototype_mask(
        label_dict, bg_mask, logits_prediction, clip_feature_dict,
        images_tensor_h, images_tensor_w, original_height, original_width,
    )
    sam_positive_points_dict = {}
    sam_boxes_dict = {}
    for key in logits_prediction_full.keys():
        mask_prompt1 = logits_prediction_full[key].squeeze(0).cpu().numpy()
        cls_index = label_dict[key] + 1
        mask_prompt2 = np.zeros_like(prototype_mask, dtype=int)
        mask_prompt2[prototype_mask == cls_index] = 1
        mask_prompt = mask_prompt1 * mask_prompt2
        if np.sum(mask_prompt) == 0:
            mask_prompt = mask_prompt1

        sam_positive_points, _ = mask_to_sam_points(
            np.squeeze(mask_prompt), num_points_per_region=1,
            min_area=25, kernel_size=5, iterations=2,
        )
        sam_positive_points_dict[key] = sam_positive_points
        sam_boxes_dict[key] = mask_to_boxes(np.squeeze(mask_prompt))

    final_sam_mask = np.zeros((original_height, original_width), dtype=int)
    mask_flag = np.zeros_like(final_sam_mask, dtype=int)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sam_predictor.set_image(np.array(image))

    for key in logits_prediction_full.keys():
        sam_boxes = sam_boxes_dict[key]
        sam_points = sam_positive_points_dict[key]
        negative_points = [
            point
            for other_key in logits_prediction.keys()
            if other_key != key and len(sam_positive_points_dict[other_key]) > 0
            for point in sam_positive_points_dict[other_key]
        ]
        if len(sam_points) == 0 or len(sam_boxes) == 0 or torch.sum(logits_prediction_full[key]) <= 5:
            continue
        if negative_points:
            negative_points = np.array(negative_points)
            sam_points = np.vstack([sam_points, negative_points])
            sam_labels = np.append(
                np.ones(len(sam_positive_points_dict[key]), dtype=int),
                -1 * np.ones(len(negative_points), dtype=int),
            )
        else:
            sam_labels = np.ones(sam_points.shape[0], dtype=int)

        init_mask_prompt = None
        sam_boxes = np.array(sam_boxes, dtype=np.float32)
        for _ in range(3):
            masks, _, logits = sam_predictor.predict(
                point_coords=sam_points, point_labels=sam_labels,
                box=sam_boxes, mask_input=init_mask_prompt, multimask_output=False,
            )
            init_mask_prompt = logits

        final_mask_s = masks[0]
        final_sam_mask[final_mask_s == 1] = label_dict[key] + 1
        mask_flag[final_mask_s == 1] += 1

    final_sam_mask[mask_flag >= 2] = lvm_mask_full[mask_flag >= 2]
    cv2.imwrite(record.output_path, final_sam_mask.astype(np.uint8))

    final_sam_mask[final_sam_mask == 0] = lvm_mask_full[final_sam_mask == 0]
    if args.extra_bg == "Change":
        final_sam_mask = final_sam_mask - 1
    cv2.imwrite(record.output_path_nobg, final_sam_mask.astype(np.uint8))
    sam_predictor.reset_image()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
