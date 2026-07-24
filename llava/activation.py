from typing import Any, Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label
from skimage import morphology


def calculate_spatial_entropy_single(attention_map, height, width):
    device = attention_map.device if isinstance(attention_map, torch.Tensor) else "cpu"
    if isinstance(attention_map, torch.Tensor):
        values = attention_map.detach().cpu().numpy().flatten()
    else:
        values = attention_map.flatten()

    binary_map = (values.reshape(height, width) > values.mean()).astype(int)
    labeled_map, num_regions = label(binary_map, structure=np.ones((3, 3)))
    if num_regions == 0:
        return torch.tensor(0.0, device=device)

    total_pixels = height * width
    probs = [np.sum(labeled_map == idx) / total_pixels for idx in range(1, num_regions + 1)]
    entropy = -np.sum([prob * np.log(prob) for prob in probs])
    return torch.tensor(entropy, device=device)


def process_attention_maps(attention_maps, height, width, threshold, top_k):
    device = attention_maps.device
    num_layers, num_heads, _ = attention_maps.shape[1:]
    candidates = []

    for layer_idx in range(num_layers):
        for head_idx in range(num_heads):
            current_map = attention_maps[0, layer_idx, head_idx]
            if current_map.sum().item() <= threshold:
                continue
            candidates.append(
                {
                    "entropy": calculate_spatial_entropy_single(current_map, height, width),
                    "layer": layer_idx,
                    "head": head_idx,
                    "map": current_map,
                }
            )

    if not candidates:
        return {
            "selected_entropies": torch.empty(0, device=device),
            "selected_layers": torch.empty(0, dtype=torch.long, device=device),
            "selected_heads": torch.empty(0, dtype=torch.long, device=device),
            "selected_maps": None,
        }

    entropies = torch.stack([item["entropy"] for item in candidates])
    layers = torch.tensor([item["layer"] for item in candidates], device=device)
    heads = torch.tensor([item["head"] for item in candidates], device=device)
    maps = torch.stack([item["map"] for item in candidates])
    selected_indices = torch.argsort(entropies)[:top_k]

    return {
        "selected_entropies": entropies[selected_indices],
        "selected_layers": layers[selected_indices],
        "selected_heads": heads[selected_indices],
        "selected_maps": maps[selected_indices],
    }


def remove_small_regions(mask, min_area):
    mask_np = mask.cpu().numpy().astype(bool) if isinstance(mask, torch.Tensor) else mask.astype(bool)
    return morphology.remove_small_objects(mask_np, min_size=min_area, connectivity=2)


def is_point_in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    x_min, y_min, x_max, y_max = box[0]
    x_inside = (points[:, 0] >= x_min) & (points[:, 0] <= x_max)
    y_inside = (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
    return x_inside & y_inside


def generate_prompts_in_box(
    points_dict: Dict[Any, np.ndarray],
    boxes_dict: Dict[Any, np.ndarray],
    target_class: Any,
    max_negative_points: int = 50,
):
    current_box = boxes_dict[target_class]
    positive_points = points_dict.get(target_class, np.zeros((0, 2)))
    positive_labels = np.ones(len(positive_points), dtype=int)

    negative_points = []
    for class_id, points in points_dict.items():
        if class_id == target_class:
            continue
        points = points.astype(float)
        if current_box:
            negative_points.append(points[is_point_in_box(points, current_box)])

    if negative_points:
        negative_points = np.vstack(negative_points)
        if len(negative_points) > max_negative_points:
            sampled_idx = np.random.choice(len(negative_points), max_negative_points, replace=True)
            negative_points = negative_points[sampled_idx]
        negative_labels = np.zeros(len(negative_points), dtype=int)
        all_points = np.vstack([positive_points, negative_points])
        labels = np.concatenate([positive_labels, negative_labels])
    else:
        all_points = positive_points
        labels = positive_labels

    return all_points, labels


def generate_prompts_from_dict(
    points_dict: Dict[Any, np.ndarray],
    target_class: Any,
    max_negative_points: int = 20,
):
    positive_points = points_dict.get(target_class, np.zeros((0, 2)))
    positive_labels = np.ones(len(positive_points), dtype=int)

    negative_points = [points for class_id, points in points_dict.items() if class_id != target_class]
    if negative_points:
        negative_points = np.vstack(negative_points)
        if len(negative_points) > max_negative_points:
            sampled_idx = np.random.choice(len(negative_points), max_negative_points, replace=False)
            negative_points = negative_points[sampled_idx]
        negative_labels = np.zeros(len(negative_points), dtype=int)
        all_points = np.vstack([positive_points, negative_points])
        labels = np.concatenate([positive_labels, negative_labels])
    else:
        all_points = positive_points
        labels = positive_labels

    return all_points, labels


def fill_tensor_from_dicts(dis_dict: dict, cls_dict: dict, height: int, width: int, threshold: float, alpha: float):
    class_tensor = torch.zeros((len(cls_dict), 1, height, width))
    for key, value in dis_dict.items():
        if key in cls_dict:
            class_tensor[cls_dict[key]] = value.squeeze(0).detach().cpu()

    bg_threshold = min(float(alpha * torch.max(class_tensor.flatten(0))), threshold)
    low_res_mask = torch.argmax(class_tensor, dim=0) + 1

    bg_tensor = bg_threshold * torch.ones((1, 1, height, width))
    logits = torch.cat([bg_tensor, class_tensor], dim=0).squeeze(1)
    prob = torch.softmax(logits / 0.01, dim=0)
    prob_max, mask = torch.max(prob, dim=0)

    mask_dict = {}
    prob_dict = {}
    for key in dis_dict.keys():
        if key not in cls_dict:
            continue
        class_index = cls_dict[key] + 1
        per_class_mask = torch.zeros((height, width))
        per_class_mask[mask == class_index] = 1
        mask_dict[key] = per_class_mask.unsqueeze(0).unsqueeze(0)
        prob_dict[key] = prob_max.unsqueeze(0).unsqueeze(0)

    bg_mask = torch.zeros_like(mask)
    bg_mask[mask == 0] = 1
    return mask_dict, prob_dict, low_res_mask.cpu().numpy().squeeze(0), bg_mask


def mask_to_sam_points(
    mask,
    num_points_per_region=5,
    min_area=25,
    kernel_size=3,
    iterations=2,
    return_normalized=False,
    image_size=None,
):
    mask_bin = np.uint8(mask > 0) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel, iterations=iterations)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
    if not valid_contours:
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]

    selected_points = []
    for contour in sorted(valid_contours, key=cv2.contourArea, reverse=True):
        (_, _), radius = cv2.minEnclosingCircle(contour)
        delta = max(int(radius * 0.3), 5)
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        base_points = [[cx, cy]]
        angles = np.linspace(0, 2 * np.pi, num_points_per_region, endpoint=False)
        base_points.extend([[cx + int(delta * np.cos(angle)), cy + int(delta * np.sin(angle))] for angle in angles])
        final_points = [point for point in base_points[: num_points_per_region + 1] if cv2.pointPolygonTest(contour, tuple(point), False) >= 0]
        selected_points.extend(final_points[:num_points_per_region])

    if return_normalized:
        if image_size is None:
            mask_height, mask_width = mask.shape[:2]
            image_size = (mask_width, mask_height)
        selected_points_xy = np.array(selected_points, dtype=np.float32)
        selected_points_xy[:, 0] /= image_size[0]
        selected_points_xy[:, 1] /= image_size[1]
    else:
        selected_points_xy = np.array(selected_points, dtype=np.int32) if selected_points else np.empty((0, 2), dtype=np.int32)

    return selected_points_xy, [1] * len(selected_points_xy)


def reshape_feature_to_original(features, metadata, upsampler="bilinear", tensor_h=336, tensor_w=336):
    original_width, original_height = metadata["original_size"]
    padding_direction = metadata["padding_direction"]
    paste_offset = metadata["paste_offset"]

    upsampled = F.interpolate(features, size=(tensor_h, tensor_w), mode=upsampler)
    square_size = max(original_width, original_height)
    scaled = F.interpolate(upsampled, size=(square_size, square_size), mode=upsampler)

    if padding_direction == "vertical":
        paste_y = paste_offset[1]
        return scaled[:, :, paste_y : paste_y + original_height, :]
    if padding_direction == "horizontal":
        paste_x = paste_offset[0]
        return scaled[:, :, :, paste_x : paste_x + original_width]
    return scaled
