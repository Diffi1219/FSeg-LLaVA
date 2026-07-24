from PIL import Image
from io import BytesIO
import base64
import torch
import math
import ast
import numpy as np
import cv2

from transformers import StoppingCriteria
from llava.constants import IMAGE_TOKEN_INDEX


def select_best_resolution(original_size, possible_resolutions):
    """
    Selects the best resolution from a list of possible resolutions based on the original size.

    Args:
        original_size (tuple): The original size of the image in the format (width, height).
        possible_resolutions (list): A list of possible resolutions in the format [(width1, height1), (width2, height2), ...].

    Returns:
        tuple: The best fit resolution in the format (width, height).
    """
    original_width, original_height = original_size
    best_fit = None
    max_effective_resolution = 0
    min_wasted_resolution = float('inf')

    for width, height in possible_resolutions:
        scale = min(width / original_width, height / original_height)
        downscaled_width, downscaled_height = int(original_width * scale), int(original_height * scale)
        effective_resolution = min(downscaled_width * downscaled_height, original_width * original_height)
        wasted_resolution = (width * height) - effective_resolution

        if effective_resolution > max_effective_resolution or (effective_resolution == max_effective_resolution and wasted_resolution < min_wasted_resolution):
            max_effective_resolution = effective_resolution
            min_wasted_resolution = wasted_resolution
            best_fit = (width, height)

    return best_fit


def resize_and_pad_image(image, target_resolution):
    """
    Resize and pad an image to a target resolution while maintaining aspect ratio.

    Args:
        image (PIL.Image.Image): The input image.
        target_resolution (tuple): The target resolution (width, height) of the image.

    Returns:
        PIL.Image.Image: The resized and padded image.
    """
    original_width, original_height = image.size
    target_width, target_height = target_resolution

    scale_w = target_width / original_width
    scale_h = target_height / original_height

    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)

    # Resize the image
    resized_image = image.resize((new_width, new_height))

    new_image = Image.new('RGB', (target_width, target_height), (0, 0, 0))
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_image.paste(resized_image, (paste_x, paste_y))

    return new_image


def divide_to_patches(image, patch_size):
    """
    Divides an image into patches of a specified size.

    Args:
        image (PIL.Image.Image): The input image.
        patch_size (int): The size of each patch.

    Returns:
        list: A list of PIL.Image.Image objects representing the patches.
    """
    patches = []
    width, height = image.size
    for i in range(0, height, patch_size):
        for j in range(0, width, patch_size):
            box = (j, i, j + patch_size, i + patch_size)
            patch = image.crop(box)
            patches.append(patch)

    return patches


def get_anyres_image_grid_shape(image_size, grid_pinpoints, patch_size):
    """
    Calculate the shape of the image patch grid after the preprocessing for images of any resolution.

    Args:
        image_size (tuple): The size of the input image in the format (width, height).
        grid_pinpoints (str): A string representation of a list of possible resolutions.
        patch_size (int): The size of each image patch.

    Returns:
        tuple: The shape of the image patch grid in the format (width, height).
    """
    if type(grid_pinpoints) is list:
        possible_resolutions = grid_pinpoints
    else:
        possible_resolutions = ast.literal_eval(grid_pinpoints)
    width, height = select_best_resolution(image_size, possible_resolutions)
    return width // patch_size, height // patch_size


def process_anyres_image(image, processor, grid_pinpoints):
    """
    Process an image with variable resolutions.

    Args:
        image (PIL.Image.Image): The input image to be processed.
        processor: The image processor object.
        grid_pinpoints (str): A string representation of a list of possible resolutions.

    Returns:
        torch.Tensor: A tensor containing the processed image patches.
    """
    if type(grid_pinpoints) is list:
        possible_resolutions = grid_pinpoints
    else:
        possible_resolutions = ast.literal_eval(grid_pinpoints)
    best_resolution = select_best_resolution(image.size, possible_resolutions)
    image_padded = resize_and_pad_image(image, best_resolution)
    # image_padded = image.resize(best_resolution)

    patches = divide_to_patches(image_padded, processor.crop_size['height'])

    image_original_resize = image.resize((processor.size['shortest_edge'], processor.size['shortest_edge']))

    image_patches = [image_original_resize] + patches
    image_patches = [processor.preprocess(image_patch, return_tensors='pt')['pixel_values'][0]
                     for image_patch in image_patches]
    return torch.stack(image_patches, dim=0), best_resolution


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result


def expand2square_with_metadata(pil_img, background_color):
    width, height = pil_img.size
    metadata = {
        "original_size": (width, height),
        "padding_direction": None,
    }

    if width == height:
        metadata["padding_direction"] = "equal"
        metadata["paste_offset"] = 0
        return pil_img, metadata
    elif width > height:
        padded_img = Image.new(pil_img.mode, (width, width), background_color)
        paste_y = (width - height) // 2
        padded_img.paste(pil_img, (0, paste_y))
        metadata["padding_direction"] = "vertical"
        metadata["paste_offset"] = (0, paste_y)
    else:
        padded_img = Image.new(pil_img.mode, (height, height), background_color)
        paste_x = (height - width) // 2
        padded_img.paste(pil_img, (paste_x, 0))
        metadata["padding_direction"] = "horizontal"
        metadata["paste_offset"] = (paste_x, 0)

    return padded_img, metadata

def resize2square_with_metadata(pil_img, background_color=None):
    width, height = pil_img.size
    metadata = {
        "original_size": (width, height),
        "resize_direction": None,
    }

    if width == height:
        return pil_img, metadata
    
    if width > height:
        resized_img = pil_img.resize((width, width), Image.Resampling.LANCZOS)
        metadata["resize_direction"] = "vertical"
    else:
        resized_img = pil_img.resize((height, height), Image.Resampling.LANCZOS)
        metadata["resize_direction"] = "horizontal"

    return resized_img, metadata
    

def crop_tensor_using_metadata(padded_tensor, metadata):
    """
    Crop a padded tensor back to the original image shape.

    Args:
        padded_tensor (Tensor): Padded tensor with shape (1, H, H).
        metadata (dict): Original size and padding offset metadata.

    Returns:
        Tensor: Restored tensor with shape (1, H, W).
    """
    original_width, original_height = metadata["original_size"]
    padding_direction = metadata["padding_direction"]
    paste_offset = metadata["paste_offset"]

    if padding_direction == "horizontal":
        x_start = paste_offset[0]
        x_end = x_start + original_width
        cropped_tensor = padded_tensor[:, x_start:x_end, :]
    elif padding_direction == "vertical":
        y_start = paste_offset[1]
        y_end = y_start + original_height
        cropped_tensor = padded_tensor[:, :, y_start:y_end]
    else:
        cropped_tensor = padded_tensor

    return cropped_tensor



def process_images(images, image_processor, model_cfg):
    image_aspect_ratio = getattr(model_cfg, "image_aspect_ratio", None)
    new_images = []
    metadata_list = []
    if image_aspect_ratio == 'pad':
        for image in images:
            image, metadata = expand2square_with_metadata(image, tuple(int(x*255) for x in image_processor.image_mean))
            # image, metadata = resize2square_with_metadata(image)
            metadata_list.append(metadata) #(3, 683, 512)->(3, 683, 683)
            image = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0] #(3, 336, 336)
            new_images.append(image)
    elif image_aspect_ratio == "anyres":
        for image in images:
            width, height = image.size
            image, best_resolution = process_anyres_image(image, image_processor, model_cfg.image_grid_pinpoints)
            
            metadata = {"original_size": (width, height), 
            "padding_direction": None,
            "best_resolution": best_resolution
            }
            metadata_list.append(metadata)

            new_images.append(image)
    elif image_aspect_ratio == 'resize':
        for image in images:
            image, metadata = resize2square_with_metadata(image)
            metadata_list.append(metadata) #(3, 683, 512)->(3, 683, 683)
            image = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0] #(3, 336, 336)
            new_images.append(image)
    else:
        return image_processor(images, return_tensors='pt')['pixel_values']
    if all(x.shape == new_images[0].shape for x in new_images):
        new_images = torch.stack(new_images, dim=0)
    return new_images, metadata_list


def tokenizer_image_token(prompt, tokenizer, image_token_index=IMAGE_TOKEN_INDEX, return_tensors=None):
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split('<image>')] #[Text1token, Text2token]
    # print('prompt_chunks', prompt_chunks)

    def insert_separator(X, sep):
        return [ele for sublist in zip(X, [sep]*len(X)) for ele in sublist][:-1]

    input_ids = []
    offset = 0

    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        offset = 1
        input_ids.append(prompt_chunks[0][0])

    for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(x[offset:])
    # print('input_ids: ', input_ids)
    # prompt chunks is [[text1 token],[text2 token]]
    #input_ids is [<bos> token, text1 token, -200, text2 token]

    if return_tensors is not None:
        if return_tensors == 'pt':
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f'Unsupported tensor type: {return_tensors}')
    return input_ids


def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]

class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = []
        self.max_keyword_len = 0
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            if len(cur_keyword_ids) > self.max_keyword_len:
                self.max_keyword_len = len(cur_keyword_ids)
            self.keyword_ids.append(torch.tensor(cur_keyword_ids))
        self.tokenizer = tokenizer
        self.start_len = input_ids.shape[1]
    
    def call_for_batch(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        offset = min(output_ids.shape[1] - self.start_len, self.max_keyword_len)
        self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]
        for keyword_id in self.keyword_ids:
            truncated_output_ids = output_ids[0, -keyword_id.shape[0]:]
            if torch.equal(truncated_output_ids, keyword_id):
                return True
        outputs = self.tokenizer.batch_decode(output_ids[:, -offset:], skip_special_tokens=True)[0]
        for keyword in self.keywords:
            if keyword in outputs:
                return True
        return False
    
    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        outputs = []
        for i in range(output_ids.shape[0]):
            outputs.append(self.call_for_batch(output_ids[i].unsqueeze(0), scores))
        return all(outputs)

def process_tensor_dict(original_dict):
    keys = original_dict.keys()
    th=0.2
    if len(keys) >= 4:
        new_dict = {}
        prob_dict = {}
        for key in keys:
            other_tensors = [original_dict[k] for k in keys if k != key]
            stacked_tensors = torch.stack(other_tensors)
            max_values = torch.max(stacked_tensors, dim=0).values
            current_tensor = original_dict[key]
            new_tensor = current_tensor - max_values
            # new_tensor[new_tensor<0] = 0
            # new_tensor_mean = torch.mean(new_tensor.flatten(0))
            # new_tensor_mean = torch.max(new_tensor.flatten(0))
            # prob = (new_tensor - torch.min(new_tensor.flatten(0)))/(torch.max(new_tensor.flatten(0)) - torch.min(new_tensor.flatten(0)) + 1e-8)
            prob = new_tensor / (torch.max(new_tensor.flatten(0))+1e-8)
            prob[prob < th] = 0
            new_tensor[prob < th] = 0
            new_tensor[prob >= th] = 1 
            
            prob = prob
            prob_dict[key] = prob
            new_dict[key] = new_tensor
    else:
        new_dict = {}
        prob_dict = {}
        for key in keys:
            new_tensor = original_dict[key].clone()
            new_tensor_indexes = torch.zeros_like(new_tensor)
            new_tensor_indexes[new_tensor > 1e-5] = 1
            new_tensor_mean = (torch.sum(new_tensor.flatten(0))/ (torch.sum(new_tensor_indexes.flatten(0))+1e-8))
            # new_tensor_max = torch.max(new_tensor.flatten(0))
            # new_tensor = new_tensor - (0.9*(new_tensor_max-new_tensor_mean) + new_tensor_mean)
            new_tensor = new_tensor - new_tensor_mean
            prob = new_tensor/(torch.max(new_tensor.flatten(0))+1e-8)
            # prob = (new_tensor - torch.min(new_tensor.flatten(0)))/(torch.max(new_tensor.flatten(0)) - torch.min(new_tensor.flatten(0)) + 1e-8)
            prob[prob < th] = 0
            new_tensor[prob < th] = 0
            new_tensor[prob >= th] = 1
            new_dict[key] = new_tensor
            prob_dict[key] = prob
        
    return new_dict, prob_dict


def farthest_point_sampling(points, num_samples):
    points = np.array(points)
    if len(points) == 0:
        return np.zeros((0, 2), dtype=int)
    num_samples = min(num_samples, len(points))
    
    selected_indices = []
    initial_idx = np.random.choice(len(points))
    selected_indices.append(initial_idx)
    
    distances = np.full(len(points), np.inf)
    distances = np.linalg.norm(points - points[initial_idx], axis=1)
    
    for _ in range(1, num_samples):
        distances[selected_indices] = -np.inf
        farthest_idx = np.argmax(distances)
        selected_indices.append(farthest_idx)
        new_dists = np.linalg.norm(points - points[farthest_idx], axis=1)
        distances = np.minimum(distances, new_dists)
    
    selected_points = points[selected_indices]
    selected_points_xy = selected_points[:, [1, 0]]
    return selected_points_xy

def probability_weighted_sampling(mask, prob_map, num_samples):
    """
    Sample points from a foreground mask using probability weights.

    Args:
        mask: Binary foreground mask with shape (H, W).
        prob_map: Probability map with shape (H, W).
        num_samples: Number of sampled points.

    Returns:
        selected_points_xy: Sampled points with shape (N, 2), in (x, y) order.
    """
    foreground_points = np.argwhere(mask == 1)
    if len(foreground_points) == 0:
        return np.zeros((0, 2), dtype=int)
    
    prob_values = prob_map[mask == 1].astype(np.float32)
    prob_values = prob_values / (prob_values.sum())
    
    num_samples = min(num_samples, len(foreground_points))
    selected_indices = np.random.choice(
        len(foreground_points),
        size=num_samples,
        p=prob_values,
        replace=True,
    )
    
    selected_points = foreground_points[selected_indices]
    selected_points_xy = selected_points[:, [1, 0]]
    return selected_points_xy


def mask_to_boxes(mask, mode='single'):
    """
    Convert a binary mask to bounding boxes.

    Args:
        mask: Binary mask with shape (H, W).
        mode: 
            'single' - one box around the whole mask.
            'multi' - one box for each connected component.

    Returns:
        boxes: Bounding boxes as [[x_min, y_min, x_max, y_max], ...].
    """
    boxes = []
    if np.all(mask == 0):
        return boxes
    
    if mode == 'single':
        foreground = np.argwhere(mask == 1)
        if len(foreground) == 0:
            return np.zeros((0, 4), dtype=int)
        y_min, x_min = foreground.min(axis=0)
        y_max, x_max = foreground.max(axis=0)
        boxes.append([x_min, y_min, x_max, y_max])
    
    elif mode == 'multi':
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append([x, y, x + w, y + h])
    
    return boxes
