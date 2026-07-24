# Query and prompt construction for LLaVA-prior.
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_PLACEHOLDER, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates


def build_queries(class_names: Iterable[str]) -> List[str]:
    queries = []
    for class_name in class_names:
        if "bg" in class_name.lower():
            continue
        class_prompt = class_name.replace(",", " or ")
        queries.append(
            "Does the image have the class of a {0} ? Answer yes or no for this question. "
            "If no, just say 'No.' If yes, the answer has to be two sentences, the first "
            "sentence is 'yes, it contains a {0}.' the second sentence is to describe the {0}. ".format(class_prompt)
        )
    return queries


def read_classes(class_file: str) -> Dict[str, int]:
    with open(class_file, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    return {name: idx for idx, name in enumerate(names)}


def infer_conv_mode(model_name: str, requested_mode: Optional[str]) -> str:
    if "llama-2" in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "mistral" in model_name.lower():
        conv_mode = "mistral_instruct"
    elif "v1.6-34b" in model_name.lower():
        conv_mode = "chatml_direct"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    else:
        conv_mode = "llava_v0"
    return requested_mode or conv_mode


def _prepare_prompt(query: str, model, image_token: str, conv_mode: str) -> str:
    if IMAGE_PLACEHOLDER in query:
        replacement = image_token if model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN
        query = re.sub(IMAGE_PLACEHOLDER, replacement, query)
    else:
        query = (image_token if model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN) + "\n" + query

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def _query_class_name(query: str, label_dict: Dict[str, int]) -> Optional[str]:
    for class_name in label_dict.keys():
        if class_name in query or class_name.replace(",", " or ") in query:
            return class_name
    return None


def _query_items(queries: Sequence[str], label_dict: Dict[str, int]) -> List[Tuple[str, str]]:
    items = []
    for query in queries:
        class_name = _query_class_name(query, label_dict)
        if class_name is not None:
            items.append((query, class_name))
    return items
