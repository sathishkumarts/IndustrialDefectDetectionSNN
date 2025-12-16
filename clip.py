"""Local wrapper providing `load` and `tokenize` compatible with OpenAI CLIP's API.

This delegates model loading to the bundled `AnomalyCLIP_lib.model_load.load`
and uses the included `SimpleTokenizer` to provide a `tokenize` helper.
"""
from typing import Iterable, List, Union

import torch

from AnomalyCLIP_lib import model_load
from AnomalyCLIP_lib.simple_tokenizer import SimpleTokenizer

_tokenizer = SimpleTokenizer()


def load(name: str, device: Union[str, torch.device] = "cpu", **kwargs):
    return model_load.load(name, device=device, **kwargs)


def tokenize(texts: Union[str, Iterable[str]], context_length: int = 77) -> torch.LongTensor:
    if isinstance(texts, str):
        texts = [texts]

    tokenized: List[List[int]] = []
    start_id = _tokenizer.encoder.get('<|startoftext|>')
    end_id = _tokenizer.encoder.get('<|endoftext|>')

    for text in texts:
        enc = _tokenizer.encode(text)
        enc = [start_id] + enc + [end_id]
        if len(enc) > context_length:
            enc = enc[:context_length]
            enc[-1] = end_id
        # pad with zeros
        enc = enc + [0] * (context_length - len(enc))
        tokenized.append(enc)

    return torch.LongTensor(tokenized)
