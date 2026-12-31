import os
from typing import Optional

import torch
import torch.nn as nn

from entity_linkings.utils import ModelConfig, get_pooler, load_model, load_weights_into


class Encoder(nn.Module):
    '''
    Cross Encoder for entity disambiguation.
    '''

    # to suppress an AttributeError when training
    _keys_to_ignore_on_save = None
    def __init__(self, model_name_or_path: str, pooling: str = 'first') -> None:
        super().__init__()
        self.encoder = load_model(model_name_or_path)
        self.projection = nn.Linear(self.encoder.config.hidden_size, 1)
        self.pooler = get_pooler(pooling)
        self.config = ModelConfig({"model_name_or_path": model_name_or_path, "pooling": pooling})

    def resize_token_embeddings(self, new_num_tokens: int) -> None:
        self.encoder.resize_token_embeddings(new_num_tokens)

    # Trainer calls these on the model it is given when gradient_checkpointing is set,
    # so they are passed on to the encoder, which is the one that knows how.
    def gradient_checkpointing_enable(self, **kwargs) -> None:
        self.encoder.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.encoder.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self) -> bool:
        return self.encoder.is_gradient_checkpointing

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids
        encoder_outputs = self.encoder(**model_inputs)
        last_hidden_state = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(last_hidden_state, attention_mask)
        return pooled_output # (bs, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None) -> tuple[torch.Tensor|None, torch.Tensor]:
        bs, cs, length = input_ids.size()
        input_ids = input_ids.view(bs * cs, length)
        attention_mask = attention_mask.view(bs * cs, length)
        if token_type_ids is not None:
            token_type_ids = token_type_ids.view(bs * cs, length)

        outputs = self.encode(input_ids, attention_mask, token_type_ids)  # (bs, hidden_size)
        scores = self.projection(outputs).squeeze(-1)  # (bs, )
        scores = scores.view(bs, cs) # (bs, cs)

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(scores, labels)
        return (loss, scores)

    def save_pretrained(self, save_directory: str) -> None:
        self.encoder.save_pretrained(save_directory)
        torch.save(self.projection.state_dict(), os.path.join(save_directory, "projection.pt"))

    def load_weights(self, load_directory: str) -> None:
        '''Load the weights saved by save_pretrained into this model, as the Trainer does from a checkpoint.'''
        load_weights_into(self.encoder, load_directory)
        self.projection.load_state_dict(torch.load(os.path.join(load_directory, "projection.pt"), map_location="cpu"))

    @classmethod
    def from_pretrained(cls, load_directory: str, pooling: str = "first") -> "Encoder":
        '''The model saved by save_pretrained in load_directory.

        Only the weights are saved there. The pooling comes from the reranker's config,
        which save_pretrained of the reranker writes as reranker_config.json.
        '''
        model = cls(load_directory, pooling=pooling)
        model.projection.load_state_dict(torch.load(os.path.join(load_directory, "projection.pt"), map_location="cpu"))
        return model
