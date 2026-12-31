from typing import Optional

import torch
import torch.nn as nn

from entity_linkings.utils import ModelConfig, get_pooler, load_model, load_weights_into

from ..loss import contrastive_loss


class DualBERTModel(nn.Module):
    # to suppress an AttributeError when training
    _keys_to_ignore_on_save = None

    def __init__(
            self,
            model_name_or_path: str,
            pooling: str = "first",
            distance: str = "inner_product",
            temperature: float = 1.0,
            attn_implementation: Optional[str] = None,
            candidate_model_name_or_path: Optional[str] = None,
        ) -> None:
        """Dual-Encoder BERT Model for Span Retrieval
        Args:
            model_name_or_path (str): Pre-trained model name or path
            pooling (str): Pooling method for obtaining fixed-size representations ('first', 'mean', "last")
            distance (str): Similarity metric for retrieval ('inner_product', 'cosine', 'euclidean')
            temperature (float): Temperature parameter for scaling similarity scores
            attn_implementation (str): Attention implementation of the encoders, see load_model.
                Left out of the saved config, as which ones work depends on the machine.
            candidate_model_name_or_path (str): Where the candidate encoder is loaded from,
                when it is not model_name_or_path (a saved model keeps the two apart)
        """
        super().__init__()
        self.mention_encoder = load_model(model_name_or_path, attn_implementation)
        self.candidate_encoder = load_model(candidate_model_name_or_path or model_name_or_path, attn_implementation)
        self.hidden_size = self.mention_encoder.config.hidden_size * 2 if pooling == "concat" else self.mention_encoder.config.hidden_size
        self.pooler = get_pooler(pooling)
        if distance not in ['inner_product', 'cosine', 'euclidean']:
            raise ValueError("Distance must be 'inner_product' or 'cosine'.")
        self.distance = distance
        self.temperature = temperature
        self.config = ModelConfig({
            "model_name_or_path": model_name_or_path,
            "pooling": pooling,
            "distance": distance,
            "temperature": temperature
        })

    def encode_mention(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids
        outputs = self.mention_encoder(**model_inputs).last_hidden_state
        outputs = self.pooler(outputs, attention_mask)
        return outputs

    def encode_candidate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids
        outputs = self.candidate_encoder(**model_inputs).last_hidden_state
        outputs = self.pooler(outputs, attention_mask)
        return outputs

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: Optional[torch.Tensor] = None,
            candidates_input_ids: Optional[torch.Tensor] = None,
            candidates_attention_mask: Optional[torch.Tensor] = None,
            candidates_token_type_ids: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            **similarity_masks: torch.Tensor,
        ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        mention_embeddings = self.encode_mention(input_ids, attention_mask, token_type_ids) # (bs, hidden_size)
        candidates_embeddings = self.encode_candidate(candidates_input_ids, candidates_attention_mask, candidates_token_type_ids) # (cs, hidden_size)
        return self.score_embeddings(mention_embeddings, candidates_embeddings, labels, **similarity_masks)

    def score_embeddings(
            self,
            mention_embeddings: torch.Tensor,
            candidates_embeddings: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            **similarity_masks: torch.Tensor,
        ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        '''Scores and loss from embeddings already computed.

        `similarity_masks` are those of `contrastive_loss`, added by the collator.
        '''
        # TODO(multi-GPU): share candidates across processes, as in TextEmbeddingModel.score_embeddings
        return contrastive_loss(
            mention_embeddings, candidates_embeddings, labels, self.distance, self.temperature, **similarity_masks
        )

    def resize_token_embeddings(self, new_num_tokens: int) -> None:
        self.mention_encoder.resize_token_embeddings(new_num_tokens)
        self.candidate_encoder.resize_token_embeddings(new_num_tokens)

    # Trainer calls these on the model it is given when gradient_checkpointing is set,
    # so they are passed on to both encoders, which are the ones that know how.
    def gradient_checkpointing_enable(self, **kwargs) -> None:
        self.mention_encoder.gradient_checkpointing_enable(**kwargs)
        self.candidate_encoder.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.mention_encoder.gradient_checkpointing_disable()
        self.candidate_encoder.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self) -> bool:
        return self.mention_encoder.is_gradient_checkpointing and self.candidate_encoder.is_gradient_checkpointing

    def save_pretrained(self, save_directory: str) -> None:
        self.mention_encoder.save_pretrained(f"{save_directory}/context_model")
        self.candidate_encoder.save_pretrained(f"{save_directory}/candidate_model")

    def load_weights(self, load_directory: str) -> None:
        '''Load the weights saved by save_pretrained into this model, as the Trainer does from a checkpoint.'''
        load_weights_into(self.mention_encoder, f"{load_directory}/context_model")
        load_weights_into(self.candidate_encoder, f"{load_directory}/candidate_model")

    @classmethod
    def from_pretrained(
            cls,
            load_directory: str,
            pooling: str = "first",
            distance: str = "inner_product",
            temperature: float = 1.0,
            attn_implementation: Optional[str] = None,
        ) -> "DualBERTModel":
        '''The model saved by save_pretrained in load_directory.

        Only the weights are saved there. The settings come from the retriever's config,
        which save_pretrained of the retriever writes as retriever_config.json.
        '''
        return cls(
            f"{load_directory}/context_model",
            pooling=pooling,
            distance=distance,
            temperature=temperature,
            attn_implementation=attn_implementation,
            candidate_model_name_or_path=f"{load_directory}/candidate_model",
        )
