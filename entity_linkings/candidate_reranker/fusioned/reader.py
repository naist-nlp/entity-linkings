from typing import Any

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5Stack

WRAPPED_ENCODER_EMBED_KEY = "encoder.encoder.embed_tokens.weight"
T5_ENCODER_EMBED_KEY = "encoder.embed_tokens.weight"
LM_HEAD_KEY = "lm_head.weight"
# The weights of a plain T5 (a base model, or a FusionDecoder saved with its encoder
# unwrapped) renamed to where they sit behind EncoderWrapper and CheckpointWrapper.
# Keys already wrapped start with "encoder.encoder." and are left as they are.
PLAIN_T5_KEY_MAPPING = {
    r"^encoder\.block\.(\d+)\.": r"encoder.encoder.block.\1.module.",
    r"^encoder\.final_layer_norm\.": "encoder.encoder.final_layer_norm.",
    r"^encoder\.embed_tokens\.": "encoder.encoder.embed_tokens.",
}


class FusionDecoder(T5ForConditionalGeneration):
    def __init__(self, config: T5Config) -> None:
        super().__init__(config)
        self.wrap_encoder()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FusionDecoder":
        """
        Load a FusionDecoder, or the weights of a plain T5 into one.

        A FusionDecoder saved with its encoder wrapped, one saved with it unwrapped, and a
        T5 on the Hub (google/flan-t5-base, say) are all read.

        It is saved with the encoder wrapped all the same, as versions before this one
        read only that. transformers reverts on saving the renamings it loaded with, and
        would otherwise write back the plain T5 names.
        """
        kwargs.setdefault("key_mapping", PLAIN_T5_KEY_MAPPING)
        model = super().from_pretrained(*args, **kwargs)
        conversions = getattr(model, "_weight_conversions", None)
        if conversions is not None:
            model._weight_conversions = [
                c for c in conversions if not set(getattr(c, "source_patterns", [])) & PLAIN_T5_KEY_MAPPING.keys()
            ]
        return model

    def ties_lm_head(self) -> bool:
        """
        Whether lm_head shares the weights of the input embeddings.

        transformers 5 forces `tie_word_embeddings` of a T5Config to True, and keeps what
        the saved config said as `scale_decoder_outputs`, the two going together in T5:
        the original T5 ties them and scales, T5 v1.1 and FLAN-T5 do neither. Tying them
        for the latter would overwrite one with the other, when loading its state dict
        or resizing its embeddings.
        """
        return getattr(self.config, "scale_decoder_outputs", True)

    def get_expanded_tied_weights_keys(self, all_submodels: bool = False) -> dict:
        tied = super().get_expanded_tied_weights_keys(all_submodels=all_submodels)
        if not self.ties_lm_head():
            tied.pop(LM_HEAD_KEY, None)
        return tied

    def forward(
            self,
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any
        ) -> tuple[Any, ...]:

        if input_ids is not None:
            if input_ids.dim() == 3:
                self.encoder.n_passages = input_ids.size(1)
            input_ids = input_ids.view(input_ids.size(0), -1)
        if attention_mask is not None:
            attention_mask = attention_mask.view(attention_mask.size(0), -1)

        return super(FusionDecoder, self).forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )

    def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            num_beams: int = 3,
            max_new_tokens: int = 200,
            min_length: int = 2
        ) -> torch.Tensor:
        self.encoder.n_passages = input_ids.size(1)
        return super().generate(
            input_ids=input_ids.view(input_ids.size(0), -1),
            attention_mask=attention_mask.view(attention_mask.size(0), -1),
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            min_length=min_length
        )

    def retarget_tied_encoder_key(self, wrapped: bool) -> None:
        """
        Point the tied-weight mapping at the encoder embeddings' current path.

        T5 declares the tie as `encoder.embed_tokens.weight`, which stops naming a
        registered parameter once the stack sits behind an EncoderWrapper. Loading
        then finds a key it never restored, takes it for one the checkpoint supplied,
        and compares a real tensor against one still on the meta device.
        """
        tied = getattr(self, "all_tied_weights_keys", None)
        if tied is None:
            return
        stale, current = (T5_ENCODER_EMBED_KEY, WRAPPED_ENCODER_EMBED_KEY) if wrapped \
            else (WRAPPED_ENCODER_EMBED_KEY, T5_ENCODER_EMBED_KEY)
        if stale in tied:
            tied[current] = tied.pop(stale)

    def wrap_encoder(self, use_checkpoint: bool =False) -> None:
        """
        Wrap T5 encoder to obtain a Fusion-in-Decoder model.
        """
        self.encoder = EncoderWrapper(self.encoder, use_checkpoint=use_checkpoint)
        self.retarget_tied_encoder_key(wrapped=True)

    def unwrap_encoder(self) -> None:
        """
        Unwrap Fusion-in-Decoder encoder, useful to load T5 weights.
        """
        self.encoder = self.encoder.encoder
        self.retarget_tied_encoder_key(wrapped=False)
        block = []
        for mod in self.encoder.block:
            block.append(mod.module)
        self.encoder.block = nn.ModuleList(block)

    def load_t5(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.unwrap_encoder()
        self.load_state_dict(state_dict)
        self.wrap_encoder()

    def set_checkpoint(self, use_checkpoint: bool) -> None:
        assert isinstance(self.encoder, EncoderWrapper), "Encoder must be wrapped to set checkpointing."
        for mod in self.encoder.encoder.block:
            mod.use_checkpoint = use_checkpoint


class EncoderWrapper(torch.nn.Module):
    def __init__(self, encoder: T5Stack, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.main_input_name = encoder.main_input_name
        self.encoder = encoder
        apply_checkpoint_wrapper(self.encoder, use_checkpoint)

    @property
    def embed_tokens(self) -> nn.Module:
        # T5 reaches through the encoder for its input embeddings when it ties them to
        # the output ones, which every plain t5-* checkpoint does.
        return self.encoder.embed_tokens

    @embed_tokens.setter
    def embed_tokens(self, value: nn.Module) -> None:
        self.encoder.embed_tokens = value

    # T5 sets the encoder's input embeddings through these when it resizes them
    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings: nn.Module) -> None:
        self.encoder.set_input_embeddings(new_embeddings)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> BaseModelOutput:
        bs, total_length = input_ids.size()
        passage_length = total_length // self.n_passages
        input_ids = input_ids.view(bs * self.n_passages, passage_length)
        attention_mask = attention_mask.view(bs * self.n_passages, passage_length)

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        return BaseModelOutput(
            last_hidden_state=outputs[0].view(bs, self.n_passages * passage_length, -1),
            hidden_states=outputs[1:],
            attentions=None
        )


class CheckpointWrapper(nn.Module):
    def __init__(self, module: nn.Module, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.module = module
        self.use_checkpoint = use_checkpoint

    def forward(
            self,
            hidden_states: dict[str, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            position_bias: torch.Tensor | None = None,
            encoder_hidden_states: torch.Tensor | None = None,
            encoder_attention_mask: torch.Tensor | None = None,
            encoder_decoder_position_bias: torch.Tensor | None = None,
            **kwargs: Any
        ) -> Any:
        if self.use_checkpoint and self.training:
            kwargs = {k: v for k, v in kwargs.items() if v is not None}
            def custom_forward(*inputs: Any) -> Any:
                output = self.module(*inputs, **kwargs)
                empty = torch.tensor(
                    [],
                    dtype=torch.float,
                    device=output[0].device,
                    requires_grad=True)
                output = tuple(x if x is not None else empty for x in output)
                return output

            output = torch.utils.checkpoint.checkpoint(
                custom_forward,
                hidden_states,
                attention_mask,
                position_bias,
                encoder_hidden_states,
                encoder_attention_mask,
                encoder_decoder_position_bias,
            )
            output = tuple(x if x.size() != 0 else None for x in output)
        else:
            output = self.module(
                hidden_states,
                attention_mask=attention_mask,
                position_bias=position_bias,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                encoder_decoder_position_bias=encoder_decoder_position_bias,
                **kwargs,
            )
        return output


def apply_checkpoint_wrapper(t5stack: T5Stack, use_checkpoint: bool) -> None:
    """
    Wrap each block of the encoder to enable checkpointing.
    """
    block = []
    for mod in t5stack.block:
        wrapped_mod = CheckpointWrapper(mod, use_checkpoint)
        block.append(wrapped_mod)
    t5stack.block = nn.ModuleList(block)
