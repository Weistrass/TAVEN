"""VAF attention scaling adapted to the Transformers 4.37 DynamicCache API."""
import math
import warnings
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    apply_rotary_pos_emb,
    repeat_kv,
)


class TavenStackVafAttention(LlamaAttention):
    def __init__(self, config, layer_idx, enhance=1.15, suppress=0.9):
        super().__init__(config, layer_idx=layer_idx)
        self.enhance = enhance
        self.suppress = suppress

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Cache]]:
        if "padding_mask" in kwargs:
            warnings.warn("padding_mask is deprecated; use attention_mask", stacklevel=2)

        batch_size, query_length, _ = hidden_states.size()
        if self.config.pretraining_tp > 1:
            key_value_slicing = (
                self.num_key_value_heads * self.head_dim
            ) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
            query_states = torch.cat(
                [F.linear(hidden_states, value) for value in query_slices], dim=-1
            )
            key_states = torch.cat(
                [F.linear(hidden_states, value) for value in key_slices], dim=-1
            )
            value_states = torch.cat(
                [F.linear(hidden_states, value) for value in value_slices], dim=-1
            )
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            batch_size, query_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, query_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            batch_size, query_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        key_value_length = key_states.shape[-2]
        if past_key_value is not None:
            key_value_length += past_key_value.get_usable_length(
                key_value_length, self.layer_idx
            )
        cos, sin = self.rotary_emb(value_states, seq_len=key_value_length)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        attention_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.head_dim)

        system_length = 35
        image_length = 576
        image_end = system_length + image_length
        if query_length > image_end:
            attention_weights[:, :, image_end:, system_length:image_end] *= self.enhance
            attention_weights[:, :, image_end:, :system_length] *= self.suppress
        else:
            attention_weights[:, :, :, system_length:image_end] *= self.enhance
            attention_weights[:, :, :, :system_length] *= self.suppress

        expected = (batch_size, self.num_heads, query_length, key_value_length)
        if attention_weights.size() != expected:
            raise ValueError(
                "Attention weights should have size %s, got %s"
                % (expected, tuple(attention_weights.size()))
            )
        if attention_mask is not None:
            expected_mask = (batch_size, 1, query_length, key_value_length)
            if attention_mask.size() != expected_mask:
                raise ValueError(
                    "Attention mask should have size %s, got %s"
                    % (expected_mask, tuple(attention_mask.size()))
                )
            attention_weights = attention_weights + attention_mask

        attention_weights = nn.functional.softmax(
            attention_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attention_weights = nn.functional.dropout(
            attention_weights, p=self.attention_dropout, training=self.training
        )
        attention_output = torch.matmul(attention_weights, value_states)
        expected_output = (batch_size, self.num_heads, query_length, self.head_dim)
        if attention_output.size() != expected_output:
            raise ValueError(
                "Attention output should have size %s, got %s"
                % (expected_output, tuple(attention_output.size()))
            )
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.reshape(
            batch_size, query_length, self.hidden_size
        )
        if self.config.pretraining_tp > 1:
            attention_output = attention_output.split(
                self.hidden_size // self.config.pretraining_tp, dim=2
            )
            output_slices = self.o_proj.weight.split(
                self.hidden_size // self.config.pretraining_tp, dim=1
            )
            attention_output = sum(
                F.linear(attention_output[index], output_slices[index])
                for index in range(self.config.pretraining_tp)
            )
        else:
            attention_output = self.o_proj(attention_output)
        if not output_attentions:
            attention_weights = None
        return attention_output, attention_weights, past_key_value
