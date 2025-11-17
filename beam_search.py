"""Beam Search 디코딩"""
from __future__ import annotations
from typing import List, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BeamSearchDecoder:
    """Beam Search with length normalization"""

    def __init__(
        self,
        model: nn.Module,
        beam_size: int = 5,
        length_penalty: float = 0.6,
        max_len: int = 32,
    ):
        """
        Args:
            model: Transformer 모델
            beam_size: Beam width
            length_penalty: Length normalization alpha (0.6~0.8 권장)
            max_len: 최대 생성 길이
        """
        self.model = model
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.max_len = max_len

    @torch.no_grad()
    def decode(
        self,
        src: torch.Tensor,
        bos_id: int,
        eos_id: int,
        src_pad_id: int,
        tgt_pad_id: int,
    ) -> torch.Tensor:
        """Beam Search 디코딩

        Args:
            src: Source sequence [batch, src_len]
            bos_id, eos_id: Special token IDs
            src_pad_id, tgt_pad_id: Padding token IDs

        Returns:
            Best hypothesis [batch, seq_len]
        """
        batch_size = src.size(0)
        device = src.device

        # ===== 추가: Operator Type 추출 =====
        src_op_type = self.model._extract_op_type_from_tokens(src)
        # ====================================

        # Encode once
        src_emb = self.model.embed_in(src) * math.sqrt(self.model.d_model)
        
        # ===== 추가: Operator Type Embedding =====
        src_op_emb = self.model.operator_type_emb(src_op_type)
        src_emb = src_emb + src_op_emb
        # ========================================
        
        if self.model.use_position_embedding:
            src_emb = src_emb + self.model.position_emb(src_emb, is_number_sequence=False)

        src_key_padding_mask = (src == src_pad_id)
        memory = self.model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # Beam search for each sample in batch
        all_results = []

        for b in range(batch_size):
            # Single sample
            mem = memory[b:b+1]  # [1, src_len, d_model]
            src_mask = src_key_padding_mask[b:b+1] if src_key_padding_mask is not None else None

            # Initialize beam
            # beam: list of (sequence, score)
            beam = [([bos_id], 0.0)]  # (sequence, log_prob)

            for step in range(self.max_len):
                candidates = []

                for seq, score in beam:
                    # Sequence가 이미 EOS로 끝났으면 그대로 유지
                    if seq[-1] == eos_id:
                        candidates.append((seq, score))
                        continue

                    # Decode one step
                    ys = torch.tensor([seq], dtype=torch.long, device=device)  # [1, len]

                    tgt_emb = self.model.embed_out(ys) * math.sqrt(self.model.d_model)
                    if self.model.use_position_embedding:
                        tgt_emb = tgt_emb + self.model.position_emb(tgt_emb, is_number_sequence=True)

                    tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                        ys.size(1), device=device
                    )

                    out = self.model.decoder(
                        tgt_emb,
                        mem,
                        tgt_mask=tgt_mask,
                        memory_key_padding_mask=src_mask,
                    )

                    logits = self.model.out_proj(out[:, -1, :])  # [1, vocab]
                    log_probs = F.log_softmax(logits, dim=-1)[0]  # [vocab]

                    # Top-k tokens
                    topk_log_probs, topk_ids = torch.topk(log_probs, self.beam_size)

                    for log_prob, token_id in zip(topk_log_probs.tolist(), topk_ids.tolist()):
                        new_seq = seq + [token_id]
                        new_score = score + log_prob
                        candidates.append((new_seq, new_score))

                # Select top-k from candidates with length normalization
                candidates = sorted(
                    candidates,
                    key=lambda x: self._length_normalized_score(x[1], len(x[0])),
                    reverse=True
                )[:self.beam_size]

                beam = candidates

                # Early stopping: 모든 beam이 EOS로 끝났으면
                if all(seq[-1] == eos_id for seq, _ in beam):
                    break

            # Best hypothesis
            best_seq, best_score = max(
                beam,
                key=lambda x: self._length_normalized_score(x[1], len(x[0]))
            )

            # Remove BOS, convert to tensor
            best_seq = best_seq[1:]  # Remove BOS
            all_results.append(best_seq)

        # Pad to same length
        max_len = max(len(seq) for seq in all_results)
        padded = torch.full((batch_size, max_len), tgt_pad_id, dtype=torch.long, device=device)

        for i, seq in enumerate(all_results):
            padded[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

        return padded

    def _length_normalized_score(self, score: float, length: int) -> float:
        """Length normalization

        Formula: score / (length ** alpha)
        alpha = 0: no normalization (짧은 문장 선호)
        alpha = 1: full normalization
        alpha = 0.6~0.8: 보통 좋은 값
        """
        if length == 0:
            return score

        return score / (length ** self.length_penalty)


# ========================
# Greedy Decoding (Fallback)
# ========================

def greedy_decode(
    model: nn.Module,
    src: torch.Tensor,
    max_len: int,
    bos_id: int,
    eos_id: int,
    src_pad_id: int,
    tgt_pad_id: int,
) -> torch.Tensor:
    """Greedy decoding (beam_size=1인 경우 fallback)

    Args:
        model: Transformer 모델
        src: Source [batch, src_len]
        max_len: 최대 생성 길이
        bos_id, eos_id: Special tokens
        src_pad_id, tgt_pad_id: Padding tokens

    Returns:
        Generated sequence [batch, seq_len]
    """
    return model.generate(src, max_len, bos_id, eos_id, src_pad_id, tgt_pad_id)