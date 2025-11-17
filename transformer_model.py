"""Transformer 모델 (ALiBi + 자릿수별 위치 임베딩)"""
from __future__ import annotations
from typing import List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================
# Tokenizer (역방향 생성 지원)
# ========================

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"

INPUT_CHARS = list("0123456789+-*/()")
OUTPUT_CHARS = list("0123456789")

# 연산자 타입 정의
OPERATOR_TYPES = {
    'digit': 0,      # 0-9
    'add': 1,        # +
    'sub': 2,        # -
    'mul': 3,        # *
    'div': 4,        # /
    'paren_open': 5, # (
    'paren_close': 6,# )
    'special': 7,    # PAD, BOS, EOS
}

def get_operator_type(char: str) -> int:
    """문자에 대한 연산자 타입 인덱스 반환"""
    if char.isdigit():
        return OPERATOR_TYPES['digit']
    elif char == '+':
        return OPERATOR_TYPES['add']
    elif char == '-':
        return OPERATOR_TYPES['sub']
    elif char == '*':
        return OPERATOR_TYPES['mul']
    elif char == '/':
        return OPERATOR_TYPES['div']
    elif char == '(':
        return OPERATOR_TYPES['paren_open']
    elif char == ')':
        return OPERATOR_TYPES['paren_close']
    else:  # PAD, BOS, EOS
        return OPERATOR_TYPES['special']


class CharTokenizer:
    """문자 단위 토크나이저 (역방향 생성 지원)"""

    def __init__(self, chars: List[str], add_special: bool, reverse: bool = False):
        """
        Args:
            chars: 토크나이저에 포함할 문자 리스트
            add_special: 특수 토큰 추가 여부
            reverse: True면 인코딩 시 문자열 역순 (역방향 생성용)
        """
        vocab = list(chars)
        self.reverse = reverse

        self.pad = PAD if add_special else None
        self.bos = BOS if add_special else None
        self.eos = EOS if add_special else None

        if add_special:
            vocab = [PAD, BOS, EOS] + vocab

        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, s: str, add_bos_eos: bool) -> List[int]:
        """문자열을 정수 리스트로 변환"""
        # 역방향 생성: 문자열을 뒤집어서 인코딩
        if self.reverse:
            s = s[::-1]

        ids: List[int] = []

        if add_bos_eos and self.bos is not None:
            ids.append(self.stoi[self.bos])

        for ch in s:
            idx = self.stoi.get(ch, None)
            if idx is None:
                raise ValueError(f"Unknown char '{ch}' for tokenizer.")
            ids.append(idx)

        if add_bos_eos and self.eos is not None:
            ids.append(self.stoi[self.eos])

        return ids

    def decode(self, ids: List[int], strip_special: bool = True) -> str:
        """정수 리스트를 문자열로 변환"""
        s = "".join(self.itos[i] for i in ids if i in self.itos)

        if strip_special and self.bos:
            s = s.replace(self.bos, "")
        if strip_special and self.eos:
            s = s.replace(self.eos, "")
        if strip_special and self.pad:
            s = s.replace(self.pad, "")

        # 역방향 생성: 디코딩 후 다시 뒤집기
        if self.reverse:
            s = s[::-1]

        return s

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi.get(PAD, 0)

    @property
    def bos_id(self) -> int:
        return self.stoi.get(BOS, 0)

    @property
    def eos_id(self) -> int:
        return self.stoi.get(EOS, 0)


# ========================
# ALiBi Positional Bias
# ========================

class ALiBiPositionalBias(nn.Module):
    """ALiBi (Attention with Linear Biases) - 길이 일반화를 위한 상대 위치 인코딩

    학습 시 본 길이보다 긴 시퀀스에도 잘 일반화됨.
    """

    def __init__(self, num_heads: int):
        super().__init__()
        self.num_heads = num_heads

        # ALiBi slopes: 각 head마다 다른 기울기
        # 논문: m = 2^(-8/n * i) for i in 1..n
        slopes = torch.tensor([
            2 ** (-8 / num_heads * (i + 1))
            for i in range(num_heads)
        ])
        self.register_buffer('slopes', slopes)

    def forward(self, seq_len: int) -> torch.Tensor:
        """
        Args:
            seq_len: 시퀀스 길이

        Returns:
            ALiBi bias [num_heads, seq_len, seq_len]
        """
        # 상대 위치: [0, 1, 2, ..., seq_len-1]
        # attention은 (query, key) 거리에 비례한 bias 적용
        positions = torch.arange(seq_len, device=self.slopes.device)
        relative_positions = positions[None, :] - positions[:, None]  # [seq_len, seq_len]

        # ALiBi bias: -slope * |relative_position|
        # shape: [num_heads, seq_len, seq_len]
        bias = -torch.abs(relative_positions[None, :, :]) * self.slopes[:, None, None]

        return bias


# ========================
# Digit Position Embedding
# ========================

class DigitPositionEmbedding(nn.Module):
    """자릿수별 위치 임베딩 (일의자리, 십의자리, 백의자리 등)

    숫자의 각 자릿수 위치를 명시적으로 학습
    """

    def __init__(self, d_model: int, max_positions: int = 20):
        super().__init__()
        self.position_embedding = nn.Embedding(max_positions, d_model)
        self.max_positions = max_positions

    def forward(self, x: torch.Tensor, is_number_sequence: bool = False) -> torch.Tensor:
        """
        Args:
            x: Input embeddings [batch, seq_len, d_model]
            is_number_sequence: True면 숫자 시퀀스로 간주 (역순 위치)

        Returns:
            Position embedding [batch, seq_len, d_model]
        """
        batch_size, seq_len, _ = x.shape

        if is_number_sequence:
            # 숫자는 오른쪽부터 (일의자리=0, 십의자리=1, ...)
            positions = torch.arange(seq_len - 1, -1, -1, device=x.device)
        else:
            # 일반 시퀀스는 왼쪽부터
            positions = torch.arange(seq_len, device=x.device)

        positions = positions.clamp(0, self.max_positions - 1)
        pos_emb = self.position_embedding(positions)  # [seq_len, d_model]

        return pos_emb.unsqueeze(0).expand(batch_size, -1, -1)


# ========================
# Transformer with ALiBi
# ========================

class TransformerWithALiBi(nn.Module):
    """Transformer Encoder-Decoder with ALiBi positional encoding"""

    def __init__(
        self,
        in_vocab: int,
        out_vocab: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_alibi: bool = True,
        use_position_embedding: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.use_alibi = use_alibi
        self.use_position_embedding = use_position_embedding

        # 임베딩
        self.embed_in = nn.Embedding(in_vocab, d_model)
        self.embed_out = nn.Embedding(out_vocab, d_model)

        # 연산자 타입 임베딩 (입력에만 적용)
        num_operator_types = len(OPERATOR_TYPES)
        self.operator_type_emb = nn.Embedding(num_operator_types, d_model)

        # 자릿수별 위치 임베딩
        if use_position_embedding:
            self.position_emb = DigitPositionEmbedding(d_model)

        # ALiBi bias (Attention에 추가할 상대 위치 bias)
        if use_alibi:
            self.alibi = ALiBiPositionalBias(nhead)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 출력 projection
        self.out_proj = nn.Linear(d_model, out_vocab)

        self._reset_parameters()

    def _reset_parameters(self):
        """파라미터 초기화"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _create_mask(self, src: torch.Tensor, tgt: torch.Tensor, src_pad_id: int, tgt_pad_id: int):
        """Padding mask 및 causal mask 생성"""
        # Source padding mask: [batch, src_len]
        src_key_padding_mask = (src == src_pad_id)

        # Target padding mask: [batch, tgt_len]
        tgt_key_padding_mask = (tgt == tgt_pad_id)

        # Target causal mask: 미래 토큰 보지 못하도록
        tgt_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_len, device=tgt.device
        )  # [tgt_len, tgt_len]

        return src_key_padding_mask, tgt_key_padding_mask, tgt_mask

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_pad_id: int,
        tgt_pad_id: int,
        src_op_type: torch.Tensor = None,
        return_encoder_output: bool = False,
    ):
        """
        Args:
            src: Source sequence [batch, src_len]
            tgt: Target sequence [batch, tgt_len]
            src_pad_id: Source padding token ID
            tgt_pad_id: Target padding token ID
            src_op_type: Operator type for source [batch, src_len] (optional)
            return_encoder_output: If True, also return encoder output

        Returns:
            logits [batch, tgt_len, out_vocab]
            + optional: encoder_output [batch, src_len, d_model]
        """
        # Masks
        src_key_padding_mask, tgt_key_padding_mask, tgt_mask = self._create_mask(
            src, tgt, src_pad_id, tgt_pad_id
        )

        # Embedding + Position (if enabled)
        src_emb = self.embed_in(src) * math.sqrt(self.d_model)
        tgt_emb = self.embed_out(tgt) * math.sqrt(self.d_model)

        # 연산자 타입 임베딩 추가 (입력에만)
        if src_op_type is not None:
            src_op_emb = self.operator_type_emb(src_op_type)
            src_emb = src_emb + src_op_emb

        if self.use_position_embedding:
            src_emb = src_emb + self.position_emb(src_emb, is_number_sequence=False)
            tgt_emb = tgt_emb + self.position_emb(tgt_emb, is_number_sequence=True)

        # Encoder
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # Decoder
        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        # Output projection
        logits = self.out_proj(out)

        # Build return tuple based on requested outputs
        outputs = [logits]

        # Encoder output (for parenthesis pairing)
        if return_encoder_output:
            outputs.append(memory)

        return tuple(outputs) if len(outputs) > 1 else outputs[0]

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        src_pad_id: int,
        tgt_pad_id: int,
    ) -> torch.Tensor:
        """Greedy decoding"""
        batch_size = src.size(0)

        # Encode
        src_emb = self.embed_in(src) * math.sqrt(self.d_model)
        if self.use_position_embedding:
            src_emb = src_emb + self.position_emb(src_emb, is_number_sequence=False)

        src_key_padding_mask = (src == src_pad_id)
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # Start with BOS
        ys = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=src.device)

        for _ in range(max_len):
            tgt_emb = self.embed_out(ys) * math.sqrt(self.d_model)
            if self.use_position_embedding:
                tgt_emb = tgt_emb + self.position_emb(tgt_emb, is_number_sequence=True)

            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                ys.size(1), device=src.device
            )

            out = self.decoder(
                tgt_emb,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )

            logits = self.out_proj(out[:, -1, :])  # Last token
            next_token = torch.argmax(logits, dim=-1)

            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)

            # Stop if all sequences generated EOS
            if (next_token == eos_id).all():
                break

        # Remove BOS
        return ys[:, 1:]


# ========================
# Batch Processing
# ========================

def _pad(seqs: List[List[int]], pad_id: int) -> torch.Tensor:
    """시퀀스 패딩"""
    L = max(len(s) for s in seqs) if len(seqs) > 0 else 1
    out = torch.full((len(seqs), L), pad_id, dtype=torch.long)

    for i, s in enumerate(seqs):
        if len(s) > 0:
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    return out


def tokenize_batch(batch, input_tokenizer: CharTokenizer, output_tokenizer: CharTokenizer):
    """배치 토크나이징 (연산자 타입 정보 포함)"""
    # Source
    src_ids = [input_tokenizer.encode(s, add_bos_eos=False) for s in batch["input_text"]]

    # 연산자 타입 ID 생성 (입력 텍스트 기반)
    src_op_types = []
    for input_text in batch["input_text"]:
        op_types = [get_operator_type(char) for char in input_text]
        src_op_types.append(op_types)

    # Target input (BOS + target, no EOS)
    tgt_inp_ids = [
        output_tokenizer.encode("", add_bos_eos=True)[:-1] +  # BOS only
        output_tokenizer.encode(batch["target_text"][i], add_bos_eos=False)
        for i in range(len(batch["target_text"]))
    ]

    # Target output (target + EOS)
    tgt_out_ids = [
        output_tokenizer.encode(batch["target_text"][i], add_bos_eos=False) +
        [output_tokenizer.eos_id]
        for i in range(len(batch["target_text"]))
    ]

    src = _pad(src_ids, input_tokenizer.pad_id)
    src_op_type = _pad(src_op_types, OPERATOR_TYPES['special'])  # PAD는 special 타입
    tgt_inp = _pad(tgt_inp_ids, output_tokenizer.pad_id)
    tgt_out = _pad(tgt_out_ids, output_tokenizer.pad_id)

    return {
        "src": src,
        "src_op_type": src_op_type,  # 새로 추가
        "tgt_inp": tgt_inp,
        "tgt_out": tgt_out,
    }
