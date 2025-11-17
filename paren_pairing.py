"""괄호 페어링 보조 손실 함수"""
from __future__ import annotations
from typing import List, Optional, Tuple
import torch


def generate_paren_pairing_target(input_texts: List[str]) -> Optional[torch.Tensor]:
    """괄호 페어링 타겟 생성

    Args:
        input_texts: 입력 수식 리스트

    Returns:
        괄호 페어링 행렬 [batch, max_len, max_len]
        pairing[b, i, j] = 1 if i번째 '('와 j번째 ')'가 매칭
        괄호가 없으면 None 반환
    """
    batch_pairings = []
    max_len = max(len(text) for text in input_texts)
    has_parens = False

    for text in input_texts:
        pairing = torch.zeros(max_len, max_len)

        # 괄호 스택으로 페어링 찾기
        stack = []  # (index, char) 저장

        for i, char in enumerate(text):
            if char == '(':
                stack.append(i)
                has_parens = True
            elif char == ')':
                if stack:
                    open_idx = stack.pop()
                    # open_idx번째 '('와 i번째 ')'가 매칭
                    pairing[open_idx, i] = 1.0

        batch_pairings.append(pairing)

    if not has_parens:
        return None

    # [batch, max_len, max_len]
    return torch.stack(batch_pairings)


def compute_paren_pairing_loss(
    encoder_output: torch.Tensor,
    pairing_target: torch.Tensor,
    input_texts: List[str],
) -> torch.Tensor:
    """괄호 페어링 loss 계산

    Args:
        encoder_output: Encoder 출력 [batch, src_len, d_model]
        pairing_target: 페어링 타겟 [batch, max_len, max_len]
        input_texts: 입력 텍스트 (괄호 위치 확인용)

    Returns:
        BCELoss
    """
    batch_size, src_len, d_model = encoder_output.shape

    # 괄호 페어링 예측: (i, j) 위치의 유사도
    # [batch, src_len, src_len]
    similarity = torch.bmm(encoder_output, encoder_output.transpose(1, 2))
    similarity = torch.sigmoid(similarity / (d_model ** 0.5))

    # 타겟과 크기 맞추기
    max_len = pairing_target.size(1)
    if src_len < max_len:
        # Pad similarity
        pad_size = max_len - src_len
        similarity = torch.nn.functional.pad(
            similarity, (0, pad_size, 0, pad_size), value=0.0
        )
    elif src_len > max_len:
        # Crop similarity
        similarity = similarity[:, :max_len, :max_len]

    # Binary Cross Entropy Loss (괄호 위치에만 적용)
    loss_mask = torch.zeros_like(pairing_target)
    for b, text in enumerate(input_texts):
        for i, char in enumerate(text):
            if i >= max_len:
                break
            if char in '()':
                # 괄호 위치만 loss 계산
                loss_mask[b, i, :] = 1.0

    # BCE Loss
    bce_loss = torch.nn.functional.binary_cross_entropy(
        similarity,
        pairing_target,
        weight=loss_mask,
        reduction='sum'
    )

    # Normalize by number of parentheses
    num_parens = loss_mask.sum()
    if num_parens > 0:
        bce_loss = bce_loss / num_parens

    return bce_loss
