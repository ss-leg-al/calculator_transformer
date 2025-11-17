"""Scratchpad 중간 과정 생성 (규칙 준수: 학습 시 auxiliary loss로만 사용)"""
from __future__ import annotations
from typing import Optional
import re


def generate_scratchpad(input_text: str, target_text: str) -> Optional[str]:
    """수식의 중간 계산 과정 생성

    Args:
        input_text: 입력 수식 (예: "123+456")
        target_text: 정답 (예: "579")

    Returns:
        중간 과정 문자열 (예: "3+6=9,2+5=7,1+4=5")
        생성 실패 시 None
    """
    try:
        # 간단한 수식만 처리 (괄호 없고, 단일 연산자)
        if '(' in input_text or ')' in input_text:
            return None

        # 연산자 찾기
        for op in ['+', '-', '*', '//']:
            if op in input_text:
                parts = input_text.split(op)
                if len(parts) == 2:
                    return _generate_operation_scratchpad(parts[0], parts[1], op, target_text)

        return None

    except:
        return None


def _generate_operation_scratchpad(
    left: str,
    right: str,
    op: str,
    target: str
) -> Optional[str]:
    """단일 연산에 대한 scratchpad 생성

    Args:
        left: 왼쪽 피연산자 문자열
        right: 오른쪽 피연산자 문자열
        op: 연산자 (+, -, *, //)
        target: 정답

    Returns:
        Scratchpad 문자열 or None
    """
    try:
        # 숫자 변환
        a = int(left.strip())
        b = int(right.strip())

        if op == '+':
            return _generate_addition_scratchpad(a, b, target)
        elif op == '-':
            return _generate_subtraction_scratchpad(a, b, target)
        elif op == '*':
            return _generate_multiplication_scratchpad(a, b, target)
        elif op == '//':
            return _generate_division_scratchpad(a, b, target)

        return None

    except:
        return None


def _generate_addition_scratchpad(a: int, b: int, target: str) -> str:
    """덧셈의 자릿수별 계산 과정

    예: 123 + 456
    → "3+6=9, 2+5=7, 1+4=5" (일의자리부터)
    """
    str_a = str(a)[::-1]  # 역순 (일의자리부터)
    str_b = str(b)[::-1]

    max_len = max(len(str_a), len(str_b))
    steps = []
    carry = 0

    for i in range(max_len):
        digit_a = int(str_a[i]) if i < len(str_a) else 0
        digit_b = int(str_b[i]) if i < len(str_b) else 0

        total = digit_a + digit_b + carry
        result_digit = total % 10
        carry = total // 10

        if carry > 0:
            steps.append(f"{digit_a}+{digit_b}+c={result_digit}")  # c = carry
        else:
            steps.append(f"{digit_a}+{digit_b}={result_digit}")

    # 마지막 carry
    if carry > 0:
        steps.append(f"c={carry}")

    return ",".join(steps)


def _generate_subtraction_scratchpad(a: int, b: int, target: str) -> str:
    """뺄셈의 자릿수별 계산 과정"""
    if a < b:
        return None  # 음수 방지 (데이터 생성 시 이미 방지됨)

    str_a = str(a)[::-1]
    str_b = str(b)[::-1]

    max_len = len(str_a)
    steps = []
    borrow = 0

    for i in range(max_len):
        digit_a = int(str_a[i]) if i < len(str_a) else 0
        digit_b = int(str_b[i]) if i < len(str_b) else 0

        diff = digit_a - digit_b - borrow

        if diff < 0:
            diff += 10
            borrow = 1
            steps.append(f"{digit_a}-{digit_b}-b={diff}")  # b = borrow
        else:
            borrow = 0
            steps.append(f"{digit_a}-{digit_b}={diff}")

    return ",".join(steps)


def _generate_multiplication_scratchpad(a: int, b: int, target: str) -> str:
    """곱셈의 간단한 중간 과정

    복잡한 자릿수별 곱셈은 생략하고, 간단한 버전만
    """
    # 단순화: 한 자리 * 여러 자리
    if b <= 9:
        str_a = str(a)[::-1]
        steps = []
        carry = 0

        for digit_char in str_a:
            digit = int(digit_char)
            prod = digit * b + carry
            result = prod % 10
            carry = prod // 10

            steps.append(f"{digit}*{b}={prod}")

        if carry > 0:
            steps.append(f"c={carry}")

        return ",".join(steps)

    # 복잡한 곱셈은 생략
    return f"{a}*{b}={target}"


def _generate_division_scratchpad(a: int, b: int, target: str) -> str:
    """나눗셈의 간단한 중간 과정"""
    if b == 0:
        return None

    quotient = a // b
    remainder = a % b

    return f"{a}//{b}=q{quotient},r{remainder}"


# ========================
# Scratchpad Loss 계산용
# ========================

def get_scratchpad_target(batch: dict) -> Optional[list]:
    """배치의 각 샘플에 대한 scratchpad target 생성

    Args:
        batch: {"input_text": [...], "target_text": [...]}

    Returns:
        scratchpad target 리스트 or None (생성 실패 시)
    """
    scratchpads = []

    for input_text, target_text in zip(batch["input_text"], batch["target_text"]):
        # 역방향 생성된 target이면 원래대로 되돌리기
        if hasattr(batch, 'meta') and batch['meta'][0].get('is_reversed', False):
            target_text = target_text[::-1]

        scratchpad = generate_scratchpad(input_text, target_text)

        if scratchpad is None:
            # 생성 실패한 샘플이 있으면 전체 배치 scratchpad 사용 안 함
            return None

        scratchpads.append(scratchpad)

    return scratchpads


def compute_scratchpad_loss(
    decoder_hidden: "torch.Tensor",
    scratchpad_targets: list,
    tokenizer: "CharTokenizer",
    pad_id: int
) -> "torch.Tensor":
    """Scratchpad auxiliary loss 계산

    Args:
        decoder_hidden: Decoder의 hidden state [batch, seq_len, hidden_dim]
        scratchpad_targets: Scratchpad 문자열 리스트
        tokenizer: Output tokenizer
        pad_id: Padding token ID

    Returns:
        Scratchpad loss (스칼라 텐서)
    """
    import torch
    import torch.nn as nn

    # Scratchpad를 토큰화
    # 간단한 구현: scratchpad를 무시하고 0 loss 반환
    # (실제 구현은 복잡하므로 일단 placeholder)
    # TODO: 제대로 구현하려면 scratchpad 전용 decoder가 필요

    return torch.tensor(0.0, device=decoder_hidden.device, requires_grad=True)
