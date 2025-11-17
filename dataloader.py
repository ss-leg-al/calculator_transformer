"""데이터 생성 및 DataLoader (역방향 생성 + 데이터 증강 + 커리큘럼)"""
from __future__ import annotations
from typing import Dict, Any, Tuple, List
import random
from functools import partial
from torch.utils.data import DataLoader, Dataset

from do_not_edit.dataloader_validator import collate_fn_with_validation


def _rand_int(rng: random.Random, num_digits: Tuple[int, int], bias: str = 'none') -> int:
    """랜덤 정수 생성 (선행 0 없음)
    
    Args:
        rng: Random number generator
        num_digits: (min, max) 자릿수 범위
        bias: 'none', 'long' (긴 숫자 위주), 'short' (짧은 숫자 위주)
    """
    lo, hi = num_digits
    
    # Bias 적용
    if bias == 'long':
        # 70% 확률로 최대 자릿수 근처
        if rng.random() < 0.7:
            n = max(lo, hi - rng.randint(0, 1))
        else:
            n = rng.randint(lo, hi)
    elif bias == 'short':
        # 70% 확률로 최소 자릿수 근처
        if rng.random() < 0.7:
            n = min(hi, lo + rng.randint(0, 1))
        else:
            n = rng.randint(lo, hi)
    else:
        n = rng.randint(lo, hi)
    
    # 숫자 생성
    if n == 1:
        return rng.randint(0, 9)
    first = rng.randint(1, 9)
    rest = [rng.randint(0, 9) for _ in range(n - 1)]
    return int(str(first) + "".join(str(x) for x in rest))


def _gen_expr(
    rng: random.Random,
    depth: int,
    num_digits: Tuple[int, int],
    balance_carry: bool = False,
    force_complex: bool = False,
) -> Tuple[str, int]:
    """재귀적 수식 생성 (연산자 우선순위 반영)

    Args:
        rng: Random number generator
        depth: 재귀 깊이
        num_digits: (min, max) 자릿수 범위
        balance_carry: True면 50% 확률로 자리올림 발생하도록
        force_complex: True면 복잡한 수식 비율 높임
    """

    def number() -> Tuple[str, int]:
        v = _rand_int(rng, num_digits)
        return str(v), v

    def factor(d: int) -> Tuple[str, int]:
        if d == 0 or rng.random() < 0.7:
            return number()
        e, v = expr(d - 1)
        return f"({e})", v

    def term(d: int) -> Tuple[str, int]:
        if d == 0 or rng.random() < 0.5:
            return factor(d)

        op = rng.choice(["*", "//"])
        le, lv = term(rng.randint(0, d - 1))
        re, rv = factor(rng.randint(0, d - 1))

        # 0으로 나누기 방지
        if op == "//" and rv == 0:
            rv = rng.randint(1, 9)
            re = str(rv)

        v = lv // rv if op == "//" else lv * rv
        return f"{le}{op}{re}", v

    def expr(d: int) -> Tuple[str, int]:
        # 복잡도 조절
        simplify_prob = 0.3 if force_complex else 0.5
        
        if d == 0 or rng.random() < simplify_prob:
            return term(d)

        op = rng.choice(["+", "-"])
        le, lv = expr(rng.randint(0, d - 1))
        re, rv = term(rng.randint(0, d - 1))

        # ===== 개선: 자리올림 균형 맞추기 =====
        if balance_carry and op == "+":
            # 현재 자리올림 여부
            has_carry = (lv % 10) + (rv % 10) >= 10
            target_carry = rng.random() < 0.5
            
            # 단순 숫자일 때만 조정 (재귀 결과 제외)
            if target_carry != has_carry and re.isdigit():
                if target_carry:
                    # 자리올림 강제
                    need = 10 - (lv % 10)
                    new_last_digit = need if need <= 9 else 9
                    rv = (rv // 10) * 10 + new_last_digit
                else:
                    # 자리올림 제거
                    max_last_digit = 9 - (lv % 10)
                    if max_last_digit >= 0:
                        new_last_digit = rng.randint(0, max_last_digit)
                        rv = (rv // 10) * 10 + new_last_digit
                
                re = str(rv)
        # =========================================

        # 음수 방지
        if op == "-" and lv < rv:
            lv, rv = rv, lv
            le, re = re, le

        v = lv + rv if op == "+" else lv - rv
        return f"{le}{op}{re}", v

    return expr(depth)


class ArithmeticDataset(Dataset):
    """사칙연산 수식 생성 Dataset (데이터 증강 지원)"""

    def __init__(
        self,
        num_samples: int,
        max_depth: int = 3,
        num_digits: Tuple[int, int] = (1, 5),
        seed: int = 42,
        mode: str = "train",
        use_augmentation: bool = True,
        balance_carry: bool = True,
        reverse_output: bool = True,
        ood_ratio: float = 0.0,  # OOD 샘플 비율 추가
    ):
        """
        Args:
            num_samples: 생성할 샘플 수
            max_depth: 수식 최대 깊이
            num_digits: (min, max) 자릿수 범위
            seed: 랜덤 시드
            mode: "train" or "val"
            use_augmentation: 교환법칙 적용 여부
            balance_carry: 자리올림 케이스 균형
            reverse_output: 출력을 역순으로 (역방향 생성)
            ood_ratio: OOD 샘플 비율 (0.0-1.0)
        """
        self.num_samples = num_samples
        self.max_depth = max_depth
        self.num_digits = num_digits
        self.seed = seed
        self.mode = mode
        self.use_augmentation = use_augmentation
        self.balance_carry = balance_carry
        self.reverse_output = reverse_output
        self.ood_ratio = ood_ratio

    def __len__(self) -> int:
        # 증강 사용 시 2배 (원본 + 교환법칙 적용)
        if self.use_augmentation and self.mode == "train":
            return self.num_samples * 2
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # 증강 여부 판단
        is_augmented = False
        if self.use_augmentation and self.mode == "train" and idx >= self.num_samples:
            is_augmented = True
            idx = idx - self.num_samples

        rng = random.Random(self.seed + idx)
        
        # ===== OOD 샘플 생성 =====
        is_ood = False
        if self.mode == "train" and self.ood_ratio > 0 and rng.random() < self.ood_ratio:
            is_ood = True
            expr, val = self._generate_ood_sample(rng)
        else:
            depth = rng.randint(0, self.max_depth)
            expr, val = _gen_expr(rng, depth, self.num_digits, self.balance_carry)
        # ==========================

        # 데이터 증강: 교환법칙 적용
        if is_augmented:
            expr = self._apply_commutative(expr, rng)

        # 역방향 생성: target을 역순으로
        target_text = str(val)
        if self.reverse_output:
            target_text = target_text[::-1]

        return {
            "input_text": expr,
            "target_text": target_text,
            "meta": {
                "depth": depth if not is_ood else 0,
                "original_value": val,
                "is_augmented": is_augmented,
                "is_reversed": self.reverse_output,
                "is_ood": is_ood,
            }
        }

    def _generate_ood_sample(self, rng: random.Random) -> Tuple[str, int]:
        """Progressive OOD 샘플 생성"""
        # 80%: +1 자리, 15%: +2 자리, 5%: +3 자리
        prob = rng.random()
        if prob < 0.8:
            extra = 1
        elif prob < 0.95:
            extra = 2
        else:
            extra = 3
        
        max_digit = self.num_digits[1]
        ood_digits = (max_digit, max_digit + extra)
        
        # 간단한 연산만 (복잡도 낮게)
        a = _rand_int(rng, ood_digits)
        b = _rand_int(rng, ood_digits)
        op = rng.choice(['+', '-', '*'])
        
        if op == '+':
            result = a + b
        elif op == '-':
            if a < b:
                a, b = b, a
            result = a - b
        else:  # '*'
            result = a * b
        
        expr = f"{a}{op}{b}"
        return expr, result

    def _apply_commutative(self, expr: str, rng: random.Random) -> str:
        """교환법칙 적용 (a+b → b+a, a*b → b*a)"""
        # 간단한 구현: 최상위 연산자만 교환
        for op in ['+', '*']:
            if op in expr and '(' not in expr:  # 단순 수식만
                parts = expr.split(op)
                if len(parts) == 2:
                    # 50% 확률로 교환
                    if rng.random() < 0.5:
                        return f"{parts[1]}{op}{parts[0]}"
        return expr


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: bool = False,
    mode: str = "train",
) -> DataLoader:
    """DataLoader 생성 (mode="train"일 때 자동 검증)"""
    is_training = (getattr(dataset, "mode", mode) == "train")
    collate_fn = partial(collate_fn_with_validation, is_training=is_training) if is_training else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        shuffle=is_training,  # 학습 시에만 셔플
    )


def create_curriculum_dataloader(
    num_samples: int,
    current_epoch: int,
    curriculum_stages: List[Tuple[int, int, int]],
    batch_size: int = 128,
    max_depth: int = 3,
    seed: int = 42,
    use_augmentation: bool = True,
    balance_carry: bool = True,
    reverse_output: bool = True,
    use_strategic: bool = False,  # 전략적 데이터셋 사용 여부
) -> DataLoader:
    """커리큘럼 학습용 DataLoader 생성

    Args:
        num_samples: 생성할 샘플 수
        current_epoch: 현재 epoch
        curriculum_stages: [(epoch_start, min_digits, max_digits), ...]
        use_strategic: True면 StrategicArithmeticDataset 사용
        기타: 데이터셋 설정

    Returns:
        현재 epoch에 맞는 난이도의 DataLoader
    """
    # 현재 epoch에 맞는 stage 찾기
    num_digits = (1, 5)  # 기본값
    stage_idx = 0
    for i, (epoch_start, min_d, max_d) in enumerate(reversed(curriculum_stages)):
        if current_epoch >= epoch_start:
            num_digits = (min_d, max_d)
            stage_idx = len(curriculum_stages) - 1 - i
            break

    # ===== Stage별 OOD 비율 조정 =====
    # 초반: 0%, 중반: 5%, 후반: 10-15%
    total_stages = len(curriculum_stages)
    if stage_idx < total_stages // 2:
        ood_ratio = 0.0
    elif stage_idx < total_stages * 3 // 4:
        ood_ratio = 0.05
    else:
        ood_ratio = 0.15
    # ==================================

    # 전략적 데이터셋 또는 기본 데이터셋 선택
    if use_strategic:
        dataset = StrategicArithmeticDataset(
            num_samples=num_samples,
            max_depth=max_depth,
            num_digits=num_digits,
            seed=seed + current_epoch,
            mode="train",
            reverse_output=reverse_output,
            stage_idx=stage_idx,  # Stage 정보 전달
        )
    else:
        dataset = ArithmeticDataset(
            num_samples=num_samples,
            max_depth=max_depth,
            num_digits=num_digits,
            seed=seed + current_epoch,  # epoch마다 다른 데이터
            mode="train",
            use_augmentation=use_augmentation,
            balance_carry=balance_carry,
            reverse_output=reverse_output,
            ood_ratio=ood_ratio,
        )

    return get_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=True,
        mode="train",
    )


# ========================
# 전략적 데이터 생성 함수들
# ========================

def generate_carry_focused_sample(rng: random.Random, num_digits: Tuple[int, int]) -> Tuple[str, str]:
    """자리올림에 집중한 샘플 생성

    예: 99+1, 199+1, 999+1, 9999+1, 99999+1
    """
    min_d, max_d = num_digits
    n_digits = rng.randint(min_d, max_d)

    # 전략 선택
    strategy = rng.choice(['nines_plus_one', 'tens_minus_one', 'carry_chain'])

    if strategy == 'nines_plus_one':
        # 99...9 + 1
        a = int('9' * n_digits)
        b = 1
        op = '+'
    elif strategy == 'tens_minus_one':
        # 100...0 - 1
        if n_digits < max_d:  # 자릿수 제한 고려
            a = 10 ** n_digits
            b = 1
            op = '-'
        else:
            # fallback
            a = int('9' * n_digits)
            b = 1
            op = '+'
    else:  # carry_chain
        # 연속 자리올림: 예) 199+1, 1999+1
        if n_digits >= 2:
            a = int('1' + '9' * (n_digits - 1))
            b = 1
            op = '+'
        else:
            a = 9
            b = 1
            op = '+'

    # 계산
    if op == '+':
        result = a + b
    else:
        result = a - b

    expr = f"{a}{op}{b}"
    return expr, str(result)


def generate_consistency_pair(rng: random.Random, num_digits: Tuple[int, int]) -> List[Tuple[str, str]]:
    """Expression Consistency를 위한 쌍 생성

    Returns: [(A+B, result), (B+A, result)] 또는 [(A*B, result), (B*A, result)]
    """
    a = _rand_int(rng, num_digits)
    b = _rand_int(rng, num_digits)

    # 교환 가능한 연산자만
    op = rng.choice(['+', '*'])

    if op == '+':
        result = a + b
    else:
        result = a * b

    # 두 가지 순서
    expr1 = f"{a}{op}{b}"
    expr2 = f"{b}{op}{a}"

    return [(expr1, str(result)), (expr2, str(result))]


def generate_law_preservation_triplet(rng: random.Random, num_digits: Tuple[int, int]) -> List[Tuple[str, str]]:
    """Law Preservation을 위한 triplet 생성

    Returns: [((A+B)+C, result), (A+(B+C), result), (A+B+C, result)]
    """
    a = _rand_int(rng, num_digits)
    b = _rand_int(rng, num_digits)
    c = _rand_int(rng, num_digits)

    # 결합법칙 가능한 연산자
    op = rng.choice(['+', '*'])

    if op == '+':
        result = a + b + c
    else:
        result = a * b * c

    # 세 가지 그룹핑
    expr1 = f"({a}{op}{b}){op}{c}"
    expr2 = f"{a}{op}({b}{op}{c})"
    expr3 = f"{a}{op}{b}{op}{c}"

    return [(expr1, str(result)), (expr2, str(result)), (expr3, str(result))]


def generate_relational_pair(rng: random.Random, num_digits: Tuple[int, int]) -> List[Tuple[str, str]]:
    """Relational Consistency를 위한 쌍 생성
    
    Returns: [(A+B, result1), (A+B+1, result1+1)]
    """
    a = _rand_int(rng, num_digits)
    b = _rand_int(rng, num_digits)
    
    result1 = a + b
    result2 = a + b + 1
    
    expr1 = f"{a}+{b}"
    expr2 = f"{a}+{b}+1"
    
    return [(expr1, str(result1)), (expr2, str(result2))]


def generate_edge_case(rng: random.Random, num_digits: Tuple[int, int]) -> Tuple[str, str]:
    """엣지 케이스 생성"""
    cases = [
        ('zero_addition', lambda: ('0+0', '0')),
        ('zero_multiplication', lambda: (f'{_rand_int(rng, num_digits)}*0', '0')),
        ('one_multiplication', lambda: (f'{(n := _rand_int(rng, num_digits))}*1', str(n))),
        ('self_subtraction', lambda: (f'{(n := _rand_int(rng, num_digits))}-{n}', '0')),
        ('small_times_large', lambda: (f'{rng.randint(2, 9)}*{_rand_int(rng, num_digits)}', 
                                       str(rng.randint(2, 9) * _rand_int(rng, num_digits)))),
    ]

    case_type, generator = rng.choice(cases)
    
    try:
        return generator()
    except:
        # Fallback
        return ('0+0', '0')


# ========================
# 전략적 데이터셋
# ========================

class StrategicArithmeticDataset(Dataset):
    """전략적으로 균형잡힌 산술 데이터셋

    구성:
    - 50%: 기본 랜덤 생성
    - 20%: 자리올림 집중
    - 10%: Consistency 쌍 (모두 사용)
    - 10%: Law Preservation triplet (모두 사용)
    - 5%: Relational Consistency 쌍
    - 5%: Edge cases
    """

    def __init__(
        self,
        num_samples: int,
        max_depth: int = 3,
        num_digits: Tuple[int, int] = (1, 5),
        seed: int = 42,
        mode: str = "train",
        reverse_output: bool = True,
        stage_idx: int = 0,  # Curriculum stage
    ):
        self.num_samples = num_samples
        self.max_depth = max_depth
        self.num_digits = num_digits
        self.seed = seed
        self.mode = mode
        self.reverse_output = reverse_output
        self.stage_idx = stage_idx

        # 각 카테고리 샘플 수
        self.n_random = int(num_samples * 0.40)
        self.n_carry = int(num_samples * 0.20)
        self.n_consistency = int(num_samples * 0.15)
        self.n_law = int(num_samples * 0.15)
        self.n_relational = int(num_samples * 0.05)
        self.n_edge = int(num_samples * 0.05)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = random.Random(self.seed + idx)

        # Stage별 복잡도 조정
        force_complex = self.stage_idx >= 3  # 후반 stage에서 복잡한 수식

        # 카테고리 결정
        if idx < self.n_random:
            # 기본 랜덤 생성
            depth = rng.randint(0, self.max_depth)
            expr, val = _gen_expr(rng, depth, self.num_digits, 
                                 balance_carry=False, force_complex=force_complex)

        elif idx < self.n_random + self.n_carry:
            # 자리올림 집중
            expr, val_str = generate_carry_focused_sample(rng, self.num_digits)
            val = int(val_str)

        elif idx < self.n_random + self.n_carry + self.n_consistency:
            # Consistency 쌍 - 둘 다 사용!
            pairs = generate_consistency_pair(rng, self.num_digits)
            pair_idx = (idx - self.n_random - self.n_carry) % 2
            expr, val_str = pairs[pair_idx]
            val = int(val_str)

        elif idx < self.n_random + self.n_carry + self.n_consistency + self.n_law:
            # Law Preservation triplet - 3개 모두 순환!
            triplets = generate_law_preservation_triplet(rng, self.num_digits)
            triplet_idx = (idx - self.n_random - self.n_carry - self.n_consistency) % 3
            expr, val_str = triplets[triplet_idx]
            val = int(val_str)

        elif idx < self.n_random + self.n_carry + self.n_consistency + self.n_law + self.n_relational:
            # Relational Consistency 쌍
            pairs = generate_relational_pair(rng, self.num_digits)
            pair_idx = (idx - self.n_random - self.n_carry - self.n_consistency - self.n_law) % 2
            expr, val_str = pairs[pair_idx]
            val = int(val_str)

        else:
            # Edge cases
            expr, val_str = generate_edge_case(rng, self.num_digits)
            val = int(val_str)

        # 역방향 생성
        target_text = str(val)
        if self.reverse_output:
            target_text = target_text[::-1]

        return {
            "input_text": expr,
            "target_text": target_text,
            "meta": {
                "original_value": val,
                "is_reversed": self.reverse_output,
                "stage": self.stage_idx,
            }
        }