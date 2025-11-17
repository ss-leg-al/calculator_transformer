from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class TokenizerConfig:
    """토크나이저 관련 설정"""
    input_chars: Optional[list] = None
    output_chars: Optional[list] = None
    add_special: bool = True
    reverse_output: bool = True  # 역방향 생성 활성화


@dataclass
class ModelConfig:
    """Transformer 모델 아키텍처 설정"""
    d_model: int = 512  # Hidden dimension (GRU 256 → Transformer 512)
    nhead: int = 8  # Multi-head attention heads
    num_encoder_layers: int = 6  # Encoder layers
    num_decoder_layers: int = 6  # Decoder layers
    dim_feedforward: int = 2048  # FFN hidden dimension
    dropout: float = 0.1
    use_alibi: bool = True  # ALiBi positional encoding 사용
    use_position_embedding: bool = True  # 자릿수별 위치 임베딩


@dataclass
class TrainConfig:
    """학습 관련 설정"""
    # 기본 학습 설정
    max_train_steps: Optional[int] = None
    lr: float = 1e-4  # Transformer는 낮은 lr 선호
    num_epochs: int = 10  # 테스트: 10 epoch만 학습
    batch_size: int = 128

    # 검증 관련
    valid_every: int = 500
    max_gen_len: int = 32  # 6자리 결과를 위해 넉넉하게
    show_valid_samples: int = 5

    # 체크포인트
    save_best_path: Optional[str] = "best_model.pt"

    # 커리큘럼 학습 설정
    use_curriculum: bool = True
    curriculum_stages: list = None  # [(epoch_start, min_digits, max_digits), ...]

    # Multi-task learning
    use_paren_pairing: bool = True  # 괄호 페어링 auxiliary loss (추천: True)
    use_scratchpad: bool = False  # Scratchpad auxiliary loss (복잡도 높음, 일단 False)
    paren_weight: float = 0.2  # 괄호 페어링 loss 가중치
    scratchpad_weight: float = 0.3  # Scratchpad loss 가중치

    # 데이터 증강
    use_augmentation: bool = True  # 교환법칙 적용
    balance_carry: bool = True  # 자리올림 케이스 균형
    use_strategic_data: bool = True  # 전략적 데이터셋 사용 (권장!)

    # Learning rate scheduling
    use_lr_scheduler: bool = True
    warmup_steps: int = 4000

    def __post_init__(self):
        """커리큘럼 기본 설정"""
        if self.curriculum_stages is None and self.use_curriculum:
            # 5 stages: 점진적으로 자릿수 증가
            total_epochs = self.num_epochs
            self.curriculum_stages = [
                (0, 1, 1),                              # Stage 1: 1자리 (epoch 0-11)
                (total_epochs // 5, 1, 2),              # Stage 2: 1-2자리 (epoch 12-23)
                (2 * total_epochs // 5, 1, 3),          # Stage 3: 1-3자리 (epoch 24-35)
                (3 * total_epochs // 5, 1, 4),          # Stage 4: 1-4자리 (epoch 36-47)
                (4 * total_epochs // 5, 1, 5),          # Stage 5: 1-5자리 (epoch 48-59)
            ]


@dataclass
class BeamSearchConfig:
    """Beam Search 디코딩 설정"""
    beam_size: int = 5
    length_penalty: float = 0.6  # Length normalization alpha
    max_len: int = 32
