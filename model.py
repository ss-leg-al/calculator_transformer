"""제출용 Model 클래스 (BaseModel 상속)"""
from __future__ import annotations
from typing import List

import torch

from do_not_edit.model_template import BaseModel
from transformer_model import (
    TransformerWithALiBi,
    CharTokenizer,
    tokenize_batch,
    INPUT_CHARS,
    OUTPUT_CHARS,
)
from beam_search import BeamSearchDecoder


class Model(BaseModel):
    """InThon Datathon 제출용 Model 클래스

    규칙 준수:
    - BaseModel 상속
    - __init__()는 인자 없이 호출 가능
    - predict(str) -> str 구현
    - 상대 경로만 사용
    - 사전학습 모델 사용 안 함 (랜덤 초기화)
    """

    def __init__(self) -> None:
        """모델 초기화 (체크포인트 로드)"""
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 체크포인트 경로 (상대 경로)
        CKPT_PATH = "best_model.pt"

        # 체크포인트 로드
        checkpoint = torch.load(CKPT_PATH, map_location=self.device)

        # Tokenizer config
        tokenizer_config_dict = checkpoint.get("tokenizer_config")
        if tokenizer_config_dict is None:
            raise ValueError("체크포인트에 'tokenizer_config'가 없습니다.")

        input_chars = tokenizer_config_dict.get("input_chars", INPUT_CHARS)
        output_chars = tokenizer_config_dict.get("output_chars", OUTPUT_CHARS)
        add_special = tokenizer_config_dict.get("add_special", True)
        self.reverse_output = tokenizer_config_dict.get("reverse_output", True)

        # Tokenizers
        self.input_tokenizer = CharTokenizer(
            input_chars if input_chars is not None else INPUT_CHARS,
            add_special=add_special,
            reverse=False,  # 입력은 역순 아님
        )
        self.output_tokenizer = CharTokenizer(
            output_chars if output_chars is not None else OUTPUT_CHARS,
            add_special=add_special,
            reverse=False,  # Dataset에서 이미 역순 처리함
        )

        # Model config
        model_config_dict = checkpoint.get("model_config")
        if model_config_dict is None:
            raise ValueError("체크포인트에 'model_config'가 없습니다.")

        # Transformer 모델 생성 (랜덤 초기화 후 가중치 로드)
        self.model = TransformerWithALiBi(
            in_vocab=self.input_tokenizer.vocab_size,
            out_vocab=self.output_tokenizer.vocab_size,
            **model_config_dict,
        ).to(self.device)

        # 가중치 로드
        model_state = checkpoint.get("model_state", checkpoint)
        self.model.load_state_dict(model_state)
        self.model.eval()

        # ===== 수정: Beam Search 설정 =====
        # 체크포인트에서 로드 또는 기본값 False
        beam_config = checkpoint.get("beam_config", {})
        self.use_beam_search = beam_config.get("use_beam_search", False)  # False로!
        self.beam_size = beam_config.get("beam_size", 5)
        length_penalty = beam_config.get("length_penalty", 0.2)
        
        # Max length (6-7자리 대응)
        self.max_len = checkpoint.get("max_gen_len", 64)  # 64로!
        
        if self.use_beam_search:
            self.beam_decoder = BeamSearchDecoder(
                model=self.model,
                beam_size=self.beam_size,
                length_penalty=length_penalty,
                max_len=self.max_len,
            )
        # ==================================

    def predict(self, input_text: str) -> str:
        """입력 수식 → 계산 결과 예측

        Args:
            input_text: 입력 수식 (예: "123+456", "(12+34)*56")

        Returns:
            계산 결과 문자열 (예: "579")
            실패 시 빈 문자열 ""
        """
        # 입력 검증
        if not isinstance(input_text, str):
            input_text = str(input_text)

        try:
            # Tokenize
            batch = {"input_text": [input_text], "target_text": ["0"]}
            batch_tensors = tokenize_batch(batch, self.input_tokenizer, self.output_tokenizer)
            src = batch_tensors["src"].to(self.device)

            with torch.no_grad():
                # Beam Search or Greedy
                if self.use_beam_search:
                    gens = self.beam_decoder.decode(
                        src=src,
                        bos_id=self.output_tokenizer.bos_id,
                        eos_id=self.output_tokenizer.eos_id,
                        src_pad_id=self.input_tokenizer.pad_id,
                        tgt_pad_id=self.output_tokenizer.pad_id,
                    )
                else:
                    gens = self.model.generate(
                        src=src,
                        max_len=self.max_len,
                        bos_id=self.output_tokenizer.bos_id,
                        eos_id=self.output_tokenizer.eos_id,
                        src_pad_id=self.input_tokenizer.pad_id,
                        tgt_pad_id=self.output_tokenizer.pad_id,
                    )

            # Decode
            pred = self._decode_output(gens[0])

            # ===== 수정: 유효성 검증 개선 =====
            # 빈 문자열 체크
            if not pred:
                return ""
            
            # 양수
            if pred.isdigit():
                return pred
            
            # 음수 (마이너스 + 최소 1자리 숫자)
            if pred.startswith('-') and len(pred) > 1 and pred[1:].isdigit():
                return pred
            
            return ""
            # ==================================

        except Exception as e:
            # 예외 발생 시 빈 문자열 반환
            return ""

    def _decode_output(self, gen_ids: torch.Tensor) -> str:
        """생성된 토큰 ID를 문자열로 변환

        Args:
            gen_ids: Generated token IDs [seq_len]

        Returns:
            Decoded string
        """
        seq_chars: List[str] = []

        for t in gen_ids.tolist():
            idx = int(t)

            # EOS 만나면 중단
            if idx == self.output_tokenizer.eos_id:
                break

            # 토큰 → 문자 변환
            if idx in self.output_tokenizer.itos:
                ch = self.output_tokenizer.itos[idx]
                # 숫자만 추출
                if ch.isdigit():
                    seq_chars.append(ch)

        pred = "".join(seq_chars)

        # 역방향 생성인 경우 다시 뒤집기 (Dataset에서 역순 → 정순으로 복원)
        if self.reverse_output:
            pred = pred[::-1]

        return pred