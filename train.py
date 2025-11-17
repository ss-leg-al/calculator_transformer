"""훈련 스크립트 (Multi-task loss + 커리큘럼 학습)"""
from __future__ import annotations
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import TrainConfig, ModelConfig, TokenizerConfig
from dataloader import ArithmeticDataset, get_dataloader, create_curriculum_dataloader
from transformer_model import (
    TransformerWithALiBi,
    CharTokenizer,
    tokenize_batch,
    INPUT_CHARS,
    OUTPUT_CHARS,
)
from do_not_edit.metric import compute_metrics
from scratchpad import get_scratchpad_target, compute_scratchpad_loss
from paren_pairing import generate_paren_pairing_target, compute_paren_pairing_loss


# ========================
# Multi-task Loss
# ========================

class MultiTaskLoss(nn.Module):
    """Multi-task loss: Main + Parenthesis pairing"""

    def __init__(
        self,
        pad_id: int,
        use_scratchpad: bool = True,
        use_paren_pairing: bool = True,
        scratchpad_weight: float = 0.3,
        paren_weight: float = 0.2,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.use_scratchpad = use_scratchpad
        self.use_paren_pairing = use_paren_pairing
        self.scratchpad_weight = scratchpad_weight
        self.paren_weight = paren_weight

        self.main_loss = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        encoder_output: torch.Tensor = None,
        paren_pairing_target: torch.Tensor = None,
        input_texts: List[str] = None,
        batch: dict = None,
        output_tokenizer = None,
    ):
        """
        Args:
            logits: Model output [batch, seq_len, vocab]
            target: Ground truth [batch, seq_len]
            encoder_output: Encoder output [batch, src_len, d_model] (optional)
            paren_pairing_target: Pairing target [batch, max_len, max_len] (optional)
            input_texts: Input text list (optional)

        Returns:
            (total_loss, loss_dict) tuple
        """
        # Main loss
        main_loss = self.main_loss(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1)
        )

        total_loss = main_loss
        loss_dict = {'main_loss': main_loss.item()}

        # Parenthesis pairing loss
        if (self.use_paren_pairing and encoder_output is not None and
            paren_pairing_target is not None and input_texts is not None):
            paren_loss_val = compute_paren_pairing_loss(
                encoder_output, paren_pairing_target, input_texts
            )
            total_loss = total_loss + self.paren_weight * paren_loss_val
            loss_dict['paren_loss'] = paren_loss_val.item()

        # Scratchpad loss
        if (self.use_scratchpad and batch is not None and
            output_tokenizer is not None and encoder_output is not None):
            scratchpad_targets = get_scratchpad_target(batch)
            if scratchpad_targets is not None:
                scratchpad_loss_val = compute_scratchpad_loss(
                    encoder_output, scratchpad_targets, output_tokenizer, self.pad_id
                )
                total_loss = total_loss + self.scratchpad_weight * scratchpad_loss_val
                loss_dict['scratchpad_loss'] = scratchpad_loss_val.item()

        loss_dict['total_loss'] = total_loss.item()
        return total_loss, loss_dict


# ========================
# Training Loop
# ========================

def train_loop(
    model: nn.Module,
    input_tokenizer: CharTokenizer,
    output_tokenizer: CharTokenizer,
    device: torch.device,
    train_config: TrainConfig,
    model_config: ModelConfig,
    tokenizer_config: TokenizerConfig,
):
    """훈련 루프 (커리큘럼 학습 + Multi-task)"""

    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.lr)

    # Learning rate scheduler (warmup + decay)
    if train_config.use_lr_scheduler:
        def lr_lambda(step):
            # Warmup
            if step < train_config.warmup_steps:
                return step / train_config.warmup_steps
            # Cosine decay
            progress = (step - train_config.warmup_steps) / (
                train_config.num_epochs * 1000 - train_config.warmup_steps
            )
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    # Loss function
    loss_fn = MultiTaskLoss(
        pad_id=output_tokenizer.pad_id,
        use_scratchpad=train_config.use_scratchpad,
        use_paren_pairing=train_config.use_paren_pairing,
        scratchpad_weight=train_config.scratchpad_weight,
        paren_weight=train_config.paren_weight,
    )

    # Training
    step = 0
    best_em = float("-inf")
    model.train()

    pbar = tqdm(
        total=train_config.max_train_steps if train_config.max_train_steps else None,
        desc="train",
        unit="step",
        ncols=120,
        dynamic_ncols=True,
    )

    for epoch in range(train_config.num_epochs):
        if train_config.max_train_steps and step >= train_config.max_train_steps:
            break

        pbar.write(f"\n=== Epoch {epoch + 1}/{train_config.num_epochs} ===")

        # 커리큘럼 학습: epoch에 따라 난이도 조정
        if train_config.use_curriculum:
            # 현재 stage 출력
            num_digits = (1, 5)
            for epoch_start, min_d, max_d in reversed(train_config.curriculum_stages):
                if epoch >= epoch_start:
                    num_digits = (min_d, max_d)
                    break

            pbar.write(f"Curriculum Stage: {num_digits[0]}-{num_digits[1]} digits")

            # Validation dataset (커리큘럼 stage에 맞춰 생성)
            val_dataset = ArithmeticDataset(
                num_samples=256,
                max_depth=4,
                num_digits=(1,5),  
                seed=999,
                mode="val",
                use_augmentation=False,
                balance_carry=True,
                reverse_output=tokenizer_config.reverse_output,
            )
            val_dataloader = get_dataloader(val_dataset, batch_size=128, mode="val")

            train_dataloader = create_curriculum_dataloader(
                num_samples=200_000,  # Epoch당 학습 데이터 수
                current_epoch=epoch,
                curriculum_stages=train_config.curriculum_stages,
                batch_size=train_config.batch_size,
                max_depth=3,
                seed=42,
                use_augmentation=train_config.use_augmentation,
                balance_carry=train_config.balance_carry,
                reverse_output=tokenizer_config.reverse_output,
                use_strategic=train_config.use_strategic_data,  # 전략적 데이터셋
            )
        else:
            # 커리큘럼 없이: 고정된 난이도
            train_dataset = ArithmeticDataset(
                num_samples=200_000,
                max_depth=3,
                num_digits=(1, 5),
                seed=42 + epoch,
                mode="train",
                use_augmentation=train_config.use_augmentation,
                balance_carry=train_config.balance_carry,
                reverse_output=tokenizer_config.reverse_output,
            )
            train_dataloader = get_dataloader(
                train_dataset,
                batch_size=train_config.batch_size,
                mode="train"
            )

        # Epoch 내 training
        for batch in train_dataloader:
            if train_config.max_train_steps and step >= train_config.max_train_steps:
                break

            # Tokenize
            batch_tensors = tokenize_batch(batch, input_tokenizer, output_tokenizer)
            src = batch_tensors["src"].to(device)
            src_op_type = batch_tensors["src_op_type"].to(device)
            tgt_inp = batch_tensors["tgt_inp"].to(device)
            tgt_out = batch_tensors["tgt_out"].to(device)

            # Compute parenthesis pairing targets
            paren_pairing_target = None
            if train_config.use_paren_pairing:
                paren_pairing_target = generate_paren_pairing_target(batch["input_text"])
                if paren_pairing_target is not None:
                    paren_pairing_target = paren_pairing_target.to(device)

            # Forward
            if train_config.use_paren_pairing:
                logits, encoder_output = model(
                    src,
                    tgt_inp,
                    input_tokenizer.pad_id,
                    output_tokenizer.pad_id,
                    src_op_type=src_op_type,
                    return_encoder_output=True,
                )
            else:
                logits = model(
                    src,
                    tgt_inp,
                    input_tokenizer.pad_id,
                    output_tokenizer.pad_id,
                    src_op_type=src_op_type,
                )
                encoder_output = None

            # Loss
            loss, loss_dict = loss_fn(
                logits,
                tgt_out,
                encoder_output=encoder_output,
                paren_pairing_target=paren_pairing_target,
                input_texts=batch["input_text"],
                batch=batch,
                output_tokenizer=output_tokenizer,
            )

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            if scheduler:
                scheduler.step()

            step += 1
            pbar.update(1)

            # Validation
            if step % train_config.valid_every == 0:
                model.eval()
                with torch.no_grad():
                    preds_all: List[str] = []
                    targets_all: List[str] = []
                    inputs_all: List[str] = []

                    for val_batch in val_dataloader:
                        val_bt = tokenize_batch(val_batch, input_tokenizer, output_tokenizer)
                        val_src = val_bt["src"].to(device)

                        gen_ids = model.generate(
                            val_src,
                            train_config.max_gen_len,
                            output_tokenizer.bos_id,
                            output_tokenizer.eos_id,
                            input_tokenizer.pad_id,
                            output_tokenizer.pad_id,
                        )

                        # Decode
                        for i in range(gen_ids.size(0)):
                            seq_chars: List[str] = []
                            for t in gen_ids[i].tolist():
                                idx = int(t)
                                if idx == output_tokenizer.eos_id:
                                    break
                                if idx in output_tokenizer.itos:
                                    ch = output_tokenizer.itos[idx]
                                    if ch.isdigit():
                                        seq_chars.append(ch)

                            pred_str = "".join(seq_chars)
                            # EM 계산용: 역순 그대로 (타겟도 역순이므로)
                            preds_all.append(pred_str)

                        targets_all.extend(val_batch["target_text"])
                        inputs_all.extend(val_batch["input_text"])

                    # Metrics (역순끼리 비교)
                    metrics = compute_metrics(preds_all, targets_all)

                    pbar.write(
                        f"[Valid {step}] EM={metrics['EM']:.3f} TES={metrics['TES']:.3f} | "
                        f"Loss={loss_dict['total_loss']:.4f}"
                    )
                    pbar.set_postfix(EM=f"{metrics['EM']:.3f}", TES=f"{metrics['TES']:.3f}")
                    pbar.refresh()

                

                    # Save best
                    if train_config.save_best_path:
                        current_em = float(metrics.get("EM", -1.0))
                        if current_em > best_em:
                            best_em = current_em
                            checkpoint = {
                                "model_state": model.state_dict(),
                                "optim_state": optimizer.state_dict(),
                                "step": step,
                                "train_config": train_config.__dict__,
                                "model_config": model_config.__dict__,
                                "tokenizer_config": tokenizer_config.__dict__,
                            }
                            torch.save(checkpoint, train_config.save_best_path)
                            pbar.write(
                                f"✅ New best EM={best_em:.3f} at step {step} | "
                                f"Saved to {train_config.save_best_path}"
                            )

                    # Show samples
                    n_show = min(train_config.show_valid_samples, len(preds_all))
                    pbar.write("Sample validation outputs:")
                    for i in range(n_show):
                        input_str = inputs_all[i]
                        tgt = targets_all[i]
                        pred = preds_all[i]
                        # 정순 변환 (사람이 읽기 쉽게) - Dataset에서 이미 역순 처리됨
                        pred_decoded = pred[::-1] if tokenizer_config.reverse_output else pred
                        tgt_decoded = tgt[::-1] if tokenizer_config.reverse_output else tgt
                        ok = "✅" if pred == tgt else "❌"
                        pbar.write(f"  [{i}] {ok} | {input_str} → {tgt_decoded} (pred: {pred_decoded}, raw: {pred})")

                model.train()

        # Epoch별 체크포인트 저장 (10 epoch 간격)
        if (epoch + 1) % 5 == 0:
            epoch_checkpoint_path = f"checkpoint_epoch_{epoch+1}.pt"
            checkpoint = {
                "model_state": model.state_dict(),
                "optim_state": optimizer.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "best_em": best_em,
                "train_config": train_config.__dict__,
                "model_config": model_config.__dict__,
                "tokenizer_config": tokenizer_config.__dict__,
            }
            torch.save(checkpoint, epoch_checkpoint_path)
            pbar.write(f"💾 Saved epoch checkpoint: {epoch_checkpoint_path}")

    pbar.close()
    print(f"\n🎉 Training completed! Best EM: {best_em:.3f}")


# ========================
# Main
# ========================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Configs
    tokenizer_config = TokenizerConfig(
        input_chars=INPUT_CHARS,
        output_chars=OUTPUT_CHARS,
        add_special=True,
        reverse_output=True,  # 역방향 생성 활성화
    )

    model_config = ModelConfig(
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        use_alibi=True,
        use_position_embedding=True,
    )

    train_config = TrainConfig(
        max_train_steps=None,
        lr=1e-4,
        num_epochs=20,  # 10 epoch 본 학습
        batch_size=256,
        valid_every=500,
        max_gen_len=64,
        show_valid_samples=5,
        save_best_path="best_model.pt",
        use_curriculum=True,  # 커리큘럼 학습
        use_scratchpad=True,  # Scratchpad (활성화)
        use_augmentation=True,  # 데이터 증강
        balance_carry=True,  # 자리올림 균형
        use_lr_scheduler=True,
    )

    # Tokenizers
    input_tokenizer = CharTokenizer(
        tokenizer_config.input_chars or INPUT_CHARS,
        add_special=tokenizer_config.add_special,
        reverse=False,  # 입력은 역순 아님
    )
    output_tokenizer = CharTokenizer(
        tokenizer_config.output_chars or OUTPUT_CHARS,
        add_special=tokenizer_config.add_special,
        reverse=False,  # Dataset에서 이미 역순 처리함
    )

    # Model
    model = TransformerWithALiBi(
        in_vocab=input_tokenizer.vocab_size,
        out_vocab=output_tokenizer.vocab_size,
        **model_config.__dict__,
    )

    print(f"\n📊 Model info:")
    print(f"  - Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  - Input vocab: {input_tokenizer.vocab_size}")
    print(f"  - Output vocab: {output_tokenizer.vocab_size}")
    print(f"  - Reverse output: {tokenizer_config.reverse_output}")
    print(f"  - Curriculum: {train_config.use_curriculum}")
    print(f"  - Data augmentation: {train_config.use_augmentation}\n")

    # Train
    train_loop(
        model,
        input_tokenizer,
        output_tokenizer,
        device,
        train_config,
        model_config,
        tokenizer_config,
    )


if __name__ == "__main__":
    main()
