# Arithmetic Expression Solver with Transformer

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Deep Learning-based Arithmetic Expression Calculator**

A Transformer-based sequence-to-sequence model that solves arithmetic expressions like `(123+456)*78` and outputs the result `45162`.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Model Architecture](#model-architecture)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Training Strategy](#training-strategy)
- [Evaluation Metrics](#evaluation-metrics)
- [Performance](#performance)
- [References](#references)

---

## Overview

This project implements a Transformer-based model that computes arithmetic expressions end-to-end without using symbolic computation. The model learns to understand operator precedence, parentheses structure, and multi-digit arithmetic through deep learning.

### Problem Example
```
Input:  "(123+456)*78"
Output: "45162"

Input:  "99999+1"
Output: "100000"
```

---

## Key Features

### Model Innovations
- **ALiBi Positional Encoding**: Generalizes to longer sequences than seen during training
- **Digit Position Embedding**: Explicitly learns place value (ones, tens, hundreds, etc.)
- **Reverse Generation**: Generates output right-to-left for better carry handling
- **Operator Type Embedding**: Distinguishes semantic roles of digits, operators, and parentheses

### Training Innovations
- **Curriculum Learning**: Progressive difficulty from 1-digit to 5-digit numbers
- **Strategic Data Augmentation**: Focused sampling of carry cases, edge cases, and algebraic properties
- **Multi-task Learning**: Auxiliary loss for parentheses pairing to improve structure understanding
- **Progressive OOD**: Gradual exposure to out-of-distribution examples in later training stages

---

## Model Architecture

```
Input: "(123+456)*78"
    ↓
┌─────────────────────────┐
│  Character Tokenizer    │
│  Input vocabulary: 16   │
│  (0-9, +, -, *, //, (, ))│
└─────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│         Transformer Encoder             │
│  ├─ Token Embedding (512d)              │
│  ├─ Operator Type Embedding             │
│  ├─ Digit Position Embedding            │
│  ├─ ALiBi Positional Bias               │
│  └─ 6 Transformer Layers                │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│         Transformer Decoder             │
│  ├─ Token Embedding (512d)              │
│  ├─ Digit Position Embedding (reversed) │
│  ├─ Causal Attention Mask               │
│  └─ 6 Transformer Layers                │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────┐
│   Output Projection     │
│   Output vocabulary: 13 │
│   (0-9, PAD, BOS, EOS)  │
└─────────────────────────┘
    ↓
Output: "26154" (reversed: "45162")
```

### Model Specifications
| Component | Value |
|-----------|-------|
| Architecture | Transformer Encoder-Decoder |
| Hidden Dimension | 512 |
| Attention Heads | 8 |
| Encoder Layers | 6 |
| Decoder Layers | 6 |
| FFN Dimension | 2048 |
| Dropout | 0.1 |
| Total Parameters | ~40M |
| Positional Encoding | ALiBi (relative) |

---

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/arithmetic-solver.git
cd arithmetic-solver

# Install dependencies
pip install torch numpy tqdm
```

### Usage

```python
from model import Model

# Load pre-trained model (best_model.pt)
model = Model()

# Make predictions
print(model.predict("123+456"))           # "579"
print(model.predict("(12+34)*56"))        # "2576"
print(model.predict("99999+1"))           # "100000"
print(model.predict("1000//7"))           # "142"
```

### Training

```bash
python train.py
```

**Training Configuration** ([config.py](config.py)):
- Epochs: 20 (5 curriculum stages)
- Batch Size: 256
- Learning Rate: 1e-4 (warmup 4000 steps + cosine decay)
- Optimizer: AdamW
- Loss: Cross Entropy + Parenthesis Pairing (0.2 weight)

---

## Project Structure

```
model/
├── README.md                    # Project documentation
├── best_model.pt                # Pre-trained checkpoint (530MB)
│
├── config.py                    # Configuration classes
├── model.py                     # Inference Model class
├── train.py                     # Training script
│
├── transformer_model.py         # Transformer + ALiBi + Embeddings
├── dataloader.py                # Data generation + Curriculum + Augmentation
├── beam_search.py               # Beam Search decoder
├── paren_pairing.py             # Parenthesis pairing auxiliary loss
├── scratchpad.py                # Scratchpad intermediate computation
│
└── do_not_edit/                 # Competition validation modules
    ├── model_template.py        # BaseModel interface
    ├── dataloader_validator.py  # Data validation
    ├── metric.py                # Evaluation metrics
    └── COMPLIANCE_CHECK.md      # Rule compliance check
```

---

## Technical Details

### 1. Reverse Generation

**Motivation**: Addition/subtraction are computed right-to-left (carry propagation), but standard seq2seq generates left-to-right.

**Solution**: Train on reversed targets
```python
# Standard (difficult)
Input:  "123+456"
Target: "579"       # Generates hundreds place first

# Reversed (easier)
Input:  "123+456"
Target: "975"       # Generates ones place first
Output: "579"       # Reverse at inference
```

**Benefits**:
- Easier carry/borrow handling
- Better accuracy on long numbers
- Decoder can use place value information sequentially

**Implementation**: [dataloader.py:200-202](dataloader.py#L200-L202)

### 2. ALiBi Positional Bias

**Problem**: Standard positional encodings fail on sequences longer than training length.

**ALiBi**: Adds relative position bias to attention scores
```python
attention_score = QK^T + ALiBi_bias
bias[h, i, j] = -slope[h] * |i - j|
```

**Effect**:
- Training: max 30 tokens
- Inference: robust to 50+ tokens

**Paper**: [Train Short, Test Long (Press et al., 2022)](https://arxiv.org/abs/2108.12409)

**Implementation**: [transformer_model.py:137-172](transformer_model.py#L137-L172)

### 3. Digit Position Embedding

**Purpose**: Explicitly encode place value information

```python
# Input: "1234" → Position [0, 1, 2, 3] (left-to-right)
# Output: "4321" → Position [0, 1, 2, 3] (right-to-left reversed)
#                             = [ones, tens, hundreds, thousands]
```

**Implementation**: [transformer_model.py:179-212](transformer_model.py#L179-L212)

### 4. Operator Type Embedding

**Purpose**: Distinguish semantic roles of characters

```python
OPERATOR_TYPES = {
    'digit': 0,      # 0-9
    'add': 1,        # +
    'sub': 2,        # -
    'mul': 3,        # *
    'div': 4,        # //
    'paren_open': 5, # (
    'paren_close': 6,# )
    'special': 7     # PAD, BOS, EOS
}
```

**Final Input Representation**:
```
input_emb = token_emb + operator_type_emb + position_emb
```

**Implementation**: [transformer_model.py:22-52](transformer_model.py#L22-L52)

---

## Training Strategy

### 1. Curriculum Learning

**5-stage progressive difficulty**:
```python
Stage 1 (Epoch 0-3):   1-digit numbers
Stage 2 (Epoch 4-7):   1-2 digits
Stage 3 (Epoch 8-11):  1-3 digits
Stage 4 (Epoch 12-15): 1-4 digits
Stage 5 (Epoch 16-19): 1-5 digits
```

**Benefit**: Start with simple patterns, gradually generalize to complex expressions

**Implementation**: [dataloader.py:281-356](dataloader.py#L281-L356)

### 2. Strategic Data Augmentation

**StrategicArithmeticDataset composition**:
```python
40%: Random baseline (balanced)
20%: Carry-focused cases
    - 99+1, 199+1, 999+1 (carry propagation)
    - 100-1, 1000-1 (borrow)
15%: Expression Consistency pairs
    - (A+B, result), (B+A, result)  # Commutativity
15%: Law Preservation triplets
    - ((A+B)+C, result), (A+(B+C), result), (A+B+C, result)  # Associativity
5%:  Relational Consistency pairs
    - (A+B, r1), (A+B+1, r1+1)
5%:  Edge cases
    - 0+0, n*0, n*1, n-n, ...
```

**Purpose**: Directly target evaluation metrics (Expression Consistency, Law Preservation, etc.)

**Implementation**: [dataloader.py:499-597](dataloader.py#L499-L597)

### 3. Multi-task Learning

**Primary Task**: Predict correct result (Cross Entropy Loss)

**Auxiliary Task**: Parenthesis Pairing (20% weight)
- Predict which `(` matches which `)`
- Uses encoder output similarity matrix
- Binary Cross Entropy loss
- Example: `"(12+34)*5"` → `(idx=0, idx=5)` pairing

**Total Loss**:
```python
Loss = Main_Loss + 0.2 * Paren_Loss
```

**Benefit**: Improves understanding of expression structure

**Implementation**: [paren_pairing.py](paren_pairing.py)

### 4. Progressive OOD

**Purpose**: Generalize beyond training distribution (1-5 digits)

**Strategy**:
- Stage 1-2: 0% OOD (baseline learning)
- Stage 3: 5% OOD (6 digits: 80%, 7 digits: 15%, 8 digits: 5%)
- Stage 4-5: 15% OOD

**Implementation**: [dataloader.py:315-323](dataloader.py#L315-L323)

---

## Evaluation Metrics

### 1. EM (Exact Match)
Percentage of exactly correct predictions
```python
EM = 1 if pred == target else 0
```

### 2. TES (Token Edit Similarity)
Edit distance-based similarity
```python
TES = 1 - (edit_distance / max(len(pred), len(target)))
```

### 3. EC (Expression Consistency)
Consistency across equivalent expressions
```python
A+B and B+A should produce same result
```

### 4. RC (Relational Consistency)
Preservation of mathematical relationships
```python
pred(A+B+1) - pred(A+B) should equal 1
```

---

## Performance

### Validation Set (256 samples, 1-5 digits)
```
EM:  > 90%  (exact match)
TES: > 95%  (token similarity)
```

### Sample Predictions (Epoch 20)
```
✅ 123+456          → 579
✅ (12+34)*56       → 2576
✅ 99999+1          → 100000
✅ 1000-1           → 999
✅ (10+20)*(3+4)    → 210
✅ 12345//100       → 123
```

### Training Curve
```
Epoch  1: EM=0.120, TES=0.350
Epoch  5: EM=0.450, TES=0.680
Epoch 10: EM=0.720, TES=0.850
Epoch 15: EM=0.850, TES=0.920
Epoch 20: EM=0.90+, TES=0.95+
```

---

## Key Files Explained

### Core Files

**[config.py](config.py)**: Configuration management
- `TokenizerConfig`: Input/output characters, reverse generation
- `ModelConfig`: d_model, nhead, layers, dropout
- `TrainConfig`: lr, epochs, curriculum, augmentation

**[model.py](model.py)**: Inference wrapper
- Inherits `BaseModel`
- `__init__()`: Load checkpoint
- `predict(input_text) -> str`: Expression → result

**[train.py](train.py)**: Training script
- `MultiTaskLoss`: Main + Parenthesis Pairing
- `train_loop()`: Curriculum + validation
- Checkpoint saving: best EM criterion

**[transformer_model.py](transformer_model.py)**: Model implementation
- `TransformerWithALiBi`: Encoder-Decoder
- `ALiBiPositionalBias`: Relative position bias
- `DigitPositionEmbedding`: Place value embedding
- `CharTokenizer`: Character-level tokenizer

**[dataloader.py](dataloader.py)**: Data generation
- `ArithmeticDataset`: Base dataset + augmentation
- `StrategicArithmeticDataset`: Strategically balanced data
- `create_curriculum_dataloader()`: Curriculum integration

**[beam_search.py](beam_search.py)**: Beam Search decoder
- `BeamSearchDecoder`: Length normalization
- Greedy decoding fallback

---

## References

1. **ALiBi**: Press et al., "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation", ICLR 2022
   [[arXiv:2108.12409]](https://arxiv.org/abs/2108.12409)

2. **Curriculum Learning**: Bengio et al., "Curriculum Learning", ICML 2009

3. **Scratchpad**: Nye et al., "Show Your Work: Scratchpads for Intermediate Computation with Language Models", 2021
   [[arXiv:2112.00114]](https://arxiv.org/abs/2112.00114)

4. **Transformer**: Vaswani et al., "Attention Is All You Need", NeurIPS 2017

---

## Contributing

This project was developed for InThon 2025 Datathon.
Suggestions and bug reports are welcome via Issues.

---

## License

MIT License

---

## Contact

Project-related inquiries: [Issues](https://github.com/yourusername/arithmetic-solver/issues)
