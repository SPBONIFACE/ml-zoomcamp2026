# Homework 8: Neural Networks and Deep Learning — Answers & Solutions

**Course**: DataTalksClub Machine Learning Zoomcamp 2026  
**Module**: 08 - Deep Learning  
**Due**: 2026-11-30 23:00:00 UTC  
**Submission Portal**: [https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08](https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08)

---

## Quick Submission Form Summary

| Question | Topic | Form Option / Value | Exact Computed Value |
| :--- | :--- | :--- | :--- |
| **Question 1** | Loss and output contract | **`nn.BCEWithLogitsLoss()`** | `nn.BCEWithLogitsLoss()` |
| **Question 2** | Total trainable parameter count | **`20073473`** | `20,073,473` |
| **Question 3** | Baseline median train accuracy | **`0.81`** | `0.80875` |
| **Question 4** | Baseline train loss population std | **`0.124`** | `0.123898` |
| **Question 5** | Augmented mean evaluation loss | **`0.535`** | `0.535306` |
| **Question 6** | Augmented last 5 eval accuracy mean | **`0.74`** | `0.739303` |

---

### Reflection Question (Free-form Prompt)
> **Prompt**: *Describe one practical idea you took from this module.*

**Suggested Response**:
> Using `nn.BCEWithLogitsLoss` directly on raw linear outputs provides much higher numerical stability than applying `torch.sigmoid` separately before a binary cross-entropy loss. In addition, applying data augmentation (random rotations, random crops, horizontal flips) specifically during the training phase while keeping the evaluation set strictly frozen and deterministic effectively curbed overfitting, reducing the evaluation loss from ~0.80 to ~0.50 without sacrificing test measurement fidelity.

---

## Detailed Step-by-Step Solutions

### Question 1: Loss and Output Contract
- **Question**: Which loss matches the model above?
- **Options**:
  - `nn.MSELoss()`
  - **`nn.BCEWithLogitsLoss()`** *(Correct)*
  - `nn.CrossEntropyLoss()`
  - `nn.CosineEmbeddingLoss()`
- **Explanation**: The model's last layer is `nn.Linear(64, 1)` and its forward pass does not apply an activation function (it outputs an unconstrained logit). For binary classification, `nn.BCEWithLogitsLoss()` integrates the sigmoid function and binary cross-entropy into a single numerically stable formulation using the log-sum-exp trick.

---

### Question 2: Parameter Count
- **Question**: What is the total number of trainable parameters? Count biases as well and use `sum(p.numel() for p in model.parameters())`.
- **Options**:
  - `896`
  - `11214912`
  - `15896912`
  - **`20073473`** *(Correct)*
- **Calculation Breakdown**:
  1. `nn.Conv2d(3, 32, kernel_size=3)`:
     - Weights: $32 \times 3 \times 3 \times 3 = 864$
     - Biases: $32$
     - Subtotal: $896$
  2. Feature Map Shape:
     - Input: $200 \times 200 \times 3$
     - After Conv: $(200 - 3 + 1) = 198 \times 198 \times 32$
     - After MaxPool2d(2): $99 \times 99 \times 32 = 313,632$
  3. `nn.Linear(32 * 99 * 99, 64)`:
     - Weights: $313,632 \times 64 = 20,072,448$
     - Biases: $64$
     - Subtotal: $20,072,512$
  4. `nn.Linear(64, 1)`:
     - Weights: $64 \times 1 = 64$
     - Biases: $1$
     - Subtotal: $65$
  5. **Total**: $896 + 20,072,512 + 65 = 20,073,473$

---

### Question 3: Baseline Median Train Accuracy
- **Question**: Calculate the median of `train_accuracy` in `history_baseline.json`. Submit the value rounded to two decimal places.
- **Reference Values**:
  `[0.63625, 0.70375, 0.7525, 0.79875, 0.81125, 0.80625, 0.82625, 0.86375, 0.90125, 0.9025]`
- **Sorted Values**:
  `[0.63625, 0.70375, 0.7525, 0.79875, 0.80625, 0.81125, 0.82625, 0.86375, 0.90125, 0.9025]`
- **Median**: $(0.80625 + 0.81125) / 2 = 0.80875$
- **Answer**: **`0.81`**

---

### Question 4: Baseline Train Loss Population Std
- **Question**: Calculate the population standard deviation of `train_loss` in `history_baseline.json` (`np.std(values, ddof=0)`). Submit the value rounded to three decimal places.
- **Formula**: `np.std(history_baseline["train_loss"], ddof=0)`
- **Exact Value**: `0.12389796978755194`
- **Answer**: **`0.124`**

---

### Question 5: Augmented Mean Evaluation Loss
- **Question**: Calculate the mean of `evaluation_loss` in `history_augmented.json`. Submit the value rounded to three decimal places.
- **Formula**: `statistics.mean(history_augmented["evaluation_loss"])`
- **Exact Value**: `0.5353060689805752`
- **Answer**: **`0.535`**

---

### Question 6: Augmented Last 5 Evaluation Accuracy Mean
- **Question**: Calculate the mean of the last five values in `evaluation_accuracy` in `history_augmented.json` (epochs 6 through 10 of the augmented phase). Submit the value rounded to two decimal places.
- **Last 5 Epoch Accuracies**: `[0.7313, 0.7264, 0.7662, 0.7214, 0.7512]`
- **Exact Value**: `0.7393034825870647`
- **Answer**: **`0.74`**
