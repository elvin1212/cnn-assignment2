# CNN Theory: Arithmetic Calculations

## Question 1
**Input: 32×32×3, Conv layer: 8 filters of 5×5, stride 1, no padding. Output size?**

Formula: Output = floor((Input - Filter + 2×Padding) / Stride) + 1

- Width: (32 - 5 + 0) / 1 + 1 = 28
- Height: (32 - 5 + 0) / 1 + 1 = 28
- Depth: 8 (number of filters)

**Answer: 28×28×8**

---

## Question 2
**How does output change with "same" padding?**

"Same" padding maintains input dimensions when stride=1.
- Padding needed: (5-1)/2 = 2
- Width: (32 - 5 + 4) / 1 + 1 = 32
- Height: (32 - 5 + 4) / 1 + 1 = 32
- Depth: 8

**Answer: 32×32×8**

---

## Question 3
**Input: 64×64, Filter: 3×3, stride 2, no padding. Output?**

- Width: floor((64 - 3 + 0) / 2) + 1 = floor(61/2) + 1 = 30 + 1 = 31
- Height: floor((64 - 3 + 0) / 2) + 1 = 31

**Answer: 31×31**

---

## Question 4
**Max-pooling 2×2, stride 2 on 16×16 feature map. Output?**

Max-pooling with stride=kernel_size divides dimensions by kernel_size.
- Width: 16 / 2 = 8
- Height: 16 / 2 = 8

**Answer: 8×8**

---

## Question 5
**Input: 128×128, Two conv layers: 3×3, stride 1, same padding. Output?**

With same padding and stride=1, spatial dimensions are preserved.
- After conv1: 128×128×N₁ (N₁ = filters in layer 1)
- After conv2: 128×128×N₂ (N₂ = filters in layer 2)

**Answer: 128×128×N₂**

---

## Question 6
**What happens without model.train()?**

By default, a newly initialized PyTorch model is in training mode. If `model.eval()` was called earlier, omitting `model.train()` keeps the model in evaluation mode:

1. **Dropout**: Disabled in eval() (no neurons dropped)
2. **BatchNorm**: Uses running statistics in eval() instead of batch statistics
3. **Result**: Poor training, reduced generalization

**Key points**:
- Always call `model.train()` for training and `model.eval()` for evaluation.
- `train()`/`eval()` does not control gradient computation; gradients depend on the autograd context (e.g., `torch.no_grad()`).
