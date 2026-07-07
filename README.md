# 🏡 Day 56 — PyTorch Linear Regression: California Housing Price Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Dataset-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Tensors-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Viz-11557C?style=flat-square)
![Challenge](https://img.shields.io/badge/100%20Days%20AI%2FML-Day%2056-blueviolet?style=flat-square)

**Building a model in PyTorch isn't just about writing `nn.Linear()`. Understanding tensors, data loading, loss functions, backpropagation, and optimization is what turns code into a working ML model.**

</div>

---

## 📌 Overview

Scikit-learn's `LinearRegression` hides everything — you call `.fit()` and it's done. Day 56 builds the same model **from scratch in PyTorch**, exposing every step of the deep learning training loop: tensor conversion, `Dataset` and `DataLoader`, forward pass, MSE loss, backpropagation, and weight update via Adam.

Applied to the **California Housing dataset** — predicting median house values from 8 geographic and demographic features.

> **Hard truth learned today:** Building a model in PyTorch isn't just about writing `nn.Linear()`. Understanding tensors, data loading, loss functions, backpropagation, and optimization is what turns code into a working machine learning model.

---

## 🏗️ PyTorch Training Pipeline

```
California Housing Dataset (sklearn)
           │
           ▼
┌─────────────────────────┐
│   Load & Preprocess     │  StandardScaler → zero mean, unit variance
│                         │  Train/test split (80/20)
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Convert to Tensors    │  numpy arrays → torch.float32 tensors
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Dataset & DataLoader  │  Custom HousingDataset(Dataset)
│                         │  Batch training with DataLoader(batch_size=32)
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Linear Regression     │  nn.Linear(8 → 1)
│   Model (nn.Module)     │  No activation — pure regression
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Training Loop         │  Forward → MSE Loss → backward() → step()
│   (N epochs)            │  Weights updated every batch
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Evaluation            │  MSE on test set · R² Score
│                         │  Predicted vs Actual scatter plot
└─────────────────────────┘
```

---

## 📊 Dataset — California Housing

| Feature | Description | Unit |
|---|---|---|
| `MedInc` | Median income in block group | Tens of thousands USD |
| `HouseAge` | Median house age | Years |
| `AveRooms` | Average number of rooms | Rooms per household |
| `AveBedrms` | Average number of bedrooms | Bedrooms per household |
| `Population` | Block group population | Count |
| `AveOccup` | Average household occupancy | People per household |
| `Latitude` | Block group latitude | Degrees |
| `Longitude` | Block group longitude | Degrees |
| **`MedHouseVal`** | **Median house value (target)** | **Hundreds of thousands USD** |

- **Samples:** 20,640
- **Features:** 8
- **Task:** Regression (predict continuous house value)

---

## 🔬 What I Implemented

### 1. Data Preparation

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ─── Load Dataset ────────────────────────────────────────────────────────────────
housing = fetch_california_housing()
X, y = housing.data, housing.target             # X: (20640, 8)  y: (20640,)

# ─── Scale Features ──────────────────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ─── Train/Test Split ────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ─── Convert to Tensors ──────────────────────────────────────────────────────────
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
y_test_t  = torch.tensor(y_test,  dtype=torch.float32).view(-1, 1)

print(f"Train: {X_train_t.shape}  |  Test: {X_test_t.shape}")
```

### 2. Custom Dataset & DataLoader

```python
# ─── Custom Dataset ──────────────────────────────────────────────────────────────
class HousingDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ─── DataLoaders ─────────────────────────────────────────────────────────────────
train_dataset = HousingDataset(X_train_t, y_train_t)
test_dataset  = HousingDataset(X_test_t,  y_test_t)

train_loader  = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=32, shuffle=False)

print(f"Batches per epoch: {len(train_loader)}")
```

### 3. Linear Regression Model

```python
# ─── Model Definition ────────────────────────────────────────────────────────────
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, 1)   # 8 features → 1 output

    def forward(self, x):
        return self.linear(x)                   # No activation for regression

model = LinearRegressionModel(input_dim=X_train_t.shape[1])
print(model)
# LinearRegressionModel(
#   (linear): Linear(in_features=8, out_features=1, bias=True)
# )
```

**What `nn.Linear(8, 1)` learns:**

$$\hat{y} = w_1 x_1 + w_2 x_2 + \cdots + w_8 x_8 + b$$

- 8 weights (one per feature) + 1 bias = **9 learnable parameters**
- No activation function — output is an unbounded continuous value

### 4. Training Loop

```python
# ─── Loss & Optimizer ────────────────────────────────────────────────────────────
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ─── Train ───────────────────────────────────────────────────────────────────────
EPOCHS   = 100
losses   = []

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0

    for X_batch, y_batch in train_loader:      # iterate over mini-batches
        optimizer.zero_grad()                  # ① clear gradients
        predictions = model(X_batch)           # ② forward pass
        loss = criterion(predictions, y_batch) # ③ compute MSE loss
        loss.backward()                        # ④ backpropagation
        optimizer.step()                       # ⑤ update weights

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f}")

# ─── Plot Training Loss ──────────────────────────────────────────────────────────
plt.figure(figsize=(10, 5))
plt.plot(losses, color='royalblue', linewidth=1.5)
plt.title('Training Loss (MSE) over Epochs')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.tight_layout()
plt.savefig('outputs/training_loss.png', dpi=150)
plt.show()
```

### 5. Evaluation & Visualization

```python
# ─── Evaluate ────────────────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    y_pred_t = model(X_test_t)

y_pred  = y_pred_t.numpy().flatten()
y_actual = y_test_t.numpy().flatten()

mse = mean_squared_error(y_actual, y_pred)
r2  = r2_score(y_actual, y_pred)

print(f"Test MSE : {mse:.4f}")
print(f"Test RMSE: {np.sqrt(mse):.4f}")
print(f"R² Score : {r2:.4f}")

# ─── Predicted vs Actual Scatter ─────────────────────────────────────────────────
plt.figure(figsize=(8, 6))
plt.scatter(y_actual, y_pred, alpha=0.3, s=5, color='steelblue')
plt.plot([y_actual.min(), y_actual.max()],
         [y_actual.min(), y_actual.max()],
         'r--', linewidth=1.5, label='Perfect Prediction')
plt.xlabel('Actual House Value')
plt.ylabel('Predicted House Value')
plt.title('Predicted vs Actual — California Housing')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/pred_vs_actual.png', dpi=150)
plt.show()
```

---

## 🔄 The 5-Step PyTorch Training Loop

Every iteration of `train_loader` executes exactly these 5 steps — this is the core pattern for every PyTorch model, simple or complex:

```
┌──────────────────────────────────────────────────────────┐
│                   For each mini-batch                    │
│                                                          │
│  ① optimizer.zero_grad()                                │
│     └── Clear gradients from previous iteration         │
│         (PyTorch accumulates by default — must reset)   │
│                                                          │
│  ② predictions = model(X_batch)                         │
│     └── Forward pass through nn.Linear                  │
│                                                          │
│  ③ loss = criterion(predictions, y_batch)               │
│     └── MSE: mean((ŷ - y)²)                             │
│                                                          │
│  ④ loss.backward()                                      │
│     └── Compute ∂loss/∂w for every parameter            │
│         via automatic differentiation                    │
│                                                          │
│  ⑤ optimizer.step()                                     │
│     └── w ← w - lr × ∂loss/∂w   (Adam update rule)     │
└──────────────────────────────────────────────────────────┘
```

---

## 📐 Loss Function & Metrics

**Mean Squared Error (MSE) — training loss:**

$$\mathcal{L}_{\text{MSE}} = \frac{1}{n} \sum_{i=1}^{n} \left(\hat{y}_i - y_i\right)^2$$

**Root Mean Squared Error (RMSE) — interpretable error in original units:**

$$\text{RMSE} = \sqrt{\mathcal{L}_{\text{MSE}}}$$

**R² Score — proportion of variance explained:**

$$R^2 = 1 - \frac{\sum(\hat{y}_i - y_i)^2}{\sum(\bar{y} - y_i)^2} \quad \in (-\infty,\ 1]$$

| R² Value | Interpretation |
|---|---|
| 1.00 | Perfect predictions |
| 0.70 – 0.99 | Strong model |
| 0.40 – 0.70 | Moderate fit |
| < 0.40 | Poor fit |
| < 0 | Worse than predicting the mean |

---

## 💡 Dataset & DataLoader — Why They Matter

| Approach | Behavior | Problem |
|---|---|---|
| Full-batch gradient descent | Compute loss on all 16,512 training samples at once | Slow, high memory usage |
| Stochastic (1 sample) | Update weights after every single sample | Very noisy gradients |
| **Mini-batch (DataLoader)** | **Process 32 samples per step** | **Best balance: speed + stability** |

```python
# shuffle=True for training → prevents model learning order-based patterns
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# shuffle=False for testing → deterministic evaluation
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)
```

---

## 💡 Key Learnings

- **PyTorch provides complete control** over every step of model training — no black boxes
- **Converting to tensors and using DataLoader** improves training efficiency and enables batch processing at scale
- **Batch training** is more scalable and produces more stable gradient estimates than single-sample updates
- **Loss functions and optimizers are fundamental** — MSE penalizes large errors heavily; Adam adapts the learning rate per parameter
- **Understanding the training pipeline** is more valuable than calling `sklearn.linear_model.LinearRegression()` — this loop applies to every neural network you'll ever build

---

## 🆚 PyTorch vs Scikit-learn for Linear Regression

| Aspect | Scikit-learn | PyTorch |
|---|---|---|
| Code simplicity | ✅ 2 lines | More verbose |
| Transparency | ❌ Hidden internals | ✅ Full visibility |
| GPU support | ❌ | ✅ `.to('cuda')` |
| Extensibility | Limited | ✅ Add layers freely |
| Learning value | Low | ✅ High |
| Production ML pipelines | Good for inference | ✅ Full training control |

---

## 🗂️ Project Structure

```
day-56-pytorch-linear-regression/
├── train.py                        # Full pipeline: data → train → evaluate
├── dataset.py                      # HousingDataset class definition
├── model.py                        # LinearRegressionModel class
├── outputs/
│   ├── training_loss.png           # MSE loss over epochs
│   └── pred_vs_actual.png          # Scatter: predicted vs actual
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/your-username/day-56-pytorch-linear-regression
cd day-56-pytorch-linear-regression
pip install -r requirements.txt
python train.py
```

**Requirements:**
```
torch
scikit-learn
numpy
matplotlib
```

---

## 🔗 Part of the 100 Days AI/ML Engineer Challenge

> Day 56 of 100 — PyTorch Deep Dive: Linear Regression from Scratch

| ← Previous | Current | Next → |
|---|---|---|
| [Day 53 — Fake News Detection](#) | **Day 56 — PyTorch Linear Regression** | [Day 57](#) |


---

<div align="center">
<sub>Built with curiosity · Part of #100DaysOfAIML · #PyTorch #LinearRegression #CaliforniaHousing #DeepLearning #TensorFlow #DataLoader</sub>
</div>
