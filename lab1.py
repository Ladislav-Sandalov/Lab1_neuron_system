import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import json, os

# ============ Детерминированность ============
def set_deterministic(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

os.makedirs("results", exist_ok=True)

# ============ 1. Данные ============
df = pd.read_csv("engine_data.csv") # УКАЖИ ПУТЬ
X = df.drop("Engine Condition", axis=1).values.astype(np.float32)
y = df["Engine Condition"].values.astype(np.float32)

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ============ Модель ============
class EngineNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

# ============ Функция проверки побитовой повторяемости ============
def run_experiment(seed, num_epochs=20):
    """Запускает обучение с заданным сидом и возвращает историю."""
    set_deterministic(seed)
    
    # КРИТИЧЕСКИ ВАЖНО: DataLoader создается внутри функции с новым генератором!
    g = torch.Generator(); g.manual_seed(seed)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), 
                              batch_size=64, shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), 
                            batch_size=64, shuffle=False)
    
    model = EngineNet(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    
    for epoch in range(num_epochs):
        model.train()
        t_loss = 0.0
        for xb, yb in train_loader:
            opt.zero_grad(); loss = criterion(model(xb), yb); loss.backward(); opt.step()
            t_loss += loss.item() * xb.size(0)
        
        model.eval()
        v_loss, all_preds, all_targets = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                v_loss += criterion(logits, yb).item() * xb.size(0)
                preds = (torch.sigmoid(logits) > 0.5).float()
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(yb.cpu().numpy())
        
        history["train_loss"].append(t_loss / len(train_loader.dataset))
        history["val_loss"].append(v_loss / len(val_loader.dataset))
        history["val_acc"].append(accuracy_score(all_targets, all_preds))
        
    return history

# ============ ТЕСТ 1 и ТЕСТ 2 с одинаковым сидом ============
print("=== Проверка повторяемости: 2 запуска с одинаковым сидом ===")
hist1 = run_experiment(seed=42)
hist2 = run_experiment(seed=42)

# Сравниваем результаты побитово
diff_loss = np.max(np.abs(np.array(hist1["train_loss"]) - np.array(hist2["train_loss"])))
diff_acc = np.max(np.abs(np.array(hist1["val_acc"]) - np.array(hist2["val_acc"])))
print(f"Максимальное расхождение Train Loss между запусками: {diff_loss:.8f}")
print(f"Максимальное расхождение Val Accuracy между запусками: {diff_acc:.8f}")
if diff_loss < 1e-6 and diff_acc < 1e-6:
    print("РЕЗУЛЬТАТ: Побитовая повторяемость ДОСТИГНУТА (графики совпадают).")
else:
    print("РЕЗУЛЬТАТ: Есть расхождения, требуется настройка.")

# ============ 15 ПРОГОНОВ С РАЗНЫМИ СИДАМИ ============
print("\n=== 15 прогонов с разными сидами ===")
all_histories = []
test_metrics = []

set_deterministic(42)
g = torch.Generator(); g.manual_seed(42)
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), 
                          batch_size=64, shuffle=True, generator=g)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)), batch_size=64)
test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)), batch_size=64)

for run in range(15):
    set_deterministic(42 + run)
    model = EngineNet(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    # Для честности пересоздаем DataLoader с новым сидом
    g_run = torch.Generator(); g_run.manual_seed(42 + run)
    tl = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), 
                    batch_size=64, shuffle=True, generator=g_run)
    
    hist = {"train_loss": [], "val_loss": []}
    for epoch in range(30):
        model.train()
        for xb, yb in tl:
            opt.zero_grad(); loss = criterion(model(xb), yb); loss.backward(); opt.step()
        
        model.eval()
        with torch.no_grad():
            tl_loss = np.mean([criterion(model(xb), yb).item() for xb, yb in tl])
            vl_loss = np.mean([criterion(model(xb), yb).item() for xb, yb in val_loader])
        hist["train_loss"].append(tl_loss)
        hist["val_loss"].append(vl_loss)
    
    # Оценка на тесте
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = (torch.sigmoid(model(xb)) > 0.5).float()
            all_preds.extend(preds.cpu().numpy()); all_targets.extend(yb.cpu().numpy())
    
    test_metrics.append({
        "acc": accuracy_score(all_targets, all_preds),
        "f1": f1_score(all_targets, all_preds)
    })
    all_histories.append(hist)
    print(f"Run {run+1:2d}: Acc={test_metrics[-1]['acc']:.4f}, F1={test_metrics[-1]['f1']:.4f}")

# ============ Графики повторяемости ============
plt.figure(figsize=(10, 4))
plt.plot(hist1["train_loss"], label="Запуск 1 (seed=42)", linestyle="--", linewidth=3, alpha=0.7)
plt.plot(hist2["train_loss"], label="Запуск 2 (seed=42)", linestyle=":", linewidth=3)
plt.title("Проверка побитовой повторяемости")
plt.xlabel("Эпоха"); plt.ylabel("Train Loss"); plt.legend()
plt.savefig("results/reproducibility.png", dpi=150); plt.show()