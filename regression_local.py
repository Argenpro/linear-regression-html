
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# === 1. Загружаем данные ===
file_path = "Salary_Data.csv"  # Укажи путь к своему файлу
df = pd.read_csv(file_path)

# === 2. Подготовка данных ===
df = df.select_dtypes(include=[np.number]).dropna()

# Предположим, что у нас две колонки: YearsExperience и Salary
# Если нет — измени названия ниже
X = df[['YearsExperience']]
Y = df['Salary']

# === 3. Разделяем данные ===
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# === 4. Нормализация ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === 5. Линейная регрессия ===
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, Y_train)
Y_pred_lr = lr_model.predict(X_test_scaled)
r2_lr = r2_score(Y_test, Y_pred_lr)

# === 6. Random Forest ===
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, Y_train)
Y_pred_rf = rf_model.predict(X_test)
r2_rf = r2_score(Y_test, Y_pred_rf)

# === 7. Строим и сохраняем график ===
plt.figure(figsize=(8, 6))
plt.scatter(X_test, Y_test, color="blue", label="Фактические данные")
plt.plot(X_test, Y_pred_lr, color="red", label="Линейная регрессия")
plt.scatter(X_test, Y_pred_rf, color="green", alpha=0.6, label="Random Forest")
plt.xlabel("YearsExperience")
plt.ylabel("Salary")
plt.title("Сравнение моделей: Linear Regression vs Random Forest")
plt.legend()
plt.tight_layout()
plt.savefig("plot.png", dpi=150)
plt.close()