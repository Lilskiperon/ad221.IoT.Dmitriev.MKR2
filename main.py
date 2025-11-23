# Емуляція процесу збору та обробки медичних IoT-даних з використанням Edge Computing
# Варіант 5: серцевий ритм, температура тіла, рівень насичення киснем, фізична активність
# Код орієнтовано на запуск у Google Colab

import numpy as np
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import gzip
import zlib
import bz2
import base64
import json
import os
from datetime import datetime, timedelta
import sys
sys.stdout.reconfigure(encoding='utf-8')
# Для повторюваності результатів
np.random.seed(42)

# ============================================================================
# КРОК 1. ГЕНЕРАЦІЯ СИРЦЕВИХ ДАНИХ ВІД СЕНСОРІВ (ЗІ ШУМОМ ТА ПРОПУСКАМИ)
# ============================================================================

print("=" * 80)
print("КРОК 1. Генерація сирцевих даних від сенсорів (із шумом та пропусками)")
print("=" * 80)

# Параметри моделювання
start_time = datetime.now().replace(second=0, microsecond=0)
num_minutes = 24 * 60   # 24 години з дискретизацією 1 хвилина
time_index = [start_time + timedelta(minutes=i) for i in range(num_minutes)]

# Базові фізіологічні параметри (умовно здоровий дорослий)
def simulate_heart_rate(i):
    # Спокій: 60–75 уд/хв, при активності вище
    base = 70 + 10 * np.sin(2 * np.pi * i / (24*60))  # добова хвиля
    noise = np.random.normal(0, 3)
    return base + noise

def simulate_body_temp(i):
    # Добові коливання температури 36.3–37.2
    base = 36.6 + 0.4 * np.sin(2 * np.pi * i / (24*60))
    noise = np.random.normal(0, 0.1)
    return base + noise

def simulate_spo2(i):
    # Норма 96–99%, іноді невеликі просідання
    base = 97.5 + np.random.normal(0, 0.3)
    return base

def simulate_activity_level(i):
    # 0 – відпочинок, 1 – легка, 2 – помірна, 3 – інтенсивна активність
    hour = (start_time + timedelta(minutes=i)).hour
    if 0 <= hour < 6:
        return 0
    elif 6 <= hour < 9:
        return np.random.choice([0, 1])
    elif 9 <= hour < 17:
        return np.random.choice([1, 2])
    elif 17 <= hour < 21:
        return np.random.choice([1, 2, 3], p=[0.2, 0.5, 0.3])
    else:
        return np.random.choice([0, 1])

# Ймовірність внесення шуму/пропуску
missing_prob = 0.03
noise_prob = 0.05

records = []
for i, t in enumerate(time_index):
    hr = simulate_heart_rate(i)
    temp = simulate_body_temp(i)
    spo2 = simulate_spo2(i)
    activity = simulate_activity_level(i)

    # Випадкові пропуски та шум по кожному сенсору
    for name, value in [("heart_rate", hr), ("body_temp", temp), ("spo2", spo2)]:
        r = np.random.random()
        if r < missing_prob:
            value = None
        elif r < missing_prob + noise_prob:
            # Додати сильний артефакт
            if name == "heart_rate":
                value = value + np.random.normal(40, 10)
            elif name == "body_temp":
                value = value + np.random.normal(2, 0.5)
            elif name == "spo2":
                value = value - np.random.normal(10, 3)
        if name == "heart_rate":
            hr = value
        elif name == "body_temp":
            temp = value
        elif name == "spo2":
            spo2 = value

    records.append({
        "timestamp": t,
        "heart_rate": hr,
        "body_temp": temp,
        "spo2": spo2,
        "activity_level": activity
    })

df_raw = pd.DataFrame.from_records(records)
print(df_raw.head())
print("\nКількість пропусків у сирцевих даних:")
print(df_raw.isna().sum())

# ============================================================================
# КРОК 2. ПОПЕРЕДНЯ ОБРОБКА ТА ОЧИЩЕННЯ ДАНИХ НА РІВНІ EDGE
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 2. Попередня обробка та очищення даних на рівні Edge")
print("=" * 80)

df = df_raw.copy()

# Обмеження адекватних діапазонів (простий фільтр від артефактів)
hr_min, hr_max = 40, 180
temp_min, temp_max = 35.0, 40.0
spo2_min, spo2_max = 85.0, 100.0

df.loc[(df["heart_rate"] < hr_min) | (df["heart_rate"] > hr_max), "heart_rate"] = np.nan
df.loc[(df["body_temp"] < temp_min) | (df["body_temp"] > temp_max), "body_temp"] = np.nan
df.loc[(df["spo2"] < spo2_min) | (df["spo2"] > spo2_max), "spo2"] = np.nan

# Інтерполяція пропусків за часом
df.set_index("timestamp", inplace=True)
df[["heart_rate", "body_temp", "spo2"]] = df[["heart_rate", "body_temp", "spo2"]].interpolate(
    method="time", limit_direction="both"
)

# Легке згладжування (ковзне середнє)
df["heart_rate_smooth"] = df["heart_rate"].rolling(window=5, min_periods=1).mean()
df["body_temp_smooth"] = df["body_temp"].rolling(window=5, min_periods=1).mean()
df["spo2_smooth"] = df["spo2"].rolling(window=5, min_periods=1).mean()

print("Після очищення:")
print(df.head())

# Повернемо timestamp у звичайну колонку
df_processed = df.reset_index()

# ============================================================================
# КРОК 3. ЗБЕРІГАННЯ ДАНИХ У ЛОКАЛЬНІЙ SQLITE-БАЗІ З РЕЛЯЦІЙНИМИ ЗВ'ЯЗКАМИ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 3. Збереження даних у локальній базі SQLite")
print("=" * 80)

db_path = "edge_health_monitoring.db"
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
cur = conn.cursor()

# Таблиця сенсорів (метадані)
cur.execute("""
CREATE TABLE sensors (
    sensor_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    unit TEXT NOT NULL
)
""")

sensors_meta = [
    (1, "heart_rate", "bpm"),
    (2, "body_temp", "C"),
    (3, "spo2", "%"),
    (4, "activity_level", "level")
]
cur.executemany("INSERT INTO sensors(sensor_id, name, unit) VALUES (?, ?, ?)", sensors_meta)

# Таблиця вимірювань
cur.execute("""
CREATE TABLE measurements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    sensor_id INTEGER NOT NULL,
    value REAL,
    FOREIGN KEY(sensor_id) REFERENCES sensors(sensor_id)
)
""")

# Записуємо у вигляді «по одному значенню в рядок»
rows = []
for _, row in df_processed.iterrows():
    ts = row["timestamp"].isoformat()
    rows.extend([
        (ts, 1, float(row["heart_rate_smooth"])),
        (ts, 2, float(row["body_temp_smooth"])),
        (ts, 3, float(row["spo2_smooth"])),
        (ts, 4, float(row["activity_level"])),
    ])

cur.executemany(
    "INSERT INTO measurements(timestamp, sensor_id, value) VALUES (?, ?, ?)",
    rows
)
conn.commit()

print("Кількість записів у таблиці measurements:",
      cur.execute("SELECT COUNT(*) FROM measurements").fetchone()[0])

# Відновлюємо «широкий» формат для аналізу
query = """
SELECT m.timestamp,
       MAX(CASE WHEN s.name='heart_rate' THEN m.value END) AS heart_rate,
       MAX(CASE WHEN s.name='body_temp' THEN m.value END) AS body_temp,
       MAX(CASE WHEN s.name='spo2' THEN m.value END)      AS spo2,
       MAX(CASE WHEN s.name='activity_level' THEN m.value END) AS activity_level
FROM measurements m
JOIN sensors s ON m.sensor_id = s.sensor_id
GROUP BY m.timestamp
ORDER BY m.timestamp
"""
df_from_db = pd.read_sql_query(query, conn, parse_dates=["timestamp"])
conn.close()

print("Фрагмент даних, відновлених з SQLite:")
print(df_from_db.head())

# ============================================================================
# КРОК 4. АНАЛІТИЧНА ОБРОБКА ТА ВІЗУАЛІЗАЦІЯ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 4. Аналітична обробка та візуалізація")
print("=" * 80)

df_an = df_from_db.copy()
df_an["hour"] = df_an["timestamp"].dt.hour

summary = df_an[["heart_rate", "body_temp", "spo2"]].describe()
print("Статистичні характеристики основних показників:")
print(summary)

# Середні значення за годину
hourly_mean = df_an.groupby("hour")[["heart_rate", "body_temp", "spo2"]].mean()

# Класи активності
def classify_activity(level):
    if level < 0.5:
        return "низька"
    elif level < 1.5:
        return "легка"
    elif level < 2.5:
        return "помірна"
    else:
        return "висока"

df_an["activity_class"] = df_an["activity_level"].apply(classify_activity)
activity_counts = df_an["activity_class"].value_counts()

print("\nРозподіл рівнів активності:")
print(activity_counts)

corr = df_an["body_temp"].corr(df_an["heart_rate"])
print(f"\nКоефіцієнт кореляції між температурою тіла та пульсом: {corr:.3f}")

# Графіки
viz_dir = "visualizations"
os.makedirs(viz_dir, exist_ok=True)

plt.figure(figsize=(10, 5))
plt.plot(df_an["timestamp"], df_an["heart_rate"], label="Пульс (bpm)")
plt.xlabel("Час")
plt.ylabel("Пульс, уд/хв")
plt.title("Часові коливання серцевого ритму")
plt.legend()
plt.tight_layout()
plt.savefig(f"{viz_dir}/heart_rate_time.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(df_an["timestamp"], df_an["body_temp"], label="Температура тіла (°C)", color="orange")
plt.xlabel("Час")
plt.ylabel("Температура, °C")
plt.title("Часові коливання температури тіла")
plt.legend()
plt.tight_layout()
plt.savefig(f"{viz_dir}/body_temp_time.png", dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
activity_counts.reindex(["низька", "легка", "помірна", "висока"]).plot(kind="bar")
plt.ylabel("Кількість вимірювань")
plt.title("Класифікація рівнів активності")
plt.tight_layout()
plt.savefig(f"{viz_dir}/activity_levels.png", dpi=300)
plt.close()

print("\nЗбережено графіки у директорії:", viz_dir)

# ============================================================================
# КРОК 5. СТИСНЕННЯ ДАНИХ (GZIP, ZLIB, BZIP2) ТА ОЦІНКА ЕФЕКТИВНОСТІ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 5. Стиснення даних та порівняння ефективності")
print("=" * 80)

csv_bytes = df_from_db.to_csv(index=False).encode("utf-8")
original_size = len(csv_bytes)
print("Розмір оригінальних даних (байт):", original_size)

compressed = {
    "gzip": gzip.compress(csv_bytes, compresslevel=6),
    "zlib": zlib.compress(csv_bytes, level=6),
    "bz2": bz2.compress(csv_bytes, compresslevel=9),
}

results = []
for name, blob in compressed.items():
    size = len(blob)
    ratio = 100 * size / original_size
    print(f"Метод {name:4s} -> розмір {size:6d} байт ({ratio:5.1f}% від оригіналу)")
    results.append((name, size, ratio))

best_method = min(results, key=lambda x: x[1])[0]
print("\nНайкращий метод стиснення за розміром:", best_method)

best_bytes = compressed[best_method]

# ============================================================================
# КРОК 6. Підготовка даних та відправка у Firebase (EDGE → CLOUD)
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 6. Відправка стиснених даних у Firebase Firestore")
print("=" * 80)

# Кодуємо найкраще стиснення у Base64
best_b64 = base64.b64encode(best_bytes).decode("utf-8")


payload = {
    "compression": best_method,
    "original_size": original_size,
    "compressed_size": len(best_bytes),
    "data_b64": best_b64,
    "created_at": datetime.utcnow().isoformat() + "Z",
}

print("JSON-структура, яка піде в Firebase:")
print(json.dumps(
    {k: payload[k] for k in ["compression", "original_size", "compressed_size"]},
    indent=2,
    ensure_ascii=False
))

# Підключення до Firebase Firestore
try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    firebase_available = True
except ImportError:
    firebase_available = False

if not firebase_available:
    print("\nУ цьому середовищі firebase_admin не встановлено.")
    print("У Google Colab виконайте: !pip install firebase-admin")
else:
    SERVICE_ACCOUNT_PATH = "secret/serviceAccountKey.json"  
    COLLECTION_NAME = "edge_health_data"
    DOCUMENT_ID = "session_1"

    # Ініціалізація застосунку (щоб не ініціалізувати двічі)
    if not firebase_admin._apps:
        cred = credentials.Certificate(SERVICE_ACCOUNT_PATH)
        firebase_admin.initialize_app(cred)
        print("\nFirebase ініціалізовано.")
    else:
        print("\nFirebase вже був ініціалізований.")

    db = firestore.client()

    # Запис payload у Firestore
    doc_ref = db.collection(COLLECTION_NAME).document(DOCUMENT_ID)
    try:
        doc_ref.set(payload)
        print(f"Дані успішно відправлено у Firestore: {COLLECTION_NAME}/{DOCUMENT_ID}")
    except Exception as e:
        print("Помилка при записі у Firestore:")
        print(e)



# ============================================================================
# КРОК 7. Завантаження з хмари та фінальний статистичний звіт
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 7. Завантаження даних з Firebase та фінальний статистичний звіт")
print("=" * 80)

import io as _io

payload_from_cloud = None

if 'firebase_available' in globals() and firebase_available:
    try:
        from firebase_admin import firestore

        COLLECTION_NAME = "edge_health_data"
        DOCUMENT_ID = "session_1"

        db = firestore.client()
        doc_ref = db.collection(COLLECTION_NAME).document(DOCUMENT_ID)
        doc = doc_ref.get()

        if doc.exists:
            payload_from_cloud = doc.to_dict()
            print(f"Успішно завантажено payload з Firestore: {COLLECTION_NAME}/{DOCUMENT_ID}")
        else:
            print("Документ у Firestore не знайдено, буде використано локальний payload.")
    except Exception as e:
        print("Помилка при завантаженні з Firestore:", e)
        print("Буде використано локальний payload.")
else:
    print("Firebase недоступний, використовується локальний payload.")

# Якщо не вдалося забрати з хмари – беремо локальний payload з КРОКУ 6
if payload_from_cloud is None:
    payload_from_cloud = payload

# Відновлюємо байти CSV
restored_bytes = base64.b64decode(payload_from_cloud["data_b64"])

if payload_from_cloud["compression"] == "gzip":
    restored_csv = gzip.decompress(restored_bytes)
elif payload_from_cloud["compression"] == "zlib":
    restored_csv = zlib.decompress(restored_bytes)
else:
    restored_csv = bz2.decompress(restored_bytes)

df_cloud = pd.read_csv(
    _io.StringIO(restored_csv.decode("utf-8")),
    parse_dates=["timestamp"]
)

print("Фрагмент набору даних, відновленого після реального циклу Edge → Cloud → Edge:")
print(df_cloud.head())

print("\n" + "=" * 80)
print("ФІНАЛЬНИЙ СТАТИСТИЧНИЙ ЗВІТ")
print("=" * 80)

def print_metric(name, series, unit):
    print(f"{name}:")
    print(f"  середнє значення: {series.mean():.2f} {unit}")
    print(f"  мінімальне значення: {series.min():.2f} {unit}")
    print(f"  максимальне значення: {series.max():.2f} {unit}")
    print()

print_metric("Серцевий ритм", df_cloud["heart_rate"], "уд/хв")
print_metric("Температура тіла", df_cloud["body_temp"], "°C")
print_metric("Насичення киснем", df_cloud["spo2"], "%")

df_cloud["activity_class"] = df_cloud["activity_level"].apply(classify_activity)
print("Розподіл рівнів активності (за кількістю вимірювань):")
print(df_cloud["activity_class"].value_counts())
print()

corr_cloud = df_cloud["body_temp"].corr(df_cloud["heart_rate"])
print(f"Коефіцієнт кореляції між температурою тіла та пульсом (після циклу хмари): {corr_cloud:.3f}")
