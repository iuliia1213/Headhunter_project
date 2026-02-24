import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, GlobalMaxPooling1D, Dense, Dropout, BatchNormalization, Concatenate
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import tensorflow as tf
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import kagglehub
import collections

# 1. Загрузка данных
path = kagglehub.dataset_download("antonbelyaevd/headhunter-vacancies-for-data-search")
print("Path to dataset files:", path)

df = pd.read_csv(f"{path}/vacancies.csv")

# 2. Анализ и очистка данных
print(df.info())
print(df.head())

df = df.dropna(subset=['name', 'tags', 'experience', 'lower_salary', 'upper_salary'])
print("Пропуски после удаления:", df.isnull().sum())

# 3. Визуализация
plt.figure(figsize=(10, 6))
sns.histplot(df['lower_salary'], bins=50, kde=True)
plt.title('Distribution of Lower Salary')
plt.xlabel('Lower Salary')
plt.show()

plt.figure(figsize=(12, 6))
top_categories = df['name'].value_counts().head(15)
sns.barplot(x=top_categories.values, y=top_categories.index, palette='viridis')
plt.title('Top 15 Vacancy Categories')
plt.xlabel('Count')
plt.ylabel('Category')
plt.show()

# 4. Предобработка текста
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Za-яА-Я0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['text'] = (df['tags'].astype(str) + " " + df['experience'].astype(str)).apply(clean_text)

# 5. Токенизация
MAX_WORDS = 20000
MAX_SEQ_LEN = 150

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(df['text'])
sequences = tokenizer.texts_to_sequences(df['text'])

lengths = [len(seq) for seq in sequences]
print(f"Средняя длина последовательности: {np.mean(lengths):.2f}")
print(f"Максимальная длина: {np.max(lengths)}")

X_text = pad_sequences(sequences, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')

# 6. Обработка зарплат
df['avg_salary'] = (df['lower_salary'] + df['upper_salary']) / 2
scaler = StandardScaler()
X_salary = scaler.fit_transform(df[['avg_salary']])

# 7. Кодирование меток
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['name'])
num_classes = len(np.unique(y))
print(f"Количество классов: {num_classes}")

# 8. Фильтрация редких классов
min_samples = 2
print("Количество примеров в каждом классе (до фильтрации):")
print(collections.Counter(y))

class_counts = collections.Counter(y)
valid_classes = {cls for cls, cnt in class_counts.items() if cnt >= min_samples}

if not valid_classes:
    raise ValueError(f"Нет классов с ≥ {min_samples} примерами. Уменьшите min_samples или проверьте данные.")

mask = np.array([label in valid_classes for label in y])

X_text_filtered = X_text[mask]
X_salary_filtered = X_salary[mask]
y_filtered = y[mask]

print("Распределение классов после фильтрации:")
print(collections.Counter(y_filtered))

if len(y_filtered) == 0:
    raise ValueError("После фильтрации данные пусты. Проверьте min_samples и распределение классов.")

# 9. Разделение данных (со стратификацией)
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
for train_idx, test_idx in sss.split(X_text_filtered, y_filtered):
    X_text_train, X_text_test = X_text_filtered[train_idx], X_text_filtered[test_idx]
    X_salary_train, X_salary_test = X_salary_filtered[train_idx], X_salary_filtered[test_idx]
    y_train, y_test = y_filtered[train_idx], y_filtered[test_idx]

print(f"Train size: {X_text_train.shape[0]}, Test size: {X_text_test.shape[0]}")

# 10. Архитектура модели (два входа)
text_input = Input(shape=(MAX_SEQ_LEN,), name='text_input')
salary_input = Input(shape=(1,), name='salary_input')

# Обработка текста
embedding = Embedding(
    input_dim=min(len(tokenizer.word_index) + 1, MAX_WORDS),
    output_dim=200,
    input_length=MAX_SEQ_LEN
)(text_input)

text_out = BatchNormalization()(GlobalMaxPooling1D()(embedding))
salary_out = Dense(16, activation='relu')(salary_input)

# Объединение признаков
combined = Concatenate()([text_out, salary_out])
dense1 = Dense(256, activation='relu', kernel_regularizer=l2(1e-3))(combined)
dropout1 = Dropout(0.5)(dense1)
dense2 = Dense(128, activation='relu', kernel_regularizer=l2(1e-3))(dropout1)
dropout2 = Dropout(0.4)(dense2)
dense3 = Dense(64, activation='relu', kernel_regularizer=l2(1e-3))(dropout2)
dropout3 = Dropout(0.3)(dense3)
output = Dense(num_classes, activation='softmax')(dropout3)

model = Model(inputs=[text_input, salary_input], outputs=output)

# 11. Компиляция модели
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy', tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3)]
)

# 12. Обратные вызовы
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7
)

# 13. Обучение
history = model.fit(
    [X_text_train, X_salary_train], 
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=([X_text_test, X_salary_test], y_test), 
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# 14. Оценка
# Перед вызовом evaluate проверим формы
print("X_text_test shape:", X_text_test.shape)
print("X_salary_test shape:", X_salary_test.shape)
print("y_test shape:", y_test.shape)

# Проверим, что X_salary_test имеет форму (n_samples, 1)


loss, accuracy, top3 = model.evaluate([X_text_test, X_salary_test], y_test, verbose=0)
print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Top-3 Accuracy: {top3:.4f}")

# Предсказания
y_pred = np.argmax(model.predict([X_text_test, X_salary_test]), axis=1)

# Отчёт
labels_in_report = np.unique(np.concatenate([y_test, y_pred]))
class_names_in_report = label_encoder.inverse_transform(labels_in_report)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, labels=labels_in_report, target_names=class_names_in_report))

# Графики обучения
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.subplot(1, 2, 2)
accuracy_key = 'accuracy' if 'accuracy' in history.history else 'acc'
val_accuracy_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
plt.plot(history.history[accuracy_key], label='Train Accuracy')
plt.plot(history.history[val_accuracy_key], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# Сохранение модели
model.save('headhunter_model.h5')