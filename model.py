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

#lengths = [len(seq) for seq in sequences]
#print(f"Средняя длина последовательности: {np.mean(lengths):.2f}")
#print(f"Максимальная длина: {np.max(lengths)}")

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

# 8. Объединение редких классов
# Условие: если класс встречается менее 2 раз, объединяем его в "другие" (новый класс)
min_samples = 2
class_counts = collections.Counter(y)

# Создаем маппинг для классов
new_y = y.copy()
rare_class_indices = [cls for cls, cnt in class_counts.items() if cnt < min_samples]

# Создаем новый метки, заменяя редкие классы на -1 (или новый индекс)
for idx in rare_class_indices:
    new_y[y == idx] = -1  # -1 - обозначает "другие" классы

# Перекодируем метки с учетом новых
# Для этого создадим новую метку для "других"
# Изначально -1, потом перекодируем
labels_unique = np.unique(new_y)
# Создадим маппинг
label_map = {}
for i, label in enumerate(labels_unique):
    label_map[label] = i

# Применяем маппинг
y_mapped = np.array([label_map[label] for label in new_y])

# Обновляем переменные для обучения
y = y_mapped
num_classes = len(np.unique(y))
print(f"Обновленное количество классов после объединения редких: {num_classes}")


# 9. Разделение данных (со стратификацией)
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.45, random_state=42)
for train_idx, test_idx in sss.split(X_text, y):
    X_text_train, X_text_test = X_text[train_idx], X_text[test_idx]
    X_salary_train, X_salary_test = X_salary[train_idx], X_salary[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]


# 10. Архитектура модели (два входа)
text_input = Input(shape=(MAX_SEQ_LEN,), name='text_input')
salary_input = Input(shape=(1,), name='salary_input')

# Обработка текста
embedding = Embedding(input_dim=min(len(tokenizer.word_index) + 1, MAX_WORDS), output_dim=128, input_length=MAX_SEQ_LEN)(text_input)
text_out = GlobalMaxPooling1D()(embedding)
salary_out = Dense(16, activation='relu')(salary_input)

# Объединение признаков
combined = Concatenate()([text_out, salary_out])
dense1 = Dense(128, activation='relu', kernel_regularizer=l2(1e-4))(combined)
dropout1 = Dropout(0.7)(dense1)
output = Dense(num_classes, activation='softmax')(dropout1)

model = Model(inputs=[text_input, salary_input], outputs=output)

# 12. Компиляция модели
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 12. Обратные вызовы
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=1e-7
)

# 13. Обучение
history = model.fit(
    [X_text_train, X_salary_train], 
    y_train,
    epochs=100,
    batch_size=128,
    validation_data=([X_text_test, X_salary_test], y_test), 
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# 14. Оценка
loss, accuracy = model.evaluate([X_text_test, X_salary_test], y_test, verbose=0)
print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Предсказания
y_pred = np.argmax(model.predict([X_text_test, X_salary_test]), axis=1)

# Получение уникальных классов в тестовой выборке
unique_classes_in_test = np.unique(y_test)

# Передача соответствующих имен классов
target_names = label_encoder.classes_[unique_classes_in_test]

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))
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
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# Сохранение модели

model.save('headhunter_model.h5')
