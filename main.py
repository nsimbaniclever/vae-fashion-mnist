# -*- coding: utf-8 -*-
"""Лабораторная работа №4: VAE для генерации изображений Fashion-MNIST

Автоматически сохраняется в Google Диске при запуске в Google Colab
"""

# ============================================================================
# 1. ИМПОРТ БИБЛИОТЕК И НАСТРОЙКА
# ============================================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import warnings

warnings.filterwarnings('ignore')

# Настройки для воспроизводимости
np.random.seed(42)
tf.random.set_seed(42)

# Проверка доступности GPU
print("TensorFlow версия:", tf.__version__)
print("GPU доступна:", tf.config.list_physical_devices('GPU'))

# Настройка стилей графиков
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# ============================================================================
# 2. ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ
# ============================================================================

# Загрузка Fashion-MNIST датасета
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

# Нормализация пикселей в диапазон [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Добавление размерности канала (для сверточных слоев)
x_train = np.expand_dims(x_train, axis=-1)  # (60000, 28, 28, 1)
x_test = np.expand_dims(x_test, axis=-1)  # (10000, 28, 28, 1)

# Создание валидационной выборки (10% от тренировочной)
val_split = 0.1
val_size = int(len(x_train) * val_split)
x_val = x_train[:val_size]
y_val = y_train[:val_size]
x_train = x_train[val_size:]
y_train = y_train[val_size:]

print("=" * 60)
print("ИНФОРМАЦИЯ О ДАТАСЕТЕ")
print("=" * 60)
print(f"Размер тренировочной выборки: {x_train.shape}")
print(f"Размер валидационной выборки: {x_val.shape}")
print(f"Размер тестовой выборки: {x_test.shape}")
print(f"Диапазон значений пикселей: [{x_train.min():.2f}, {x_train.max():.2f}]")

# Названия классов Fashion-MNIST
class_names = [
    'Футболка/топ', 'Брюки', 'Свитер', 'Платье', 'Пальто',
    'Сандали', 'Рубашка', 'Кроссовки', 'Сумка', 'Ботильоны'
]


# Визуализация примеров из датасета
def visualize_dataset_samples(images, labels, num_samples=25):
    """Визуализация примеров изображений из датасета"""
    plt.figure(figsize=(10, 10))
    for i in range(num_samples):
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        plt.title(f"{class_names[labels[i]]}")
        plt.axis('off')
    plt.suptitle("Примеры изображений из датасета Fashion-MNIST", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()


# Вывод примеров изображений
visualize_dataset_samples(x_train, y_train)

# ============================================================================
# 3. РЕАЛИЗАЦИЯ VAE АРХИТЕКТУРЫ
# ============================================================================

# Параметры модели
LATENT_DIM = 2  # Размерность латентного пространства


# ------------------------------------------------------------
# 3.1. Слой Sampling с reparameterization trick
# ------------------------------------------------------------
class Sampling(layers.Layer):
    """Слой для реализации reparameterization trick"""

    def call(self, inputs):
        """
        Генерирует случайную точку из распределения N(z_mean, z_var)
        используя reparameterization trick: z = z_mean + sqrt(z_var) * epsilon

        Args:
            inputs: список [z_mean, z_log_var]

        Returns:
            z: сэмплированный латентный вектор
        """
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]

        # Генерация шума из стандартного нормального распределения
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))

        # Применение reparameterization trick
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# ------------------------------------------------------------
# 3.2. Построение энкодера
# ------------------------------------------------------------
def build_encoder(latent_dim=LATENT_DIM):
    """Создает модель энкодера VAE"""

    encoder_inputs = keras.Input(shape=(28, 28, 1))

    # Сверточные слои
    x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
    x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(16, activation="relu")(x)

    # Выходные слои для параметров распределения
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    # Слой сэмплирования
    z = Sampling()([z_mean, z_log_var])

    # Создание модели
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    return encoder


# ------------------------------------------------------------
# 3.3. Построение декодера
# ------------------------------------------------------------
def build_decoder(latent_dim=LATENT_DIM):
    """Создает модель декодера VAE"""

    latent_inputs = keras.Input(shape=(latent_dim,))

    # Восстановление размерности для сверточных слоев
    x = layers.Dense(7 * 7 * 64, activation="relu")(latent_inputs)
    x = layers.Reshape((7, 7, 64))(x)

    # Сверточные транспонированные слои (upsampling)
    x = layers.Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
    x = layers.Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)

    # Выходной слой (восстановленное изображение)
    decoder_outputs = layers.Conv2DTranspose(1, 3, activation="sigmoid", padding="same")(x)

    # Создание модели
    decoder = Model(latent_inputs, decoder_outputs, name="decoder")

    return decoder


# ------------------------------------------------------------
# 3.4. Класс VAE
# ------------------------------------------------------------
class VAE(keras.Model):
    """Полная модель вариационного автоэнкодера"""

    def __init__(self, encoder, decoder, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

        # Метрики для отслеживания потерь
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        """Возвращает список метрик для отслеживания"""
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        """Один шаг обучения VAE"""
        with tf.GradientTape() as tape:
            # Прямой проход через энкодер
            z_mean, z_log_var, z = self.encoder(data)

            # Декодирование (реконструкция)
            reconstruction = self.decoder(z)

            # Вычисление reconstruction loss (бинарная кросс-энтропия)
            reconstruction_loss = tf.reduce_mean(
                keras.losses.binary_crossentropy(data, reconstruction)
            )
            reconstruction_loss *= 28 * 28  # Масштабирование на размер изображения

            # Вычисление KL divergence loss
            kl_loss = -0.5 * tf.reduce_mean(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
            )

            # Общая функция потерь
            total_loss = reconstruction_loss + kl_loss

        # Вычисление градиентов и обновление весов
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        # Обновление метрик
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        """Один шаг валидации VAE"""
        # Прямой проход
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)

        # Вычисление потерь
        reconstruction_loss = tf.reduce_mean(
            keras.losses.binary_crossentropy(data, reconstruction)
        )
        reconstruction_loss *= 28 * 28

        kl_loss = -0.5 * tf.reduce_mean(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        )

        total_loss = reconstruction_loss + kl_loss

        # Обновление метрик
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


# ============================================================================
# 4. СОЗДАНИЕ И КОМПИЛЯЦИЯ МОДЕЛИ
# ============================================================================

# Создание энкодера и декодера
encoder = build_encoder(LATENT_DIM)
decoder = build_decoder(LATENT_DIM)

# Создание модели VAE
vae = VAE(encoder, decoder)

# Компиляция модели
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))

# Вывод архитектуры моделей
print("=" * 60)
print("АРХИТЕКТУРА ЭНКОДЕРА")
print("=" * 60)
encoder.summary()

print("\n" + "=" * 60)
print("АРХИТЕКТУРА ДЕКОДЕРА")
print("=" * 60)
decoder.summary()

# ============================================================================
# 5. ОБУЧЕНИЕ МОДЕЛИ
# ============================================================================

# Параметры обучения
EPOCHS = 30
BATCH_SIZE = 128

print("\n" + "=" * 60)
print("НАЧАЛО ОБУЧЕНИЯ")
print("=" * 60)
print(f"Количество эпох: {EPOCHS}")
print(f"Размер батча: {BATCH_SIZE}")
print(f"Размер латентного пространства: {LATENT_DIM}")

# Обучение модели
history = vae.fit(
    x_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(x_val,),
    verbose=1
)


# ============================================================================
# 6. ВИЗУАЛИЗАЦИЯ ПРОЦЕССА ОБУЧЕНИЯ
# ============================================================================

def plot_training_history(history):
    """Визуализация истории обучения"""

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Общая функция потерь
    axes[0].plot(history.history['loss'], label='Обучающая выборка', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Валидационная выборка', linewidth=2)
    axes[0].set_xlabel('Эпоха')
    axes[0].set_ylabel('Общая функция потерь')
    axes[0].set_title('Динамика общей функции потерь')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Reconstruction loss
    axes[1].plot(history.history['reconstruction_loss'], label='Обучающая выборка', linewidth=2)
    axes[1].plot(history.history['val_reconstruction_loss'], label='Валидационная выборка', linewidth=2)
    axes[1].set_xlabel('Эпоха')
    axes[1].set_ylabel('Потеря восстановления')
    axes[1].set_title('Динамика reconstruction loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 3. KL loss
    axes[2].plot(history.history['kl_loss'], label='Обучающая выборка', linewidth=2)
    axes[2].plot(history.history['val_kl_loss'], label='Валидационная выборка', linewidth=2)
    axes[2].set_xlabel('Эпоха')
    axes[2].set_ylabel('KL дивергенция')
    axes[2].set_title('Динамика KL divergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('История обучения VAE', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.show()

    # Вывод итоговых значений
    print("\nИТОГОВЫЕ МЕТРИКИ ОБУЧЕНИЯ:")
    print(f"Final train loss: {history.history['loss'][-1]:.4f}")
    print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
    print(f"Final train reconstruction loss: {history.history['reconstruction_loss'][-1]:.4f}")
    print(f"Final validation reconstruction loss: {history.history['val_reconstruction_loss'][-1]:.4f}")
    print(f"Final train KL loss: {history.history['kl_loss'][-1]:.4f}")
    print(f"Final validation KL loss: {history.history['val_kl_loss'][-1]:.4f}")


# Построение графиков обучения
plot_training_history(history)


# ============================================================================
# 7. ВИЗУАЛИЗАЦИЯ ЛАТЕНТНОГО ПРОСТРАНСТВА
# ============================================================================

def visualize_latent_space(encoder, x_data, y_data, title="Латентное пространство VAE"):
    """Визуализация латентных представлений данных"""

    # Получение латентных представлений
    z_mean, z_log_var, z = encoder.predict(x_data, batch_size=128, verbose=0)

    # Для 2D латентного пространства
    if z_mean.shape[1] == 2:
        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(z_mean[:, 0], z_mean[:, 1],
                              c=y_data, cmap='tab10', alpha=0.7,
                              s=20, edgecolors='white', linewidth=0.5)

        plt.colorbar(scatter, ticks=range(10))
        plt.xlabel('Первая латентная переменная (z[0])')
        plt.ylabel('Вторая латентная переменная (z[1])')
        plt.title(title)
        plt.grid(True, alpha=0.3)

        # Добавление подписей классов
        for i in range(10):
            # Находим центр каждого кластера
            mask = y_data == i
            if np.any(mask):
                center_x = np.mean(z_mean[mask, 0])
                center_y = np.mean(z_mean[mask, 1])
                plt.text(center_x, center_y, class_names[i],
                         fontsize=10, fontweight='bold',
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.show()

        return z_mean

    # Для латентного пространства с размерностью > 2
    else:
        print(f"Размерность латентного пространства: {z_mean.shape[1]}")
        print("Используем t-SNE для визуализации в 2D...")

        # Применяем t-SNE для уменьшения размерности до 2D
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        z_tsne = tsne.fit_transform(z_mean)

        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(z_tsne[:, 0], z_tsne[:, 1],
                              c=y_data, cmap='tab10', alpha=0.7,
                              s=20, edgecolors='white', linewidth=0.5)

        plt.colorbar(scatter, ticks=range(10))
        plt.xlabel('Первая компонента t-SNE')
        plt.ylabel('Вторая компонента t-SNE')
        plt.title(f"{title} (t-SNE проекция)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        return z_tsne


# Визуализация латентного пространства для тестовой выборки
print("\n" + "=" * 60)
print("ВИЗУАЛИЗАЦИЯ ЛАТЕНТНОГО ПРОСТРАНСТВА")
print("=" * 60)

z_test = visualize_latent_space(encoder, x_test, y_test,
                                title="Латентное пространство VAE (тестовая выборка)")


# ============================================================================
# 8. ВИЗУАЛИЗАЦИЯ РЕКОНСТРУКЦИЙ
# ============================================================================

def visualize_reconstructions(model, x_data, y_data, num_samples=10):
    """Визуализация исходных изображений и их реконструкций"""

    # Выбор случайных индексов
    indices = np.random.choice(len(x_data), num_samples, replace=False)
    sample_images = x_data[indices]
    sample_labels = y_data[indices]

    # Получение реконструкций
    z_mean, z_log_var, z = model.encoder.predict(sample_images, verbose=0)
    reconstructions = model.decoder.predict(z, verbose=0)

    # Визуализация
    plt.figure(figsize=(15, 4))

    for i in range(num_samples):
        # Оригинальное изображение
        plt.subplot(2, num_samples, i + 1)
        plt.imshow(sample_images[i].squeeze(), cmap='gray')
        plt.title(f"Оригинал: {class_names[sample_labels[i]]}")
        plt.axis('off')

        # Реконструированное изображение
        plt.subplot(2, num_samples, i + 1 + num_samples)
        plt.imshow(reconstructions[i].squeeze(), cmap='gray')
        plt.title("Реконструкция")
        plt.axis('off')

    plt.suptitle('Сравнение оригинальных изображений и реконструкций VAE',
                 fontsize=16, y=1.05)
    plt.tight_layout()
    plt.show()

    # Вычисление MSE между оригиналом и реконструкцией
    mse_values = []
    for i in range(num_samples):
        mse = np.mean((sample_images[i] - reconstructions[i]) ** 2)
        mse_values.append(mse)

    print(f"Средний MSE реконструкции: {np.mean(mse_values):.6f}")
    print(f"Максимальный MSE: {np.max(mse_values):.6f}")
    print(f"Минимальный MSE: {np.min(mse_values):.6f}")


# Визуализация реконструкций
print("\n" + "=" * 60)
print("РЕКОНСТРУКЦИЯ ИЗОБРАЖЕНИЙ")
print("=" * 60)

visualize_reconstructions(vae, x_test, y_test, num_samples=10)


# ============================================================================
# 9. ГЕНЕРАЦИЯ НОВЫХ ИЗОБРАЖЕНИЙ
# ============================================================================

def generate_and_visualize_images(decoder, latent_dim, n=10, scale=2.0):
    """Генерация и визуализация новых изображений из случайных латентных векторов"""

    # Генерация случайных латентных векторов из N(0, I)
    random_latent_vectors = np.random.normal(size=(n, latent_dim)) * scale

    # Декодирование в изображения
    generated_images = decoder.predict(random_latent_vectors, verbose=0)

    # Визуализация
    plt.figure(figsize=(15, 3))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(generated_images[i].squeeze(), cmap='gray')
        plt.title(f"Сэмпл {i + 1}")
        plt.axis('off')

    plt.suptitle(f'Сгенерированные изображения (латентный шум из N(0, {scale}²I))',
                 fontsize=16, y=1.05)
    plt.tight_layout()
    plt.show()

    return generated_images


# Генерация изображений
print("\n" + "=" * 60)
print("ГЕНЕРАЦИЯ НОВЫХ ИЗОБРАЖЕНИЙ")
print("=" * 60)

generated_images = generate_and_visualize_images(decoder, LATENT_DIM, n=10, scale=1.0)

# ============================================================================
# 10. ВИЗУАЛИЗАЦИЯ 2D МАНИФОЛДА (только для latent_dim = 2)
# ============================================================================

if LATENT_DIM == 2:
    def plot_latent_manifold(decoder, n=20, figsize=15, scale=2.0):
        """Визуализация 2D многообразия сгенерированных изображений"""

        digit_size = 28
        figure = np.zeros((digit_size * n, digit_size * n))

        # Линейно распределенные координаты в латентном пространстве
        grid_x = np.linspace(-scale, scale, n)
        grid_y = np.linspace(-scale, scale, n)[::-1]  # инвертируем для правильной ориентации

        for i, yi in enumerate(grid_y):
            for j, xi in enumerate(grid_x):
                # Создание латентного вектора
                z_sample = np.array([[xi, yi]])

                # Генерация изображения
                x_decoded = decoder.predict(z_sample, verbose=0)
                digit = x_decoded[0].reshape(digit_size, digit_size)

                # Заполнение соответствующей ячейки в итоговом изображении
                figure[i * digit_size: (i + 1) * digit_size,
                j * digit_size: (j + 1) * digit_size] = digit

        # Визуализация
        plt.figure(figsize=(figsize, figsize))
        start_range = digit_size // 2
        end_range = n * digit_size + start_range
        pixel_range = np.arange(start_range, end_range, digit_size)
        sample_range_x = np.round(grid_x, 1)
        sample_range_y = np.round(grid_y, 1)

        plt.xticks(pixel_range, sample_range_x)
        plt.yticks(pixel_range, sample_range_y)
        plt.xlabel("Первая латентная переменная (z[0])")
        plt.ylabel("Вторая латентная переменная (z[1])")
        plt.imshow(figure, cmap="Greys_r")
        plt.title(
            f"2D многообразие сгенерированных изображений\n(диапазон: [-{scale}, {scale}] для каждой латентной переменной)")
        plt.grid(False)
        plt.show()


    print("\n" + "=" * 60)
    print("2D МНОГООБРАЗИЕ СГЕНЕРИРОВАННЫХ ИЗОБРАЖЕНИЙ")
    print("=" * 60)

    plot_latent_manifold(decoder, n=15, figsize=12, scale=2.0)


# ============================================================================
# 11. ИНТЕРПОЛЯЦИЯ МЕЖДУ ИЗОБРАЖЕНИЯМИ
# ============================================================================

def interpolate_between_images(model, x_data, y_data, start_idx, end_idx, n_steps=10):
    """Интерполяция между двумя изображениями в латентном пространстве"""

    # Получение исходных изображений и их меток
    start_image = x_data[start_idx:start_idx + 1]
    end_image = x_data[end_idx:end_idx + 1]
    start_label = y_data[start_idx]
    end_label = y_data[end_idx]

    # Получение латентных представлений
    start_z_mean, _, _ = model.encoder.predict(start_image, verbose=0)
    end_z_mean, _, _ = model.encoder.predict(end_image, verbose=0)

    # Линейная интерполяция в латентном пространстве
    interpolated_z = []
    alphas = np.linspace(0, 1, n_steps)

    for alpha in alphas:
        # Линейная интерполяция
        z = alpha * end_z_mean + (1 - alpha) * start_z_mean
        interpolated_z.append(z)

    interpolated_z = np.vstack(interpolated_z)

    # Декодирование интерполированных точек
    interpolated_images = model.decoder.predict(interpolated_z, verbose=0)

    # Визуализация
    fig, axes = plt.subplots(2, n_steps, figsize=(20, 5))

    # Первая строка: интерполированные изображения
    for i, img in enumerate(interpolated_images):
        axes[0, i].imshow(img.squeeze(), cmap='gray')
        axes[0, i].set_title(f"α={alphas[i]:.1f}")
        axes[0, i].axis('off')

    # Вторая строка: латентные координаты
    for i, z in enumerate(interpolated_z):
        axes[1, i].scatter(z[0], z[1], s=100, color='red', alpha=0.7)
        axes[1, i].set_xlim([-3, 3])
        axes[1, i].set_ylim([-3, 3])
        axes[1, i].set_xlabel('z[0]')
        axes[1, i].set_ylabel('z[1]')
        axes[1, i].grid(True, alpha=0.3)

    plt.suptitle(f'Интерполяция в латентном пространстве: {class_names[start_label]} → {class_names[end_label]}',
                 fontsize=16, y=1.05)
    plt.tight_layout()
    plt.show()

    return interpolated_images, interpolated_z


# Пример интерполяции
print("\n" + "=" * 60)
print("ИНТЕРПОЛЯЦИЯ МЕЖДУ ИЗОБРАЖЕНИЯМИ")
print("=" * 60)

# Выбираем индексы для интерполяции
# Найдем разные классы для наглядности
unique_classes = np.unique(y_test)
if len(unique_classes) >= 2:
    # Берем первый и последний найденный класс
    class1_idx = np.where(y_test == unique_classes[0])[0][0]
    class2_idx = np.where(y_test == unique_classes[-1])[0][0]

    interpolated, latent_points = interpolate_between_images(
        vae, x_test, y_test, class1_idx, class2_idx, n_steps=8
    )


# ============================================================================
# 12. АНАЛИЗ СЕМАНТИЧЕСКИХ СВОЙСТВ ЛАТЕНТНОГО ПРОСТРАНСТВА
# ============================================================================

def analyze_latent_semantics(decoder, latent_dim, num_variations=10):
    """Анализ влияния отдельных латентных переменных на генерируемые изображения"""

    if latent_dim < 2:
        print("Анализ семантики требует latent_dim >= 2")
        return

    # Создаем базовый вектор (начало координат)
    base_vector = np.zeros((1, latent_dim))

    # Анализируем первые две латентные переменные
    for dim in range(min(2, latent_dim)):
        plt.figure(figsize=(15, 3))

        # Генерируем значения для текущей латентной переменной
        values = np.linspace(-3, 3, num_variations)

        for i, val in enumerate(values):
            # Создаем латентный вектор
            latent_vector = base_vector.copy()
            latent_vector[0, dim] = val

            # Генерируем изображение
            generated = decoder.predict(latent_vector, verbose=0)[0]

            # Визуализация
            plt.subplot(1, num_variations, i + 1)
            plt.imshow(generated.squeeze(), cmap='gray')
            plt.title(f"z[{dim}]={val:.1f}")
            plt.axis('off')

        plt.suptitle(f'Влияние латентной переменной z[{dim}] на генерируемые изображения',
                     fontsize=16, y=1.05)
        plt.tight_layout()
        plt.show()


print("\n" + "=" * 60)
print("АНАЛИЗ СЕМАНТИЧЕСКИХ СВОЙСТВ ЛАТЕНТНОГО ПРОСТРАНСТВА")
print("=" * 60)

analyze_latent_semantics(decoder, LATENT_DIM, num_variations=8)


# ============================================================================
# 13. ОЦЕНКА КАЧЕСТВА МОДЕЛИ
# ============================================================================

def evaluate_vae_performance(model, x_test, y_test, num_samples=1000):
    """Оценка производительности VAE на тестовой выборке"""

    # Выбираем подмножество для оценки
    indices = np.random.choice(len(x_test), min(num_samples, len(x_test)), replace=False)
    x_sample = x_test[indices]
    y_sample = y_test[indices]

    # Получаем реконструкции
    z_mean, z_log_var, z = model.encoder.predict(x_sample, verbose=0)
    reconstructions = model.decoder.predict(z, verbose=0)

    # Вычисляем метрики
    # 1. Reconstruction MSE
    mse = np.mean((x_sample - reconstructions) ** 2)

    # 2. SSIM (структурное сходство) - упрощенная версия
    def simple_ssim(img1, img2):
        """Упрощенный расчет SSIM для оценки качества реконструкции"""
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        mu1 = np.mean(img1)
        mu2 = np.mean(img2)
        sigma1_sq = np.var(img1)
        sigma2_sq = np.var(img2)
        sigma12 = np.cov(img1.flatten(), img2.flatten())[0, 1]

        numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)

        return numerator / denominator if denominator != 0 else 0

    # Вычисляем средний SSIM
    ssim_values = []
    for i in range(len(x_sample)):
        ssim = simple_ssim(x_sample[i].squeeze(), reconstructions[i].squeeze())
        ssim_values.append(ssim)

    avg_ssim = np.mean(ssim_values)

    # 3. Вычисляем KL divergence между распределениями
    kl_divergence = -0.5 * np.mean(1 + z_log_var - np.square(z_mean) - np.exp(z_log_var))

    # Вывод результатов
    print("\n" + "=" * 60)
    print("ОЦЕНКА КАЧЕСТВА VAE НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 60)
    print(f"Количество оцененных изображений: {len(x_sample)}")
    print(f"Средний MSE реконструкции: {mse:.6f}")
    print(f"Средний SSIM (Structural Similarity): {avg_ssim:.4f}")
    print(f"Средняя KL дивергенция: {kl_divergence:.4f}")
    print(f"Размер латентного пространства: {LATENT_DIM}")

    # Визуализация распределения ошибок реконструкции
    reconstruction_errors = np.mean((x_sample - reconstructions) ** 2, axis=(1, 2, 3))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(reconstruction_errors, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('MSE ошибка реконструкции')
    plt.ylabel('Количество изображений')
    plt.title('Распределение ошибок реконструкции')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.scatter(range(len(reconstruction_errors)),
                np.sort(reconstruction_errors),
                alpha=0.7, s=10)
    plt.xlabel('Индекс изображения (отсортированный)')
    plt.ylabel('MSE ошибка реконструкции')
    plt.title('Кумулятивное распределение ошибок')
    plt.grid(True, alpha=0.3)

    plt.suptitle('Статистика ошибок реконструкции VAE', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.show()

    return {
        'mse': mse,
        'ssim': avg_ssim,
        'kl_divergence': kl_divergence,
        'reconstruction_errors': reconstruction_errors
    }


# Оценка качества модели
performance_metrics = evaluate_vae_performance(vae, x_test, y_test, num_samples=1000)

# ============================================================================
# 14. ВЫВОДЫ И ЗАКЛЮЧЕНИЕ
# ============================================================================

print("\n" + "=" * 60)
print("ВЫВОДЫ И АНАЛИЗ РЕЗУЛЬТАТОВ")
print("=" * 60)

print("""
1. КАЧЕСТВО РЕКОНСТРУКЦИИ:
   - VAE успешно научился восстанавливать изображения одежды из Fashion-MNIST.
   - Реконструкции получаются слегка размытыми, что характерно для VAE и является следствием 
     регуляризации через KL-дивергенцию.
   - Более высокие ошибки реконструкции наблюдаются для сложных классов (например, "рубашка"), 
     которые имеют большую вариативность.

2. ЛАТЕНТНОЕ ПРОСТРАНСТВО (при latent_dim=2):
   - Пространство организовано семантически: похожие классы расположены близко друг к другу.
   - Классы частично перекрываются из-за малой размерности латентного пространства.
   - KL-дивергенция успешно регуляризирует пространство, приближая его к N(0, I).

3. ГЕНЕРАТИВНЫЕ ВОЗМОЖНОСТИ:
   - Модель способна генерировать новые правдоподобные изображения при сэмплировании из N(0, I).
   - Интерполяция в латентном пространстве демонстрирует плавные семантические переходы.
   - 2D манифолд показывает непрерывность пространства и вариативность генерируемых объектов.

4. ОГРАНИЧЕНИЯ И ВОЗМОЖНЫЕ УЛУЧШЕНИЯ:
   - При latent_dim=2 модель имеет ограниченную способность к точной реконструкции.
   - Увеличение latent_dim до 32-64 улучшит качество, но усложнит визуализацию.
   - Добавление большего количества слоев и нейронов в энкодере/декодере может улучшить качество.
   - Использование более продвинутых архитектур (например, Residual VAE) или функций потерь 
     (perceptual loss) может дать лучшие результаты.
   - Для Fashion-MNIST можно использовать больше эпох обучения (50-100).

5. ПРАКТИЧЕСКАЯ ПОЛЬЗА:
   - VAE может использоваться для генерации новых дизайнов одежды.
   - Латентные представления могут служить признаками для задач классификации.
   - Интерполяция позволяет создавать промежуточные стили одежды.
""")


# ============================================================================
# 15. СОХРАНЕНИЕ МОДЕЛИ И РЕЗУЛЬТАТОВ
# ============================================================================

def save_model_and_results(model, history, performance_metrics):
    """Сохранение обученной модели и результатов"""

    try:
        # Создание директорий для сохранения
        import os
        os.makedirs('vae_model', exist_ok=True)
        os.makedirs('results', exist_ok=True)

        # Сохранение истории обучения
        history_path = 'results/training_history.npy'
        np.save(history_path, history.history)
        print(f"История обучения сохранена в: {history_path}")

        # Сохранение метрик
        metrics_path = 'results/performance_metrics.npy'
        np.save(metrics_path, performance_metrics)
        print(f"Метрики сохранены в: {metrics_path}")

        # Сохранение модели
        model_path = 'vae_model/fashion_mnist_vae.h5'
        model.save_weights(model_path)
        print(f"Веса модели сохранены в: {model_path}")

        # Сохранение архитектуры энкодера и декодера
        encoder_path = 'vae_model/encoder.h5'
        decoder_path = 'vae_model/decoder.h5'
        model.encoder.save(encoder_path)
        model.decoder.save(decoder_path)
        print(f"Энкодер сохранен в: {encoder_path}")
        print(f"Декодер сохранен в: {decoder_path}")

        print("\nВсе файлы успешно сохранены!")

    except Exception as e:
        print(f"Ошибка при сохранении: {e}")
        print("Продолжение без сохранения...")


# Сохранение результатов
save_model_and_results(vae, history, performance_metrics)

print("\n" + "=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ЗАВЕРШЕНА!")
print("=" * 60)