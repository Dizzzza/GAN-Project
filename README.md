# Экспериментальное исследование архитектур GAN

## Цель проекта

Сравнительный анализ трёх генеративных архитектур — **GAN**, **VAE** и **DCGAN** — на датасете текстур DTD.
Исследуются: качество генерации, устойчивость обучения, борьба с mode collapse.

---

## Описание архитектур

### GAN (Generative Adversarial Network)
- **Generator**: Linear → BatchNorm → ReLU → ConvTranspose2d × 3 → Tanh (выход 64×64)
- **Discriminator**: Conv2d × 3 → AdaptiveAvgPool2d → Linear(256, 1)
- **Loss**: Binary Cross-Entropy (BCEWithLogitsLoss)

### VAE (Variational Autoencoder)
- **Encoder**: Conv2d × 3 → Flatten → fc_mu / fc_logvar
- **Decoder**: Linear → ConvTranspose2d × 3 → Tanh (выход 128×128)
- **Loss**: MSE (reconstruction) + KL Divergence

### DCGAN (Deep Convolutional GAN) — основная архитектура
- **Generator**: Linear → BatchNorm → ReLU → ConvTranspose2d × 4 → Tanh (выход **128×128**)
- **Discriminator**: Conv2d × 3 → BatchNorm → LeakyReLU → Dropout2d → Flatten → Linear
- **Anti mode collapse**: Label Smoothing (real labels = 0.9)

### WGAN (Wasserstein GAN)
- **Generator**: идентичен DCGAN Generator
- **Critic**: Conv2d × 3 → InstanceNorm → LeakyReLU → Flatten → Linear
- **Loss**: Wasserstein distance (Earth Mover's Distance)
- **Ограничение Липшица**: weight clipping (±0.01)

---

## Датасет

**Describable Textures Dataset (DTD)**
- Источник: [Kaggle — jmexpert/describable-textures-dataset-dtd](https://www.kaggle.com/datasets/jmexpert/describable-textures-dataset-dtd)
- 5 640 изображений, 47 классов текстур
- Preprocessing: resize 128×128, normalize [−1, 1]

---

## Инструкция по запуску

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить ноутбук
jupyter notebook project.ipynb
```

Датасет загружается автоматически через `kagglehub` в первой ячейке.  
Для загрузки требуется настроенный Kaggle API (`~/.kaggle/kaggle.json`).

---

## Параметры обучения

| Параметр | GAN | VAE | DCGAN | WGAN |
|---|---|---|---|---|
| Эпохи | 10 | 10 | 10 | 10 |
| Batch size | 64 | 64 | 64 | 64 |
| Optimizer | Adam | Adam | Adam | RMSprop |
| Learning rate | 2e-4 | 1e-3 | 2e-4 | 5e-5 |
| Latent dim (z) | 100 | 100 | 100 | 100 |
| Image size | 64×64 | 128×128 | 128×128 | 128×128 |

**DCGAN / WGAN специфика:**
- `betas=(0.5, 0.999)` для Adam (рекомендация оригинальной статьи)
- WGAN: N_CRITIC=5 (critic обучается в 5× чаще генератора)
- WGAN: weight clipping = ±0.01

---

## Борьба с mode collapse

### Метод 1 — Label Smoothing (DCGAN)
Реальные метки заменяются с `1.0` на `0.9`:
```python
real_labels = torch.full((batch_size, 1), 0.9)
```
Это не позволяет дискриминатору стать слишком уверенным и обеспечивает стабильный градиент для генератора.

### Метод 2 — Wasserstein Loss (WGAN)
Расстояние Вассерштейна вместо BCE устраняет проблему исчезающего градиента:
```python
critic_loss = -(torch.mean(C(real)) - torch.mean(C(fake)))
generator_loss = -torch.mean(C(G(z)))
```
Weight clipping гарантирует условие Липшица критика.

---

## Эксперимент с гиперпараметрами

Сравниваем 3 значения learning rate для DCGAN (5 эпох каждый):

| LR | Результат |
|---|---|
| `1e-4` | Медленная, но стабильная сходимость |
| `2e-4` | Оптимальный баланс — рекомендованное значение |
| `5e-4` | Нестабильное обучение, риск дивергенции |

---

## Результаты генерации

Примеры сохранённых результатов в папке `results/`:

| Файл | Описание |
|---|---|
| `dcgan_epoch_N.png` | Генерация DCGAN на эпохе N |
| `wgan_epoch_N.png` | Генерация WGAN на эпохе N |
| `combined_losses.png` | Loss всех моделей по эпохам |
| `real_vs_fake.png` | Сравнение реальных и сгенерированных изображений |
| `lr_experiment.png` | Влияние learning rate на обучение |
| `diversity_comparison.png` | Diversity Score: анализ mode collapse |

---

## Структура проекта

```
GANS/
├── project.ipynb          # Основной ноутбук
├── requirements.txt       # Зависимости
├── README.md              # Документация
├── models/                # Сохранённые веса моделей
│   ├── basic_gan_generator.pth
│   ├── basic_gan_discriminator.pth
│   ├── vae.pth
│   ├── dcgan_generator.pth
│   ├── dcgan_discriminator.pth
│   ├── wgan_generator.pth
│   └── wgan_critic.pth
└── results/               # Результаты генерации
    ├── dcgan_epoch_*.png
    ├── wgan_epoch_*.png
    ├── combined_losses.png
    ├── real_vs_fake.png
    ├── lr_experiment.png
    └── diversity_comparison.png
```

---

## Метрика разнообразия (mode collapse detection)

**Diversity L2** — среднее попарное L2-расстояние между сгенерированными образцами:

```
diversity = mean( ||fake_i - fake_j||² )  для всех пар i < j
```

Высокое значение → модель генерирует разнообразные изображения (нет mode collapse).
