"""
Спектральный анализ и ряды Лорана в задачах кибербезопасности.
Вариант 02 (variant_02.csv).

Из прошлой работы взято: сигнал T[n] и аномальная частота k = 5.

Запуск: python main.py [путь_к_csv]
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "variant_02.csv"
K_MAX = 50       # считаем k = 0..50
K_ANOM = 5       # аномальная частота из прошлой работы
R = 0.99         # радиус полюсов (близко к 1, чтобы вырез был узким и не портил шум)
N_HARMONICS = 5  # сколько гармоник оставляем в модели

os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------
# 0. Исходный сигнал из прошлой работы
# ---------------------------------------------------------------
T = np.loadtxt(CSV_PATH, delimiter=",", skiprows=1, usecols=1)  # колонка traffic
N = len(T)
n = np.arange(N)
print(f"N = {N}, аномальная частота k = {K_ANOM} (период {N / K_ANOM:.0f} отсчётов)")

# ---------------------------------------------------------------
# 1. Коэффициенты a_k, b_k (как в прошлой работе)
# ---------------------------------------------------------------
k = np.arange(K_MAX + 1)
a = np.array([2 / N * np.sum(T * np.cos(2 * np.pi * kk * n / N)) for kk in k])
b = np.array([2 / N * np.sum(T * np.sin(2 * np.pi * kk * n / N)) for kk in k])
A = np.sqrt(a**2 + b**2)  # амплитуда A_k

# ---------------------------------------------------------------
# 2. Комплексные коэффициенты ряда Лорана
#    c_0 = a_0/2,  c_k = (a_k - i*b_k)/2  при k > 0
# ---------------------------------------------------------------
c = (a - 1j * b) / 2
c[0] = a[0] / 2

print("\n k |   A_k   |  |c_k|  | A_k/2")
for kk in [0, 1, 2, 3, 4, K_ANOM, 6, 7]:
    print(f"{kk:2d} | {A[kk]:7.2f} | {abs(c[kk]):7.2f} | {A[kk] / 2:7.2f}")
print("Для k >= 1 везде |c_k| = A_k / 2:",
      np.allclose(abs(c[1:]), A[1:] / 2))

# ---------------------------------------------------------------
# 3. Комплексная модель трафика: c_0 + первые 5 гармоник
#    T(t) ≈ c_0 + сумма по k=1..5 от (c_k z^k + c_{-k} z^{-k})
#    Пара +k и -k даёт 2 * Re(c_k z^k).
# ---------------------------------------------------------------
model = np.full(N, c[0].real)
for kk in range(1, N_HARMONICS + 1):
    z_k = np.exp(2j * np.pi * kk * n / N)  # z^k
    model += 2 * (c[kk] * z_k).real

rmse = np.sqrt(np.mean((T - model) ** 2))
print(f"\nМодель из {N_HARMONICS} гармоник: RMSE = {rmse:.2f}")

plt.figure(figsize=(12, 4))
plt.plot(n, T, color="plum", lw=0.9, label="трафик T[n]")
plt.plot(n, model, color="purple", lw=2, label=f"ряд Лорана ({N_HARMONICS} гармоник)")
plt.xlabel("n")
plt.ylabel("traffic")
plt.title("Комплексная модель трафика")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/laurent_model.png", dpi=150)

# ---------------------------------------------------------------
# 4. Фильтр: нуль на аномальной частоте + полюса внутри круга
#    z0 = e^{i*2*pi*k_anom/N}
#    нули:   z0 и z0*
#    полюса: R*z0 и R*z0*
#    H(z) = norm * (z - z0)(z - z0*) / ((z - R*z0)(z - R*z0*))
# ---------------------------------------------------------------
z0 = np.exp(2j * np.pi * K_ANOM / N)
zeros = np.array([z0, np.conj(z0)])
poles = R * zeros

num = np.poly(zeros).real  # z^2 - 2cos(w0)*z + 1
den = np.poly(poles).real  # z^2 - 2R*cos(w0)*z + R^2

# Нормировочный множитель, чтобы |H(1)| = 1 (сохраняем средний уровень сигнала)
gain_dc = np.polyval(num, 1.0) / np.polyval(den, 1.0)

print("\nH(z) = {:.4f} * (z^2 {:+.4f} z {:+.4f}) / (z^2 {:+.4f} z {:+.4f})".format(
    1.0 / gain_dc, num[1], num[2], den[1], den[2]))
print("Нули:  ", np.round(zeros, 4), " |z| =", np.round(abs(zeros), 3))
print("Полюса:", np.round(poles, 4), " |p| =", np.round(abs(poles), 3))
print("Фильтр устойчив (все |p| < 1):", bool(np.all(abs(poles) < 1)))


def H(z):
    """Нормированная передаточная функция фильтра (|H(1)| = 1)."""
    return (np.polyval(num, z) / np.polyval(den, z)) / gain_dc


# ---------------------------------------------------------------
# 5. Нули и полюса на комплексной плоскости
# ---------------------------------------------------------------
phi = np.linspace(0, 2 * np.pi, 400)
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a_ in ax:
    a_.plot(np.cos(phi), np.sin(phi), "k--", label="единичная окружность")
    a_.scatter(zeros.real, zeros.imag, s=80, facecolors="none",
               edgecolors="blue", label="нули")
    a_.scatter(poles.real, poles.imag, s=80, marker="x", color="red",
               label="полюса")
    a_.axhline(0, color="gray", lw=0.5)
    a_.axvline(0, color="gray", lw=0.5)
    a_.set_aspect("equal")
ax[0].set_title("Нули и полюса фильтра")
ax[0].legend(loc="lower left", fontsize=8)
ax[1].set_xlim(0.85, 1.05)   # приближение: нули и полюса стоят очень близко
ax[1].set_ylim(-0.1, 0.1)
ax[1].set_title("Приближение возле z = 1")
plt.tight_layout()
plt.savefig("results/zeros_poles.png", dpi=150)

# ---------------------------------------------------------------
# 6. Применяем фильтр к сигналу
# ---------------------------------------------------------------
z_all = np.exp(2j * np.pi * np.arange(N) / N)  # точки z_k на окружности
H_k = H(z_all)                                 # 1) H(z) для всех k

X = np.fft.fft(T)                              # 2) X[z] - ДПФ сигнала
Y = H_k * X                                    #    Y[z] = H[z] * X[z]

# 3) Обратное преобразование: y[n] = (1/N) * sum Y[k] e^{i2pi kn/N}
#    np.fft.ifft уже делит на N. Берём действительную часть.
y = np.real(np.fft.ifft(Y))

amp_before = 2 * np.abs(X[:K_MAX + 1]) / N     # амплитуды до фильтра
amp_after = 2 * np.abs(Y[:K_MAX + 1]) / N      # амплитуды после фильтра

print(f"\nАмплитуда на k={K_ANOM}: до = {amp_before[K_ANOM]:.2f}, "
      f"после = {amp_after[K_ANOM]:.6f}")
print(f"Средний уровень: до = {T.mean():.1f}, после = {y.mean():.1f} "
      f"(|H(1)| = {abs(H(1.0)):.2f})")

# 4) Графики
fig, ax = plt.subplots(3, 1, figsize=(12, 10))

ax[0].plot(n, T, color="plum", lw=0.9, label="исходный трафик T[n]")
ax[0].plot(n, y, color="purple", lw=1.5, label="после фильтра y[n]")
ax[0].set_xlabel("n")
ax[0].legend()
ax[0].set_title("Сигнал во времени")

ks = np.arange(1, K_MAX + 1)
ax[1].bar(ks - 0.2, amp_before[1:], width=0.4, color="pink", label="до фильтра")
ax[1].bar(ks + 0.2, amp_after[1:], width=0.4, color="purple", label="после фильтра")
ax[1].set_xlabel("k")
ax[1].set_ylabel("амплитуда")
ax[1].legend()
ax[1].set_title(f"Спектр: аномалия k = {K_ANOM} исчезла")

ax[2].plot(np.arange(N // 2), np.abs(H_k[:N // 2]), color="purple")
ax[2].axvline(K_ANOM, color="red", ls="--", label=f"k = {K_ANOM}")
ax[2].set_xlim(0, 50)
ax[2].set_xlabel("k")
ax[2].set_ylabel("|H(z_k)|")
ax[2].set_title("Амплитудная характеристика фильтра")
ax[2].legend()

for a_ in ax:
    a_.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/filtering.png", dpi=150)
plt.show()