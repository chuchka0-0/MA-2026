"""
Спектральный анализ и ряды Лорана в задачах кибербезопасности.
Вариант 02 (variant_02.csv).

Из прошлой работы взяты: ряд трафика T[n] и аномальная частота k = 5.

Запуск: python main.py [путь_к_csv]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "variant_02.csv"
K_MAX = 50  # считаем гармоники k = 0..50
K_ANOM = 5  # аномальная частота из прошлой работы
R = 0.95  # радиус полюсов r, из интервала (0.8; 0.99)
N_HARMONICS = 5  # число гармоник в модели ряда Лорана

os.makedirs("task_2/results", exist_ok=True)

# ---------------------------------------------------------------
# 0. Исходный сигнал из прошлой работы
# ---------------------------------------------------------------
T = np.loadtxt(CSV_PATH, delimiter=",", skiprows=1, usecols=1)  # колонка traffic
N = len(T)
n = np.arange(N)
print(f"N = {N}, аномальная частота k = {K_ANOM} (период {N / K_ANOM:.0f} отсчётов)")

# ---------------------------------------------------------------
# 1. Коэффициенты Фурье a_k, b_k и амплитуды A_k
# ---------------------------------------------------------------
k = np.arange(K_MAX + 1)
a = np.array([2 / N * np.sum(T * np.cos(2 * np.pi * kk * n / N)) for kk in k])
b = np.array([2 / N * np.sum(T * np.sin(2 * np.pi * kk * n / N)) for kk in k])
A = np.sqrt(a**2 + b**2)  # амплитуда A_k

# ---------------------------------------------------------------
# 2. Комплексные коэффициенты ряда Лорана
#    c_0 = a_0 / 2,  c_k = (a_k - i*b_k) / 2  при k > 0
# ---------------------------------------------------------------
c = (a - 1j * b) / 2
c[0] = a[0] / 2

# Все коэффициенты k = 0..50: на экран и в файл
with open("task_2/results/coefficients.csv", "w", encoding="utf-8") as f:
    f.write("k,a_k,b_k,A_k,Re_c_k,Im_c_k,abs_c_k\n")
    print("\n k |   A_k   |  |c_k|  | c_k")
    for kk in k:
        print(f"{kk:2d} | {A[kk]:7.2f} | {abs(c[kk]):7.2f} | {c[kk]:.2f}")
        f.write(
            f"{kk},{a[kk]:.6f},{b[kk]:.6f},{A[kk]:.6f},"
            f"{c[kk].real:.6f},{c[kk].imag:.6f},{abs(c[kk]):.6f}\n"
        )
print("Для всех k = 0..50 |c_k| = A_k / 2:", np.allclose(abs(c), A / 2))

# ---------------------------------------------------------------
# 3. Комплексная модель трафика: c_0 и первые 5 гармоник
#    T_5(z) ≈ c_0 + сумма по k=1..5 от (c_k z^k + c_{-k} z^{-k})
#    Пара +k и -k даёт 2 * Re(c_k z^k).
# ---------------------------------------------------------------
model = np.full(N, c[0].real)
for kk in range(1, N_HARMONICS + 1):
    z_k = np.exp(2j * np.pi * kk * n / N)  # z^k
    model += 2 * (c[kk] * z_k).real

# Явная запись ряда с числовыми коэффициентами
terms = [f"T5(z) = {c[0].real:.2f}"]
for kk in range(1, N_HARMONICS + 1):
    terms.append(f"  + ({c[kk]:.2f}) z^{kk} + ({np.conj(c[kk]):.2f}) z^-{kk}")
series = "\n".join(terms) + "\nгде z = exp(2*pi*i*n/N)"
print("\n" + series)
with open("task_2/results/series.txt", "w", encoding="utf-8") as f:
    f.write(series + "\n")

rmse = np.sqrt(np.mean((T - model) ** 2))
print(f"\nМодель из {N_HARMONICS} гармоник: RMSE = {rmse:.2f}")

# ---------------------------------------------------------------
# 4. Синтез режекторного фильтра
#    w_0 = 2*pi*k_anom / N,  z_0 = e^{i*w_0}
#    нули:   z_0 и conj(z_0)
#    полюса: r*z_0 и r*conj(z_0)
#    H(z) = G * H_0(z) = G * (z - z_0)(z - conj(z_0)) / ((z - r*z_0)(z - r*conj(z_0)))
# --------------------------------------------------------------
w0 = 2 * np.pi * K_ANOM / N
z0 = np.exp(1j * w0)
zeros = np.array([z0, np.conj(z0)])
poles = R * zeros

num = np.poly(zeros).real  # z^2 - 2*cos(w_0)*z + 1
den = np.poly(poles).real  # z^2 - 2*r*cos(w_0)*z + r^2

# Нормировочный множитель G = 1 / H_0(1), чтобы H(1) = 1 (сохранение среднего уровня)
H0_1 = np.polyval(num, 1.0) / np.polyval(den, 1.0)
G = 1.0 / H0_1

print(
    "\nH(z) = {:.4f} * (z^2 {:+.4f} z {:+.4f}) / (z^2 {:+.4f} z {:+.4f})".format(
        G, num[1], num[2], den[1], den[2]
    )
)
print("Нули:  ", np.round(zeros, 4), " |z| =", np.round(abs(zeros), 3))
print("Полюса:", np.round(poles, 4), " |p| =", np.round(abs(poles), 3))
print("Фильтр устойчив (все |p| < 1):", bool(np.all(abs(poles) < 1)))


def H(z):
    """Нормированная передаточная функция фильтра H(z) = G * H_0(z)."""
    return G * (np.polyval(num, z) / np.polyval(den, z))


# ---------------------------------------------------------------
# 5. Нули и полюса на комплексной плоскости
# ---------------------------------------------------------------
phi = np.linspace(0, 2 * np.pi, 1441)
circle = np.exp(1j * phi)
VIEW_R, ZOOM_W = 1.25, 0.05
fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")

# область сходимости |z| > r
ax.add_patch(
    plt.Circle(
        (0, 0),
        VIEW_R,
        fc="plum",
        alpha=0.25,
        ec="none",
        zorder=0,
        label=f"область сходимости |z| > {R}",
    )
)
ax.add_patch(plt.Circle((0, 0), R, fc="white", ec="none", zorder=0))

for a_ in (ax, zoom):
    a_.plot(circle.real, circle.imag, "k", lw=1, label="|z| = 1")
    a_.plot(R * circle.real, R * circle.imag, "--", color="gray", label=f"|z| = {R}")
    a_.scatter(
        zeros.real, zeros.imag, s=90, facecolors="none", edgecolors="blue", label="нули"
    )
    a_.scatter(poles.real, poles.imag, s=65, marker="x", color="red", label="полюса")
    a_.axhline(0, color="gray", lw=0.5)
    a_.axvline(0, color="gray", lw=0.5)
    a_.set_aspect("equal")
    a_.set_xlabel("Re z")
    a_.set_ylabel("Im z")

ax.set(xlim=(-VIEW_R, VIEW_R), ylim=(-VIEW_R, VIEW_R), title="Нули и полюса H(z)")

z_top, p_top = zeros[0], poles[0]
zoom.set(
    xlim=(z_top.real - ZOOM_W, z_top.real + ZOOM_W),
    ylim=(z_top.imag - ZOOM_W, z_top.imag + ZOOM_W),
    title=f"Увеличение у пары k = {K_ANOM}",
)
zoom.annotate("z₀", (z_top.real, z_top.imag), xytext=(6, 6), textcoords="offset points")
zoom.annotate(
    "p₀", (p_top.real, p_top.imag), xytext=(-18, -14), textcoords="offset points"
)
zoom.annotate(
    "",
    xy=(p_top.real, p_top.imag),
    xytext=(z_top.real, z_top.imag),
    arrowprops={"arrowstyle": "<->", "shrinkA": 7, "shrinkB": 6, "lw": 0.8},
)
zoom.annotate(
    f"1 - r = {1 - R:.3f}",
    ((z_top.real + p_top.real) / 2, (z_top.imag + p_top.imag) / 2),
    xytext=(0, -20),
    textcoords="offset points",
    ha="center",
)

fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=5)
plt.savefig("task_2/results/zeros_poles.png", dpi=150)

# ---------------------------------------------------------------
# 6. Фильтрация ряда в частотной области
# ---------------------------------------------------------------
z_all = np.exp(2j * np.pi * np.arange(N) / N)  # точки z_k на единичной окружности
H_k = H(z_all)  # 1) H(z_k) для всех k = 0..N-1

X = np.fft.fft(T)  # 2) X_k — ДПФ исходного сигнала
Y = H_k * X  #    Y_k = H(z_k) * X_k

# 3) Обратное ДПФ: y[n] = Re[(1/N) * sum Y_k e^{2*pi*i*k*n/N}]
y = np.real(np.fft.ifft(Y))

amp_before = 2 * np.abs(X[: K_MAX + 1]) / N  # амплитуды A_k до фильтрации
amp_after = 2 * np.abs(Y[: K_MAX + 1]) / N  # амплитуды после фильтрации

print(
    f"\nАмплитуда на k={K_ANOM}: до = {amp_before[K_ANOM]:.2f}, "
    f"после = {amp_after[K_ANOM]:.6f}"
)
print(
    f"Средний уровень: до = {T.mean():.1f}, после = {y.mean():.1f} "
    f"(|H(1)| = {abs(H(1.0)):.2f})"
)
print(f"Максимум |H(z_k)| = {np.abs(H_k).max():.3f}")

# 4) Графики
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")

ax1.plot(n, T, color="plum", lw=0.9, label="исходный трафик T[n]")
ax1.plot(n, y, color="purple", lw=0.9, label="после фильтра y[n]")
ax1.set(xlabel="n", ylabel="traffic", title="Сигнал во времени")

ks = np.arange(1, K_MAX + 1)
ax2.plot(ks, amp_before[ks], ".-", color="hotpink", label="до фильтра")
ax2.plot(ks, amp_after[ks], ".-", color="purple", label="после фильтра")
ax2.axvline(K_ANOM, color="red", ls="--", label=f"k = {K_ANOM}")
ax2.set(xlabel="k", ylabel="амплитуда A_k", title="Спектр до и после фильтрации")

for a_ in (ax1, ax2):
    a_.grid(alpha=0.3)
    a_.legend(loc="upper right")
plt.savefig("task_2/results/filtering.png", dpi=300)
