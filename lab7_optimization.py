"""
Лабораторная работа: Тема 7. Оптимизационные задачи (SciPy)
Включает решение трёх задач:
1. Линейное программирование (scipy.optimize.linprog)
2. Целочисленное программирование — задача о рюкзаке (scipy.optimize.milp)
3. Нелинейная оптимизация — портфель Марковица (scipy.optimize.minimize, SLSQP)
"""

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, minimize


def solve_task_1():
    """Задача 1: Линейное программирование (linprog)."""
    print("=" * 60)
    print("ЗАДАЧА 1. ЛИНЕЙНОЕ ПРОГРАММИРОВАНИЕ")
    print("=" * 60)

    # Целевая функция: максимизация 29*x1 + 45*x2 + 0*x3 + 0*x4
    # Сведение к минимизации: -(29*x1 + 45*x2)
    c = [-29, -45, 0, 0]

    # Ограничение-неравенство: x1 - x2 - 3*x3 <= 5
    A_ub = [[1, -1, -3, 0]]
    b_ub = [5]

    # Ограничения-равенства:
    # 2*x1 + 8*x2 + x3 = 60
    # 4*x1 + 4*x2 + x4 = 60
    A_eq = [
        [2, 8, 1, 0],
        [4, 4, 0, 1],
    ]
    b_eq = [60, 60]

    # Границы переменных
    bounds = [
        (0, None),   # x1 >= 0
        (0, 5),      # 0 <= x2 <= 5
        (0, 0.5),    # 0 <= x3 <= 0.5
        (-3, None),  # x4 >= -3
    ]

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    print(f"Статус решения: {res.message}")
    print(f"x1 = {res.x[0]:.6f}")
    print(f"x2 = {res.x[1]:.6f}")
    print(f"x3 = {res.x[2]:.6f}")
    print(f"x4 = {res.x[3]:.6f}")
    print(f"Максимальная прибыль: {-res.fun:.4f} ден. ед.\n")


def solve_task_2():
    """Задача 2: Целочисленное программирование — задача о рюкзаке (milp)."""
    print("=" * 60)
    print("ЗАДАЧА 2. ЦЕЛОЧИСЛЕННОЕ ПРОГРАММИРОВАНИЕ (РЮКЗАК)")
    print("=" * 60)

    weights = np.array([20, 30, 40, 25, 15, 35, 10, 45, 50, 20])
    values = np.array([40, 60, 70, 50, 30, 65, 20, 80, 90, 35])
    capacity = 100

    # Максимизация values -> минимизация -values
    c = -values
    # Ограничение на суммарный вес: weights @ x <= 100
    constraints = LinearConstraint(weights, -np.inf, capacity)
    # Бинарные переменные: integrality=1, bounds=[0, 1]
    integrality = np.ones_like(values)
    bounds = Bounds(0, 1)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    x_opt = np.round(res.x).astype(int)
    selected_indices = np.where(x_opt == 1)[0] + 1

    print(f"Статус решения: {res.message}")
    print(f"Бинарный вектор x: {x_opt.tolist()}")
    print(f"Выбранные предметы (номера 1..10): {selected_indices.tolist()}")
    print(f"Суммарный вес: {int(weights @ x_opt)} кг (из {capacity} кг)")
    print(f"Максимальная ценность: {int(-res.fun)}\n")


def solve_task_3():
    """Задача 3: Нелинейная оптимизация — портфель Марковица (SLSQP)."""
    print("=" * 60)
    print("ЗАДАЧА 3. ПОРТФЕЛЬ МАРКОВИЦА (SLSQP)")
    print("=" * 60)

    mu = np.array([0.10, 0.12, 0.15])
    sigma = np.array([
        [0.04, 0.01, 0.00],
        [0.01, 0.09, 0.02],
        [0.00, 0.02, 0.16],
    ])

    def portfolio_variance(w):
        return float(w.T @ sigma @ w)

    # Ограничения: sum(w) = 1 и mu^T @ w >= 0.12
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq", "fun": lambda w: mu.T @ w - 0.12},
    ]

    # Запрет коротких продаж: w_i >= 0
    bounds = [(0, None), (0, None), (0, None)]
    w0 = np.array([1 / 3, 1 / 3, 1 / 3])

    res = minimize(portfolio_variance, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w_opt = res.x

    print(f"Статус решения: {res.message}")
    print(f"Оптимальные веса: w1 = {w_opt[0]:.6f}, w2 = {w_opt[1]:.6f}, w3 = {w_opt[2]:.6f}")
    print(f"Сумма весов: {np.sum(w_opt):.6f}")
    print(f"Ожидаемая доходность портфеля: {mu.T @ w_opt:.6f}")
    print(f"Минимальная дисперсия: {res.fun:.6f}")
    print(f"Стандартное отклонение (риск): {np.sqrt(res.fun):.6f}\n")


if __name__ == "__main__":
    solve_task_1()
    solve_task_2()
    solve_task_3()
