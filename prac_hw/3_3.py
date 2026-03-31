import time

import matplotlib.pyplot as plt
import numpy as np
from numba import jit


@jit(nopython=True)
def residual_norm(A, x, b):
	n = A.shape[0]
	total = 0.0
	for i in range(n):
		ax_i = 0.0
		for j in range(n):
			ax_i += A[i, j] * x[j]
		diff = ax_i - b[i]
		total += diff * diff
	return np.sqrt(total)


@jit(nopython=True)
def gauss_seidel(A, b, max_iter=10_000, tol=1e-10):
	n = A.shape[0]
	x = np.zeros(n)
	residuals = np.empty(max_iter)

	for it in range(max_iter):
		for i in range(n):
			sum_left = 0.0
			for j in range(i):
				sum_left += A[i, j] * x[j]

			sum_right = 0.0
			for j in range(i + 1, n):
				sum_right += A[i, j] * x[j]

			x[i] = (b[i] - sum_left - sum_right) / A[i, i]

		r_norm = residual_norm(A, x, b)
		residuals[it] = r_norm
		if r_norm < tol:
			return x, residuals[: it + 1]

	return x, residuals


def create_spd_tridiagonal(n):
	A = np.zeros((n, n), dtype=float)
	for i in range(n):
		A[i, i] = 2.0
		if i > 0:
			A[i, i - 1] = -1.0
		if i < n - 1:
			A[i, i + 1] = -1.0
	return A


def run_experiment(n=150, max_iter=20_000, tol=1e-10):
	A = create_spd_tridiagonal(n)
	x_true = np.ones(n)
	b = np.zeros(n)

	for i in range(n):
		acc = 0.0
		for j in range(n):
			acc += A[i, j] * x_true[j]
		b[i] = acc

	_ = gauss_seidel(A, b, max_iter=1, tol=0.0)

	start_custom = time.perf_counter()
	x_approx, residuals = gauss_seidel(A, b, max_iter=max_iter, tol=tol)
	time_custom = time.perf_counter() - start_custom

	start_exact = time.perf_counter()
	x_exact = np.linalg.solve(A, b)
	time_exact = time.perf_counter() - start_exact

	error = np.linalg.norm(x_approx - x_exact)
	iterations = len(residuals)

	print(f"Размер системы n = {n}")
	print(f"Число итераций: {iterations}")
	print(f"Точная ошибка ||x_k - x_*||_2: {error:.6e}")
	print(f"Время np.linalg.solve: {time_exact:.6f} c")
	print(f"Время gauss_seidel: {time_custom:.6f} c")

	plt.figure(figsize=(9, 5))
	plt.plot(np.arange(1, iterations + 1), np.log10(residuals + 1e-300), linewidth=1.5)
	plt.xlabel("Номер итерации")
	plt.ylabel("log10(||r_k||_2)")
	plt.title("Сходимость метода Зейделя")
	plt.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	A = np.array([[10, 1, 1], [2, 10, 1], [2, 2, 10]], dtype=float)
	b = np.array([12, 13, 14], dtype=float)
	x_approx, residuals = gauss_seidel(A, b, max_iter=1000, tol=1e-4)
	print("Приближенное решение:", x_approx)
	print("Остатки по итерациям:", residuals[: len(residuals) - 1])
	# run_experiment(n=150, max_iter=10_000, tol=1e-10)
