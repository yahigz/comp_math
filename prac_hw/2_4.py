import numpy as np

def modified_gram_schmidt(A):
    m, n  = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.copy()

    for i in range(n):
        norm = 0
        for k in range(m):
            norm += V[k, i] ** 2
        R[i, i] = np.sqrt(norm)
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            sum = 0
            for k in range(m):
                sum += Q[k, i] * V[k, j]
            R[i, j] = sum
            V[:, j] -= R[i, j] * Q[:, i]

    return Q, R

def back_substitution(A, b):
    n = len(b)
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        sum = 0
        for j in range(i + 1, n):
            sum += A[i, j] * x[j]
        x[i] = (b[i] - sum) / A[i, i]   
    
    return x

def solve_least_squares(A, b):
    """
    Решение системы Ax = b методом наименьших квадратов (МНК) 
    с использованием QR-разложения.
    
    Args:
        A: матрица размером m x n (m >= n)
        b: вектор размером m
    
    Returns:
        Q: ортогональная матрица (m x n)
        R: верхняя треугольная матрица (n x n)
        x: вектор решения (n,)
    """
    Q, R = modified_gram_schmidt(A)
    qt_b = np.dot(Q.T, b)
    x = back_substitution(R, qt_b)
    
    return Q, R, x

if __name__ == "__main__":
    print("=" * 60)
    print("(a) Квадратная невырожденная матрица")
    print("=" * 60)
    A_square = np.array([[1.0, 1.0, 0.0, 1.0, 2.0],
                         [1.0, 0.0, 1.0, 2.0, 1.0],
                         [0.0, 1.0, 1.0, 1.0, 1.0],
                         [2.0, 1.0, 0.0, 1.0, 0.0],
                         [1.0, 1.0, 1.0, 0.0, 2.0]])
    b_square = np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    
    Q, R, x_qr = solve_least_squares(A_square, b_square)
    x_numpy = np.linalg.solve(A_square, b_square)
    
    error_square = np.linalg.norm(x_qr - x_numpy)
    print(f"Решение наш метод (QR): {x_qr}")
    print(f"Решение numpy.linalg.solve: {x_numpy}")
    print(f"Норма разницы решений: {error_square}")
    
    residual_qr = np.linalg.norm(A_square @ x_qr - b_square)
    residual_numpy = np.linalg.norm(A_square @ x_numpy - b_square)
    print(f"Невязка наш метод: {residual_qr}")
    print(f"Невязка numpy: {residual_numpy}")
    
    print("\n" + "=" * 60)
    print("(b) Прямоугольная матрица (m > n) с линейно независимыми столбцами")
    print("=" * 60)
    A_rect = np.array([[1.0, 0.0, 1.0, 0.0],
                       [1.0, 1.0, 0.0, 1.0],
                       [0.0, 1.0, 1.0, 1.0],
                       [1.0, 1.0, 1.0, 0.0],
                       [2.0, 0.0, 1.0, 2.0],
                       [1.0, 2.0, 0.0, 1.0],
                       [0.0, 1.0, 2.0, 1.0]])
    b_rect = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    
    Q, R, x_qr = solve_least_squares(A_rect, b_rect)
    x_numpy, residuals, rank, s = np.linalg.lstsq(A_rect, b_rect, rcond=None)
    
    error_rect = np.linalg.norm(x_qr - x_numpy)
    print(f"Решение наш метод (QR): {x_qr}")
    print(f"Решение numpy.linalg.lstsq: {x_numpy}")
    print(f"Норма разницы решений: {error_rect}")
    
    residual_qr = np.linalg.norm(A_rect @ x_qr - b_rect)
    residual_numpy = np.linalg.norm(A_rect @ x_numpy - b_rect)
    print(f"Норма невязки наш метод: {residual_qr}")
    print(f"Норма невязки numpy: {residual_numpy}")
    