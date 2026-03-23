import numpy as np


if __name__ == "__main__":
    a = np.ones((50, 50))
    print(np.linalg.matrix_rank(a))

    eps = np.random.random() * 10**(-12)
    print(np.linalg.matrix_rank(a + eps * np.random.random((50, 50))))
    print(np.linalg.matrix_rank(a + eps * np.eye(50)))