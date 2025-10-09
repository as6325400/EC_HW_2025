import numpy as np


def schwefel(X: np.ndarray) -> np.ndarray:
    """
    X: shape = (pop_size, N) 的族群矩陣
    回傳每個個體的 f(x)，shape = (pop_size,)
    """
    # 常數 418.98291 * N
    N = X.shape[1]
    const = 418.98291 * N
    # f(x) = const - sum_i x_i * sin(sqrt(|x_i|))
    term = X * np.sin(np.sqrt(np.abs(X)))
    fx = const - np.sum(term, axis=1)
    return fx  # 越小越好（最小化）
