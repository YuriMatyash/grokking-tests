import numpy as np

"""
    K1: normalized entropy of squared weights (N = number of entries).
"""
def weight_entropy(weights) -> float:
    w = np.asarray(weights, dtype=np.float64)
    energy = (w * w).ravel()
    total = energy.sum()
    if total == 0:
        return float("nan")
    if energy.size <= 1:
        return 0.0
    p = energy[energy > 0] / total
    return float(-np.sum(p * np.log(p)) / np.log(energy.size))

"""
    K2: entropy of normalized squared singular values (not normalized).
"""
def spectral_entropy(weights) -> float:

    w = np.asarray(weights, dtype=np.float64)
    sigma = np.linalg.svd(w, compute_uv=False)
    energy = sigma ** 2
    total = energy.sum()
    if total == 0:
        return float("nan")
    q = energy[energy > 0] / total
    return float(-np.sum(q * np.log(q)))

"""
    K3: exact entropy of squared-weight products over all dense input-output paths.
"""
def path_entropy(weight_matrices) -> float:
   
    matrices = [np.asarray(w, dtype=np.float64) for w in weight_matrices]
    if not matrices:
        raise ValueError("At least one weight matrix is required")
    for left, right in zip(matrices[:-1], matrices[1:]):
        if left.shape[0] != right.shape[1]:
            raise ValueError("Incompatible layer dimensions")

    weights_sum = np.ones(matrices[0].shape[1], dtype=np.float64)
    weighted_logs = np.zeros_like(weights_sum)
    for w in matrices:
        energy = w ** 2
        energy_log_energy = np.zeros_like(energy)
        nonzero = energy > 0
        energy_log_energy[nonzero] = energy[nonzero] * np.log(energy[nonzero])
        weighted_logs, weights_sum = (
            energy @ weighted_logs + energy_log_energy @ weights_sum,
            energy @ weights_sum,
        )

    total = weights_sum.sum()
    if total == 0:
        return float("nan")
    return float(max(0.0, np.log(total) - weighted_logs.sum() / total))

"""
    K4: entropy of normalized Fourier power |F_i|^2.
"""
def functional_spectral_entropy(fourier_spectrum) -> float:
    
    spectrum = np.asarray(fourier_spectrum)
    energy = (np.abs(spectrum) ** 2).ravel()
    total = energy.sum()
    if total == 0:
        return float("nan")
    p = energy[energy > 0] / total
    return float(-np.sum(p * np.log(p)))
