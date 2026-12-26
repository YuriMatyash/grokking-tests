import numpy as np


"""
    C1: activation-region transitions per unit path length.

    activation_patterns: (ordered_path_points, total_ReLU_neurons) Boolean array. A transition is counted if one or more ReLU states flip between samples.
"""
def folding_density(activation_patterns, path_length) -> float:
    patterns = np.asarray(activation_patterns, dtype=bool)
    if patterns.ndim != 2 or patterns.shape[0] < 2:
        raise ValueError("Expected [path_points, ReLU_neurons]")
    if path_length <= 0:
        raise ValueError("Path length must be positive")
    transitions = np.any(patterns[1:] != patterns[:-1], axis=1)
    return float(np.count_nonzero(transitions) / path_length)

"""
    C2: mean |f(x+e)-2f(x)+f(x-e)|/e^2 along uniformly spaced path.

    output_values: [path_points] scalar, or [path_points, output_dimensions]. spacing: Euclidean distance e between successive path points. For vector outputs the absolute value is replaced by the L2 norm.
"""
def folding_intensity(output_values, spacing) -> float:
    values = np.asarray(output_values, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[0] < 3:
        raise ValueError("Expected [path_points] or [path_points, outputs]")
    if spacing <= 0:
        raise ValueError("Spacing must be positive")
    second = (values[2:] - 2 * values[1:-1] + values[:-2]) / spacing**2
    magnitudes = np.abs(second) if values.ndim == 1 else np.linalg.norm(second, axis=1)
    return float(magnitudes.mean())

"""
    C3 candidate: spectral entropy of a 1-D folding signal.

    This takes the FFT power spectrum of a signal supplied by the controller (e.g. ReLU transitionsper segment). Lower values mean more concentrated spectral power.
"""
def folding_regularity(fold_signal) -> float:
    signal = np.asarray(fold_signal, dtype=np.float64)
    if signal.ndim != 1 or signal.size < 2:
        raise ValueError("Expected a 1-D signal with at least 2 samples")
    energy = np.abs(np.fft.fft(signal)) ** 2
    total = energy.sum()
    if total == 0:
        return float("nan")
    p = energy[energy > 0] / total
    return float(-np.sum(p * np.log(p)))
