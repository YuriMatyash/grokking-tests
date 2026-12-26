import numpy as np

# H1: mean predictive entropy over inputs; probabilities [N, classes].
def output_entropy(probabilities) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("Expected probabilities [inputs, classes]")
    terms = np.zeros_like(p)
    nonzero = p > 0
    terms[nonzero] = p[nonzero] * np.log(p[nonzero])
    return float(-terms.sum(axis=1).mean())

# H2: entropy of residual r = (predicted_class - true_class) mod 97.
def residual_entropy(predictions, labels, modulus=97) -> float:
    predicted = np.asarray(predictions, dtype=np.int64).ravel()
    true = np.asarray(labels, dtype=np.int64).ravel()
    residuals = (predicted - true) % modulus
    counts = np.bincount(residuals, minlength=modulus)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log(p)))

# H3: mean -log p(true_class | input); probabilities [N, classes].
def cross_entropy(probabilities, labels) -> float:
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).ravel()
    target_probabilities = p[np.arange(len(y)), y]
    return float(-np.log(target_probabilities).mean())

# H4: max_s Pr[(prediction+s) mod modulus = true_label].
def shifted_accuracy(predictions, labels, modulus=97) -> float:
    predicted = np.asarray(predictions, dtype=np.int64).ravel()
    true = np.asarray(labels, dtype=np.int64).ravel()
    residuals = (predicted - true) % modulus
    return float(np.bincount(residuals, minlength=modulus).max() / len(true))
