"""TU topology allocation reference: manuscript Eq. (18), §4.5.1.

New equation transcription. This function returns the green-allocation ratio
only; it is not a complete signal controller or an archived simulation artifact.
"""
from math import isfinite


def green_ratio(distance_class: float, degree_descriptor: float) -> float:
    """Apply the reported coefficients (r0, alpha, beta, gamma).

    The caller must construct distance/degree descriptors using the study's
    network semantics. This reference does not infer them from a new network.
    """
    if (not isfinite(distance_class) or not isfinite(degree_descriptor)
            or min(distance_class, degree_descriptor) < 0):
        raise ValueError('Network descriptors must be finite and nonnegative')
    return (0.50 + 0.05 * (distance_class <= 2)
            + (distance_class <= 1) * (0.05 + 0.10 * (degree_descriptor >= 2)))
