"""TU-ARS equation reference: manuscript Eqs. (13)–(14), §4.2.3.

New equation transcription, not an archived experiment artifact. Absolute
calibrated gains are intentionally not invented. All coefficients must be
supplied by the caller. The manuscript does not establish collision freedom.
"""
from math import isfinite


def acceleration(spacing: float, relative_speed: float, *, critical_spacing: float,
                 closing_gain: float, opening_gain: float,
                 compressed_gain: float, recovery_gain: float) -> float:
    """Return acceleration with relative_speed = leader_speed - follower_speed.

    The equation is singular at zero spacing; this reference rejects a
    nonpositive gap instead of adding an unreported clipping rule.
    """
    values = (spacing, relative_speed, critical_spacing, closing_gain,
              opening_gain, compressed_gain, recovery_gain)
    if not all(isfinite(x) for x in values) or spacing <= 0:
        raise ValueError('TU-ARS requires finite inputs and positive spacing')
    k = closing_gain if relative_speed < 0 else opening_gain
    a = compressed_gain if spacing < critical_spacing else recovery_gain
    return (k * relative_speed + a * (spacing - critical_spacing)) / spacing
