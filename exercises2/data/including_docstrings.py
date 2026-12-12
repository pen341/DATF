from math import isfinite, sqrt


def summarize_measurements(
    readings: list[float],
    background: float = 0.0,
    scale: float = 1.0,
    max_abs_value: float | None = None,
) -> tuple[float, float, int]:
    """Summarize measurements after background correction and scaling.

    Non-finite readings are ignored. Each remaining reading is corrected by
    subtracting ``background`` and multiplying by ``scale``. If
    ``max_abs_value`` is given, corrected values whose absolute value is
    greater than this limit are ignored. The function then calculates the
    mean and population standard deviation of the saved values.

    Args:
        readings: Raw measurement values. At least one valid value must remain
            after filtering.
        background: Background level to subtract from each reading. Defaults
            to 0.0 and must be finite. It should use the same units as the raw
            readings.
        scale: Positive, finite multiplicative factor applied after background
            subtraction, defaults to 1.0.
        max_abs_value: Optional upper limit on the absolute value of each
            corrected and scaled measurement. Values with an absolute value
            greater than this limit are ignored. Defaults to None, meaning no
            magnitude-based filtering is applied.

    Returns:
        A tuple containing, in order, the mean of the saved values, their
        population standard deviation (using a divisor of the number of
        saved values), and the number of saved measurements.

    Raises:
        ValueError: If ``readings`` is empty.
        ValueError: If ``scale`` is not finite or is less than or equal to 0.
        ValueError: If ``background`` is not finite.
        ValueError: If ``max_abs_value`` is negative.
        ValueError: If no measurements remain after filtering out non-finite
            readings and values exceeding ``max_abs_value``.

    Example:
        >>> mean, std, count = summarize_measurements(
        ...     [10.0, 12.0, 14.0, float("nan")],
        ...     background=2.0,
        ...     scale=0.5,
        ...     max_abs_value=5.0,
        ... )
        >>> (mean, std, count)
        (4.5, 0.5, 2)
    """
    if not readings:
        raise ValueError("No measurements provided")

    if not isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive and finite")

    if not isfinite(background):
        raise ValueError("Background must be finite")

    if max_abs_value is not None and max_abs_value < 0:
        raise ValueError("Maximum value cannot be negative")

    processed = []

    for reading in readings:
        if not isfinite(reading):
            continue

        value = (reading - background) * scale

        if max_abs_value is not None and abs(value) > max_abs_value:
            continue

        processed.append(value)

    if not processed:
        raise ValueError("No valid measurements remaining")

    mean = sum(processed) / len(processed)

    variance = sum((value - mean) ** 2 for value in processed) / len(processed)

    return mean, sqrt(variance), len(processed)


def detect_signal_events(
    signal: list[float],
    threshold: float,
    min_hits: int = 2,
    max_gap: int = 0,
) -> list[tuple[int, int, float]]:
    """Find signal events made up of samples above a detection threshold.

    A sample is counted as a hit when its value is strictly greater than
    ``threshold``. Hits belong to the same event when they are consecutive or
    separated by no more than ``max_gap`` consecutive samples at or below the
    threshold. Only candidate events containing at least ``min_hits`` hits
    are returned. The peak of an event is the largest above-threshold sample
    in that event.

    Args:
        signal: Ordered signal measurements. Each position represents a
            sample index.
        threshold: Detection level. A sample is a hit only if its value is
            strictly greater than this value.
        min_hits: Minimum number of above-threshold samples required for an
            event to be included. Defaults to 2.
        max_gap: Maximum number of consecutive samples at or below the
            threshold that may separate hits while keeping them in the same
            event. Defaults to 0, so the first sample that is not above the
            threshold closes the current event.

    Returns:
        A list of ``(start, end, peak)`` tuples. ``start`` is the index of the
        first hit (inclusive), ``end`` is one position after the last hit
        (exclusive), and ``peak`` is the largest above-threshold value in the
        event. Candidate events with fewer than ``min_hits`` hits are left out.

    Raises:
        ValueError: If ``min_hits`` is less than 1.
        ValueError: If ``max_gap`` is negative.

    Example:
        >>> signal = [0.1, 1.2, 0.4, 1.4, 0.0]
        >>> detect_signal_events(
        ...     signal, threshold=1.0, min_hits=2, max_gap=1
        ... )
        [(1, 4, 1.4)]
    """
    if min_hits < 1:
        raise ValueError("min_hits must be positive")

    if max_gap < 0:
        raise ValueError("max_gap cannot be negative")

    events = []
    start = None
    last_hit = -1
    hits = 0
    peak = float("-inf")

    for i in range(len(signal)):

        if signal[i] > threshold:

            if start is None:
                start = i
                hits = 0
                peak = signal[i]

            hits += 1
            peak = max(peak, signal[i])
            last_hit = i

        elif start is not None and i - last_hit > max_gap:

            if hits >= min_hits:
                events.append((start, last_hit + 1, peak))

            start = None
            hits = 0
            peak = float("-inf")

    if start is not None and hits >= min_hits:
        events.append((start, last_hit + 1, peak))

    return events