"""Visualization utility functions: palettes, smoothing, aggregation."""

from typing import Any, Dict, List, Sequence

COLORS = {
    "primary": ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#795548", "#607D8B"],
    "comm": {
        "all_reduce": "#2196F3", "all_gather": "#4CAF50", "reduce_scatter": "#FF9800",
        "send": "#9C27B0", "recv": "#E91E63", "all_to_all": "#00BCD4",
    },
    "pipeline_fwd": ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A", "#00838F", "#AD1457", "#4E342E", "#37474F"],
    "pipeline_bwd": ["#64B5F6", "#81C784", "#FFB74D", "#CE93D8", "#4DD0E1", "#F48FB1", "#A1887F", "#90A4AE"],
    "scaling": {"ideal": "#BDBDBD", "strong": "#2196F3", "weak": "#F44336"},
}

STYLE = {"figsize": (12, 6), "dpi": 150, "title_size": 14, "label_size": 12, "tick_size": 10, "grid_alpha": 0.3}


def ema_smooth(values: Sequence[float], alpha: float = 0.1) -> List[float]:
    """Exponential moving average: s_t = alpha * x_t + (1 - alpha) * s_{t-1}."""
    if not values:
        return []
    smoothed = [float(values[0])]
    for v in values[1:]:
        smoothed.append(alpha * float(v) + (1 - alpha) * smoothed[-1])
    return smoothed


def moving_average(values: Sequence[float], window: int = 10) -> List[float]:
    """Simple moving average with expanding window for initial elements."""
    if not values:
        return []
    window = max(1, window)
    result, cumsum = [], 0.0
    for i, v in enumerate(values):
        cumsum += float(v)
        if i >= window:
            cumsum -= float(values[i - window])
            result.append(cumsum / window)
        else:
            result.append(cumsum / (i + 1))
    return result


def extract_metric(log: List[Dict[str, Any]], key: str, default: float = 0.0) -> List[float]:
    """Extract a single metric from a list of step dictionaries."""
    return [float(m.get(key, default)) for m in log]


def format_number(value: float) -> str:
    """Format number with K/M/B suffix."""
    abs_val = abs(value)
    if abs_val >= 1e9:
        return f"{value / 1e9:.1f}B"
    if abs_val >= 1e6:
        return f"{value / 1e6:.1f}M"
    if abs_val >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{value:.2f}"
