# CurveFinder

Place points on a graph and find the equation that fits them.

## Usage

```bash
pip install -r requirements.txt
python CurveFinder.py
```

- **Left-click** on the graph to place a point
- **Right-click** to remove the nearest point
- Click **Find Equation** to fit a curve through your points
- Click **Clear All** to start over

## Supported function types

| Type | Form |
|------|------|
| Polynomial | c₀ + c₁x + c₂x² + ... (degree 1–7) |
| Exponential | a·eᵇˣ + c |
| Logarithmic | a·ln(x) + b |
| Power | a·xᵇ + c |
| Sinusoidal | a·sin(bx + c) + d |

In **auto** mode (default), all types are tried and the best fit is selected based on R² with a slight preference for simpler models. You can also force a specific type using the radio buttons on the right.

## Requirements

- Python 3.8+
- NumPy
- SciPy
- Matplotlib (with Tk backend)
