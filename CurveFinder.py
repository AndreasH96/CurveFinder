"""
CurveFinder - Place points on a graph and find equations that fit them.

Click to place points, right-click to remove the nearest point.
The app fits multiple function types and shows the best match.
"""

import sys
import warnings
import numpy as np
from scipy.optimize import curve_fit
import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons

# ---------------------------------------------------------------------------
# Candidate function definitions
# ---------------------------------------------------------------------------

def poly_func(x, *coeffs):
    """Generic polynomial: c0 + c1*x + c2*x^2 + ..."""
    return sum(c * x**i for i, c in enumerate(coeffs))


def exponential_func(x, a, b, c):
    """a * exp(b * x) + c"""
    return a * np.exp(b * x) + c


def logarithmic_func(x, a, b):
    """a * ln(x) + b  (only valid for x > 0)"""
    return a * np.log(x) + b


def power_func(x, a, b, c):
    """a * x^b + c  (only valid for x > 0)"""
    return a * np.power(np.abs(x), b) + c


def sinusoidal_func(x, a, b, c, d):
    """a * sin(b * x + c) + d"""
    return a * np.sin(b * x + c) + d


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt(v, precision=4):
    """Format a number nicely, stripping trailing zeros."""
    s = f"{v:.{precision}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def poly_label(coeffs):
    """Return a human-readable polynomial string."""
    terms = []
    for i, c in enumerate(coeffs):
        if abs(c) < 1e-10:
            continue
        if i == 0:
            terms.append(_fmt(c))
        elif i == 1:
            terms.append(f"{_fmt(c)}x")
        else:
            terms.append(f"{_fmt(c)}x^{i}")
    if not terms:
        return "y = 0"
    return "y = " + " + ".join(terms).replace("+ -", "- ")


def exponential_label(a, b, c):
    return f"y = {_fmt(a)}*exp({_fmt(b)}*x) + {_fmt(c)}".replace("+ -", "- ")


def logarithmic_label(a, b):
    return f"y = {_fmt(a)}*ln(x) + {_fmt(b)}".replace("+ -", "- ")


def power_label(a, b, c):
    return f"y = {_fmt(a)}*x^{_fmt(b)} + {_fmt(c)}".replace("+ -", "- ")


def sinusoidal_label(a, b, c, d):
    return f"y = {_fmt(a)}*sin({_fmt(b)}*x + {_fmt(c)}) + {_fmt(d)}".replace("+ -", "- ")


# ---------------------------------------------------------------------------
# Fitting engine
# ---------------------------------------------------------------------------

def r_squared(y_actual, y_predicted):
    ss_res = np.sum((y_actual - y_predicted) ** 2)
    ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def try_fit(func, x, y, p0=None, bounds=(-np.inf, np.inf), maxfev=10000):
    """Attempt a curve_fit; return (params, r2) or None on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(func, x, y, p0=p0, bounds=bounds,
                                maxfev=maxfev, method="trf")
        y_pred = func(x, *popt)
        if not np.all(np.isfinite(y_pred)):
            return None
        return popt, r_squared(y, y_pred)
    except Exception:
        return None


def fit_all(x, y, mode="auto"):
    """
    Try many candidate functions and return the best fit.

    Returns (label_str, x_smooth, y_smooth, r2) or None.
    """
    results = []  # (adj_r2, r2, label, x_smooth, y_smooth)
    # Penalize complexity: 0.003 per parameter encourages simpler models
    COMPLEXITY_PENALTY = 0.003

    x_smooth = np.linspace(x.min(), x.max(), 500)

    # --- Polynomials (degree 1 through 7, capped at n-1) ---
    if mode in ("auto", "polynomial"):
        max_deg = min(7, len(x) - 1)
        for deg in range(1, max_deg + 1):
            coeffs = np.polyfit(x, y, deg)
            y_pred = np.polyval(coeffs, x)
            r2 = r_squared(y, y_pred)
            n_params = deg + 1
            adj_r2 = r2 - COMPLEXITY_PENALTY * n_params
            label = poly_label(list(reversed(coeffs)))
            ys = np.polyval(coeffs, x_smooth)
            results.append((adj_r2, r2, label, x_smooth, ys))

    # --- Exponential (3 params) ---
    if mode in ("auto", "exponential"):
        p0_exp = [1.0, 1.0, 0.0]
        res = try_fit(exponential_func, x, y, p0=p0_exp)
        if res:
            popt, r2 = res
            ys = exponential_func(x_smooth, *popt)
            if np.all(np.isfinite(ys)):
                adj_r2 = r2 - COMPLEXITY_PENALTY * 3
                results.append((adj_r2, r2, exponential_label(*popt), x_smooth, ys))

    # --- Logarithmic (2 params, needs x > 0) ---
    if mode in ("auto", "logarithmic"):
        mask = x > 0
        if np.sum(mask) >= 2:
            res = try_fit(logarithmic_func, x[mask], y[mask], p0=[1.0, 0.0])
            if res:
                popt, r2 = res
                xs_log = x_smooth[x_smooth > 0]
                ys = logarithmic_func(xs_log, *popt)
                if len(xs_log) > 0 and np.all(np.isfinite(ys)):
                    adj_r2 = r2 - COMPLEXITY_PENALTY * 2
                    results.append((adj_r2, r2, logarithmic_label(*popt), xs_log, ys))

    # --- Power (3 params, needs x > 0) ---
    if mode in ("auto", "power"):
        mask = x > 0
        if np.sum(mask) >= 3:
            res = try_fit(power_func, x[mask], y[mask], p0=[1.0, 2.0, 0.0])
            if res:
                popt, r2 = res
                xs_pow = x_smooth[x_smooth > 0]
                ys = power_func(xs_pow, *popt)
                if len(xs_pow) > 0 and np.all(np.isfinite(ys)):
                    adj_r2 = r2 - COMPLEXITY_PENALTY * 3
                    results.append((adj_r2, r2, power_label(*popt), xs_pow, ys))

    # --- Sinusoidal ---
    if mode in ("auto", "sinusoidal"):
        amp_guess = (y.max() - y.min()) / 2
        offset_guess = np.mean(y)
        # Try several frequency guesses to find the best sinusoidal fit
        best_sin = None
        # Use FFT on uniformly-resampled data to estimate dominant frequency
        freq_candidates = []
        if len(x) >= 4:
            x_uniform = np.linspace(x.min(), x.max(), max(len(x), 64))
            y_interp = np.interp(x_uniform, x, y)
            y_detrend = y_interp - np.mean(y_interp)
            fft_vals = np.abs(np.fft.rfft(y_detrend))
            dx = x_uniform[1] - x_uniform[0]
            freqs = np.fft.rfftfreq(len(x_uniform), d=dx)
            # Skip DC component, find peak frequency
            if len(fft_vals) > 1:
                peak_idx = np.argmax(fft_vals[1:]) + 1
                freq_candidates.append(2 * np.pi * freqs[peak_idx])
        # Also try some common guesses
        x_range = x.max() - x.min() if x.max() != x.min() else 1.0
        freq_candidates.extend([
            2 * np.pi / x_range,
            4 * np.pi / x_range,
            np.pi / x_range,
        ])
        for freq_guess in freq_candidates:
            for phase_guess in [0.0, np.pi / 4, np.pi / 2]:
                p0_sin = [amp_guess, freq_guess, phase_guess, offset_guess]
                res = try_fit(sinusoidal_func, x, y, p0=p0_sin)
                if res and (best_sin is None or res[1] > best_sin[1]):
                    best_sin = res
        if best_sin:
            popt, r2 = best_sin
            # Reject degenerate sinusoidal fits where the amplitude is
            # vastly larger than the data range (these are just local
            # linear/quadratic approximations masquerading as sines).
            data_range = y.max() - y.min() if y.max() != y.min() else 1.0
            if abs(popt[0]) < 10 * data_range:
                ys = sinusoidal_func(x_smooth, *popt)
                if np.all(np.isfinite(ys)):
                    adj_r2 = r2 - COMPLEXITY_PENALTY * 4
                    results.append((adj_r2, r2, sinusoidal_label(*popt), x_smooth, ys))

    if not results:
        return None

    # Pick the best by adjusted r2
    results.sort(key=lambda t: t[0], reverse=True)
    _, r2, label, xs, ys = results[0]
    return label, xs, ys, r2


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class CurveFinder:
    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(9, 6))
        plt.subplots_adjust(bottom=0.25, left=0.1, right=0.85)

        self.points_x = []
        self.points_y = []
        self.fit_mode = "auto"

        # Plot elements
        self.scatter = self.ax.plot([], [], "ko", markersize=8, zorder=5)[0]
        self.fit_line = self.ax.plot([], [], "r-", linewidth=2, zorder=3)[0]
        self.eq_text = self.ax.text(
            0.02, 0.98, "", transform=self.ax.transAxes,
            fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8),
        )
        self.eq_text.set_visible(False)

        self._setup_axes()

        # --- Buttons ---
        ax_find = plt.axes([0.15, 0.08, 0.2, 0.06])
        self.btn_find = Button(ax_find, "Find Equation", color="lightblue",
                               hovercolor="deepskyblue")
        self.btn_find.on_clicked(self._on_find)

        ax_clear = plt.axes([0.40, 0.08, 0.2, 0.06])
        self.btn_clear = Button(ax_clear, "Clear All", color="lightyellow",
                                hovercolor="khaki")
        self.btn_clear.on_clicked(self._on_clear)

        # --- Mode selector ---
        ax_radio = plt.axes([0.87, 0.30, 0.12, 0.40])
        ax_radio.set_title("Fit type", fontsize=9, pad=4)
        self.radio = RadioButtons(
            ax_radio,
            ("auto", "polynomial", "exponential", "logarithmic", "power", "sinusoidal"),
            active=0,
        )
        self.radio.on_clicked(self._on_mode)

        # --- Events ---
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

        self.fig.canvas.manager.set_window_title("CurveFinder")

    # ---- axis setup ----

    def _setup_axes(self):
        self.ax.set_xlim(-10, 10)
        self.ax.set_ylim(-10, 10)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.spines["left"].set_position("zero")
        self.ax.spines["bottom"].set_position("zero")
        self.ax.spines["right"].set_color("none")
        self.ax.spines["top"].set_color("none")
        self.ax.xaxis.set_ticks_position("bottom")
        self.ax.yaxis.set_ticks_position("left")
        self.ax.set_title("Click to place points  |  Right-click to remove nearest point")
        self.ax.grid(True, alpha=0.3)

    # ---- event handlers ----

    def _on_click(self, event):
        # Ignore clicks outside the main axes or on widgets
        if event.inaxes != self.ax:
            return

        if event.button == 1:  # left click – add point
            self.points_x.append(event.xdata)
            self.points_y.append(event.ydata)
        elif event.button == 3 and self.points_x:  # right click – remove nearest
            px = np.array(self.points_x)
            py = np.array(self.points_y)
            dists = (px - event.xdata) ** 2 + (py - event.ydata) ** 2
            idx = int(np.argmin(dists))
            self.points_x.pop(idx)
            self.points_y.pop(idx)

        self._refresh_scatter()

    def _on_find(self, event):
        if len(self.points_x) < 2:
            self.eq_text.set_text("Need at least 2 points!")
            self.eq_text.set_visible(True)
            self.fit_line.set_data([], [])
            self.fig.canvas.draw_idle()
            return

        x = np.array(self.points_x)
        y = np.array(self.points_y)

        # Sort by x for clean plotting
        order = np.argsort(x)
        x = x[order]
        y = y[order]

        result = fit_all(x, y, mode=self.fit_mode)
        if result is None:
            self.eq_text.set_text("Could not find a fit.")
            self.eq_text.set_visible(True)
            self.fit_line.set_data([], [])
        else:
            label, xs, ys, r2 = result
            self.fit_line.set_data(xs, ys)
            self.eq_text.set_text(f"{label}\nR² = {r2:.6f}")
            self.eq_text.set_visible(True)

            # Adjust axes to show all data and the fit curve
            all_x = np.concatenate([x, xs])
            all_y = np.concatenate([y, ys[np.isfinite(ys)]])
            margin_x = (all_x.max() - all_x.min()) * 0.15 + 0.5
            margin_y = (all_y.max() - all_y.min()) * 0.15 + 0.5
            self.ax.set_xlim(all_x.min() - margin_x, all_x.max() + margin_x)
            self.ax.set_ylim(all_y.min() - margin_y, all_y.max() + margin_y)

        self.fig.canvas.draw_idle()

    def _on_clear(self, event):
        self.points_x.clear()
        self.points_y.clear()
        self.scatter.set_data([], [])
        self.fit_line.set_data([], [])
        self.eq_text.set_visible(False)
        self._setup_axes()
        self.fig.canvas.draw_idle()

    def _on_mode(self, label):
        self.fit_mode = label

    # ---- helpers ----

    def _refresh_scatter(self):
        self.scatter.set_data(self.points_x, self.points_y)
        self.fig.canvas.draw_idle()

    def run(self):
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = CurveFinder()
    app.run()
