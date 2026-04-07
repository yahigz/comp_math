import matplotlib.pyplot as plt
import numpy as np


def divided_differences(x_nodes: np.ndarray, y_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Return the divided-difference table and Newton coefficients."""
	x_nodes = np.asarray(x_nodes, dtype=float)
	y_nodes = np.asarray(y_nodes, dtype=float)

	n = x_nodes.size
	table = np.zeros((n, n), dtype=float)
	table[:, 0] = y_nodes

	for order in range(1, n):
		for row in range(n - order):
			numerator = table[row + 1, order - 1] - table[row, order - 1]
			denominator = x_nodes[row + order] - x_nodes[row]
			table[row, order] = numerator / denominator

	return table, table[0].copy()


def evaluate_newton(
	coefficients: np.ndarray,
	x_nodes: np.ndarray,
	x_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
	"""Evaluate the Newton polynomial and its derivative at the given points."""
	coefficients = np.asarray(coefficients, dtype=float)
	x_nodes = np.asarray(x_nodes, dtype=float)
	x_values = np.asarray(x_values, dtype=float)

	scalar_input = x_values.ndim == 0
	x_values = np.atleast_1d(x_values)
	values = np.empty_like(x_values, dtype=float)
	derivatives = np.empty_like(x_values, dtype=float)

	for index, x in enumerate(x_values):
		polynomial_value = coefficients[-1]
		polynomial_derivative = 0.0
		for k in range(coefficients.size - 2, -1, -1):
			shift = x - x_nodes[k]
			polynomial_derivative = polynomial_derivative * shift + polynomial_value
			polynomial_value = polynomial_value * shift + coefficients[k]
		values[index] = polynomial_value
		derivatives[index] = polynomial_derivative

	if scalar_input:
		return values[0], derivatives[0]
	return values, derivatives


def make_uniform_nodes(left: float, right: float, count: int) -> np.ndarray:
	return np.linspace(left, right, count)


def make_chebyshev_nodes(left: float, right: float, count: int) -> np.ndarray:
	k = np.arange(count, dtype=float)
	chebyshev = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * count))
	return np.sort(0.5 * (left + right) + 0.5 * (right - left) * chebyshev)


def runge_function(x: np.ndarray) -> np.ndarray:
	return 1.0 / (1.0 + 25.0 * x**2)


def runge_derivative(x: np.ndarray) -> np.ndarray:
	return -50.0 * x / (1.0 + 25.0 * x**2) ** 2


def build_interpolant(x_nodes: np.ndarray, y_nodes: np.ndarray, x_plot: np.ndarray):
	table, coefficients = divided_differences(x_nodes, y_nodes)
	values, derivatives = evaluate_newton(coefficients, x_nodes, x_plot)
	return table, coefficients, values, derivatives


def plot_comparison(
	x_plot: np.ndarray,
	function_values: np.ndarray,
	interpolants: dict[str, dict[str, np.ndarray]],
	x_label: str,
	window_title: str,
	y_label: str,
	show_nodes: bool = False,
) -> None:
	fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
	fig.suptitle(window_title)

	for axis, (label, data) in zip(axes, interpolants.items(), strict=True):
		axis.plot(x_plot, function_values, color="black", linewidth=2.0, label="f(x)")
		axis.plot(x_plot, data["values"], color="tab:orange", linewidth=1.8, label="P_n(x)")
		if show_nodes:
			axis.scatter(data["nodes"], data["node_values"], color="tab:blue", s=28, zorder=3, label="nodes")
		axis.set_title(label)
		axis.set_xlabel(x_label)
		axis.set_ylabel(y_label)
		axis.grid(True, alpha=0.3)
		axis.legend(loc="best")

	fig.tight_layout()


def demo() -> None:
	left, right = -1.0, 1.0
	n_nodes = 15
	x_plot = np.linspace(left, right, 2000)
	function_values = runge_function(x_plot)
	function_derivative_values = runge_derivative(x_plot)

	node_sets = {
		"Uniform nodes": make_uniform_nodes(left, right, n_nodes),
		"Chebyshev nodes": make_chebyshev_nodes(left, right, n_nodes),
	}

	interpolants: dict[str, dict[str, np.ndarray]] = {}
	for label, nodes in node_sets.items():
		node_values = runge_function(nodes)
		_, coefficients, values, derivatives = build_interpolant(nodes, node_values, x_plot)
		interpolants[label] = {
			"nodes": nodes,
			"node_values": node_values,
			"coefficients": coefficients,
			"values": values,
			"derivatives": derivatives,
		}

	fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
	fig.suptitle("Interpolation on uniform and Chebyshev nodes")

	column_titles = list(interpolants.keys())
	for col, (label, data) in enumerate(interpolants.items()):
		function_error = np.max(np.abs(data["values"] - function_values))
		derivative_error = np.max(np.abs(data["derivatives"] - function_derivative_values))
		function_text = f"max |f - P_n| = {function_error:.2e}"
		derivative_text = f"max |f' - P_n'| = {derivative_error:.2e}"

		axes[0, col].plot(x_plot, function_values, color="black", linewidth=2.0, label="f(x)")
		axes[0, col].plot(x_plot, data["values"], color="tab:orange", linewidth=1.8, label="P_n(x)")
		axes[0, col].scatter(data["nodes"], data["node_values"], color="tab:blue", s=28, zorder=3, label="nodes")
		axes[0, col].set_title(label)
		axes[0, col].set_ylabel("f(x)")
		axes[0, col].grid(True, alpha=0.3)
		axes[0, col].legend(loc="best")
		axes[0, col].text(
			0.02,
			0.95,
			function_text,
			transform=axes[0, col].transAxes,
			va="top",
			ha="left",
			bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
		)

		axes[1, col].plot(x_plot, function_derivative_values, color="black", linewidth=2.0, label="f'(x)")
		axes[1, col].plot(x_plot, data["derivatives"], color="tab:green", linewidth=1.8, label="P_n'(x)")
		axes[1, col].set_xlabel("x")
		axes[1, col].set_ylabel("f'(x)")
		axes[1, col].set_yscale("symlog", linthresh=1e-3)
		axes[1, col].grid(True, alpha=0.3)
		axes[1, col].legend(loc="best")
		axes[1, col].text(
			0.02,
			0.95,
			derivative_text,
			transform=axes[1, col].transAxes,
			va="top",
			ha="left",
			bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
		)

	function_y_min = min(np.min(function_values), *(np.min(data["values"]) for data in interpolants.values()))
	function_y_max = max(np.max(function_values), *(np.max(data["values"]) for data in interpolants.values()))
	function_margin = 0.05 * (function_y_max - function_y_min if function_y_max > function_y_min else 1.0)
	for col in range(2):
		axes[0, col].set_xlim(left, right)
		axes[0, col].set_ylim(function_y_min - function_margin, function_y_max + function_margin)

	derivative_y_min = min(np.min(function_derivative_values), *(np.min(data["derivatives"]) for data in interpolants.values()))
	derivative_y_max = max(np.max(function_derivative_values), *(np.max(data["derivatives"]) for data in interpolants.values()))
	derivative_margin = 0.05 * (derivative_y_max - derivative_y_min if derivative_y_max > derivative_y_min else 1.0)
	for col in range(2):
		axes[1, col].set_xlim(left, right)
		axes[1, col].set_ylim(derivative_y_min - derivative_margin, derivative_y_max + derivative_margin)

	axes[0, 0].set_title(f"{column_titles[0]}: function")
	axes[0, 1].set_title(f"{column_titles[1]}: function")
	axes[1, 0].set_title(f"{column_titles[0]}: derivative")
	axes[1, 1].set_title(f"{column_titles[1]}: derivative")

	fig.tight_layout(rect=(0, 0, 1, 0.96))

	for label, data in interpolants.items():
		function_error = np.max(np.abs(data["values"] - function_values))
		derivative_error = np.max(np.abs(data["derivatives"] - function_derivative_values))
		print(f"{label}: max |f - P_n| = {function_error:.6e}, max |f' - P_n'| = {derivative_error:.6e}")

	plt.show()


if __name__ == "__main__":
	demo()
