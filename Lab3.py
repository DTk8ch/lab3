import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FILE_NAME = "weight-height.xls"
RANDOM_SEED = 42


def load_data(file_name):
    df = pd.read_csv(file_name)
    df.columns = [c.strip().lower() for c in df.columns]

    x = df["height"].to_numpy(dtype=float)
    y = df["weight"].to_numpy(dtype=float)

    return x, y


def build_X(x):
    n = len(x)
    return np.column_stack((np.ones(n), x))


def relative_stop(old_value, new_value, tol):
    return abs(new_value - old_value) / max(1.0, abs(old_value)) < tol


# ---------- MSE ----------

def calculate_objective_mse(w, X, y):
    n = len(y)
    e = y - X @ w
    return np.sum(e ** 2) / (2 * n)


def compute_gradient_mse(w, X, y):
    n = len(y)
    e = X @ w - y
    return (X.T @ e) / n


def gradient_descent_mse(w0, X, y, tol=1e-7, max_iter=5000):
    n = len(y)

    beta = (np.linalg.norm(X, 2) ** 2) / n
    gamma = 1.0 / beta

    w = w0.copy()
    ws = [w.copy()]
    history = [calculate_objective_mse(w, X, y)]
    steps = [0]

    for k in range(max_iter):
        grad = compute_gradient_mse(w, X, y)
        w_new = w - gamma * grad

        value_new = calculate_objective_mse(w_new, X, y)

        ws.append(w_new.copy())
        history.append(value_new)
        steps.append(k + 1)

        if relative_stop(history[-2], history[-1], tol):
            w = w_new
            break

        w = w_new

    return w, np.array(ws), np.array(history), np.array(steps), gamma


def stochastic_gradient_descent_mse(w0, X, y, tol=1e-4, max_iter=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)

    beta = (np.linalg.norm(X, 2) ** 2) / n
    gamma0 = 1.0 / beta

    w = w0.copy()
    ws = [w.copy()]
    history = [calculate_objective_mse(w, X, y)]
    steps = [0]

    check_every = 100

    for k in range(max_iter):
        i = rng.integers(0, n)

        xi = X[i]
        yi = y[i]

        err_i = xi @ w - yi
        grad_i = err_i * xi

        gamma = gamma0 / np.sqrt(k + 1)
        w = w - gamma * grad_i

        if (k + 1) % check_every == 0:
            value_new = calculate_objective_mse(w, X, y)

            ws.append(w.copy())
            history.append(value_new)
            steps.append(k + 1)

            if relative_stop(history[-2], history[-1], tol):
                break

    return w, np.array(ws), np.array(history), np.array(steps)


# ---------- MAE ----------

def calculate_objective_mae(w, X, y):
    n = len(y)
    e = y - X @ w
    return np.sum(np.abs(e)) / n


def compute_subgradient_mae(w, X, y):
    n = len(y)
    e = y - X @ w

    s = np.sign(e)
    subgrad = -(X.T @ s) / n
    nondiff_hits = np.sum(e == 0)

    return subgrad, nondiff_hits


def subgradient_descent_mae(w0, X, y, tol=1e-6, max_iter=2000):
    w = w0.copy()
    ws = [w.copy()]
    history = [calculate_objective_mae(w, X, y)]
    steps = [0]
    nondiff_total = 0

    gamma0 = 0.01

    for k in range(max_iter):
        subgrad, nondiff_hits = compute_subgradient_mae(w, X, y)
        nondiff_total += nondiff_hits

        gamma = gamma0 / np.sqrt(k + 1)
        w_new = w - gamma * subgrad

        value_new = calculate_objective_mae(w_new, X, y)

        ws.append(w_new.copy())
        history.append(value_new)
        steps.append(k + 1)

        if relative_stop(history[-2], history[-1], tol):
            w = w_new
            break

        w = w_new

    return w, np.array(ws), np.array(history), np.array(steps), nondiff_total


def stochastic_subgradient_descent_mae(w0, X, y, tol=1e-4, max_iter=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)

    w = w0.copy()
    ws = [w.copy()]
    history = [calculate_objective_mae(w, X, y)]
    steps = [0]
    nondiff_total = 0

    gamma0 = 0.01
    check_every = 100

    for k in range(max_iter):
        i = rng.integers(0, n)

        xi = X[i]
        yi = y[i]

        e_i = yi - xi @ w

        if e_i > 0:
            s = 1.0
        elif e_i < 0:
            s = -1.0
        else:
            s = 0.0
            nondiff_total += 1

        subgrad_i = -s * xi
        gamma = gamma0 / np.sqrt(k + 1)
        w = w - gamma * subgrad_i

        if (k + 1) % check_every == 0:
            value_new = calculate_objective_mae(w, X, y)

            ws.append(w.copy())
            history.append(value_new)
            steps.append(k + 1)

            if relative_stop(history[-2], history[-1], tol):
                break

    return w, np.array(ws), np.array(history), np.array(steps), nondiff_total


def line_y(x, w):
    return w[0] + w[1] * x


def save_plot(name):
    plt.tight_layout()
    plt.savefig(name, dpi=150)
    plt.close()
    print("Saved:", name)


# ---------- main ----------

x, y = load_data(FILE_NAME)
X = build_X(x)

w0 = np.array([0.0, 0.0])

# 1. GD для MSE з gamma = 1 / beta
w_mse_gd, ws_mse_gd, hist_mse_gd, steps_mse_gd, gamma_mse = gradient_descent_mse(
    w0, X, y
)

# 2. SGD для MSE
w_mse_sgd, ws_mse_sgd, hist_mse_sgd, steps_mse_sgd = stochastic_gradient_descent_mse(
    w0, X, y, seed=RANDOM_SEED
)

# 3. SubGD для MAE
w_mae_sub, ws_mae_sub, hist_mae_sub, steps_mae_sub, nondiff_mae = subgradient_descent_mae(
    w0, X, y
)

# 4. Stochastic SubGD для MAE
w_mae_stoch, ws_mae_stoch, hist_mae_stoch, steps_mae_stoch, nondiff_mae_stoch = stochastic_subgradient_descent_mae(
    w0, X, y, seed=RANDOM_SEED
)

print("MSE + GD")
print("w =", w_mse_gd)
print("line: y =", w_mse_gd[0], "+", w_mse_gd[1], "* x")
print("iterations =", steps_mse_gd[-1])
print("gamma =", gamma_mse)
print("final MSE =", hist_mse_gd[-1])
print()

print("MSE + SGD")
print("w =", w_mse_sgd)
print("line: y =", w_mse_sgd[0], "+", w_mse_sgd[1], "* x")
print("iterations =", steps_mse_sgd[-1])
print("final MSE =", hist_mse_sgd[-1])
print()

print("MAE + subgradient")
print("w =", w_mae_sub)
print("line: y =", w_mae_sub[0], "+", w_mae_sub[1], "* x")
print("iterations =", steps_mae_sub[-1])
print("final MAE =", hist_mae_sub[-1])
# print("non-diff hits =", nondiff_mae)
print()

print("MAE + stochastic subgradient")
print("w =", w_mae_stoch)
print("line: y =", w_mae_stoch[0], "+", w_mae_stoch[1], "* x")
print("iterations =", steps_mae_stoch[-1])
print("final MAE =", hist_mae_stoch[-1])
# print("non-diff hits =", nondiff_mae_stoch)
print()

x_sorted = np.sort(x)

# спільний графік моделей
plt.figure(figsize=(10, 6))
plt.scatter(x, y, s=10, alpha=0.35, label="data")
plt.plot(x_sorted, line_y(x_sorted, w_mse_gd), label="MSE GD", linewidth=2)
plt.plot(x_sorted, line_y(x_sorted, w_mse_sgd), label="MSE SGD", linewidth=2)
plt.plot(x_sorted, line_y(x_sorted, w_mae_sub), label="MAE SubGD", linewidth=2)
plt.plot(x_sorted, line_y(x_sorted, w_mae_stoch), label="MAE StochSubGD", linewidth=2)
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("All models")
plt.grid(True)
plt.legend()
save_plot("lab3_models_all.png")

# MSE history
plt.figure(figsize=(10, 6))
plt.semilogy(steps_mse_gd, np.maximum(hist_mse_gd, 1e-12), label="MSE GD")
plt.semilogy(steps_mse_sgd, np.maximum(hist_mse_sgd, 1e-12), label="MSE SGD")
plt.xlabel("Iteration")
plt.ylabel("Objective")
plt.title("MSE history")
plt.grid(True, which="both")
plt.legend()
save_plot("lab3_history_mse.png")

# MAE history
plt.figure(figsize=(10, 6))
plt.semilogy(steps_mae_sub, np.maximum(hist_mae_sub, 1e-12), label="MAE SubGD")
plt.semilogy(steps_mae_stoch, np.maximum(hist_mae_stoch, 1e-12), label="MAE StochSubGD")
plt.xlabel("Iteration")
plt.ylabel("Objective")
plt.title("MAE history")
plt.grid(True, which="both")
plt.legend()
save_plot("lab3_history_mae.png")