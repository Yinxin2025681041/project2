"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Fixed styling so that every figure can be compared visually.
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
CLASS_MARKERS = ["o", "s", "^"]
FEATURE_NAMES = ["sepal length (cm)", "sepal width (cm)",
                 "petal length (cm)", "petal width (cm)"]
X3D_INDICES = [1, 2, 3]           # sepal width, petal length, petal width (Task #2 / #3)
BINARY_NAMES = ["Iris-versicolor", "Iris-virginica"]
SPECIES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    classes = np.unique(region)
    cmap = ListedColormap([CLASS_COLORS[int(c) % 3] for c in classes])
    ax.contourf(xx, yy, region, levels=np.arange(-0.5, len(classes) + 0.5, 1),
                cmap=cmap, alpha=0.35)
    for k, name in enumerate(SPECIES):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], c=CLASS_COLORS[k], marker=CLASS_MARKERS[k],
                   edgecolor="k", s=45, label=name, zorder=3)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")
    ax.set_title("Predicted decision regions + measured labels")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    extent = [xx.min(), xx.max(), yy.min(), yy.max()]
    for k, ax in enumerate(axes):
        im = ax.imshow(probabilities[:, :, k], origin="lower", aspect="auto",
                       extent=extent, vmin=0.0, vmax=1.0, cmap="viridis",
                       interpolation="nearest")
        ax.contour(xx, yy, probabilities[:, :, k], levels=[0.5], colors="white",
                   linewidths=1.0)
        cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.set_label("P(%s)" % class_names[k])
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("petal length (cm)")
        if k == 0:
            ax.set_ylabel("petal width (cm)")
        ax.set_title("Probability of %s" % class_names[k])


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    for k, name in enumerate(BINARY_NAMES):
        m = y == model.classes_[k]
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], c=CLASS_COLORS[k],
                   marker=CLASS_MARKERS[k], edgecolor="k", s=45, label=name,
                   depthshade=False)

    # P(virginica) = 0.5  <=>  w . x + b = 0 ; solve along the strongest axis.
    w = model.coef_[0]
    b = float(model.intercept_[0])
    j = int(np.argmax(np.abs(w)))
    others = [i for i in range(3) if i != j]
    lo = [X[:, i].min() - 0.1 for i in others]
    hi = [X[:, i].max() + 0.1 for i in others]
    g0, g1 = np.meshgrid(np.linspace(lo[0], hi[0], 25),
                         np.linspace(lo[1], hi[1], 25))
    target = (-b - w[others[0]] * g0 - w[others[1]] * g1) / w[j]
    args = [g0, g1, g0]
    args[j] = target
    ax.plot_surface(*args, alpha=0.45, color="#7f7f7f", edgecolor="none")

    ax.set_xlabel(FEATURE_NAMES[X3D_INDICES[0]])
    ax.set_ylabel(FEATURE_NAMES[X3D_INDICES[1]])
    ax.set_zlabel(FEATURE_NAMES[X3D_INDICES[2]])
    ax.set_title("Binary logistic regression: P(virginica) = 0.5 plane")
    ax.legend(loc="upper left", fontsize=8)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    k = list(model.classes_).index(2)                # column for Iris-virginica
    n = 22
    centers = [np.linspace(X[:, i].min() - 0.1, X[:, i].max() + 0.1, n) for i in range(3)]
    G = np.meshgrid(*centers, indexing="ij")
    grid = np.c_[G[0].ravel(), G[1].ravel(), G[2].ravel()]
    prob = model.predict_proba(grid)[:, k].reshape(G[0].shape)

    # faint cloud where the class probability is high
    sel = prob > 0.35
    ax.scatter(G[0][sel], G[1][sel], G[2][sel], c=prob[sel], cmap="viridis",
               vmin=0.0, vmax=1.0, s=6, alpha=0.3, depthshade=False)

    # slice at the median petal length: axes (sepal width -> x, petal width -> z)
    mid = centers[1][n // 2]
    sl = (slice(None), n // 2, slice(None))          # (sepal width, ., petal width)
    P = prob[sl].T                                   # shape (petal width, sepal width)
    xs, zs = np.meshgrid(centers[0], centers[2])
    ys = np.full_like(xs, mid)
    ax.plot_surface(xs, ys, zs, facecolors=plt.cm.viridis(np.clip(P, 0, 1)),
                    alpha=0.6, edgecolor="none", shade=False)

    for kk, name in enumerate(BINARY_NAMES):
        m = y == model.classes_[kk]
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], c=CLASS_COLORS[kk],
                   marker=CLASS_MARKERS[kk], edgecolor="k", s=30, label=name,
                   depthshade=False)

    ax.set_xlabel(FEATURE_NAMES[X3D_INDICES[0]])
    ax.set_ylabel(FEATURE_NAMES[X3D_INDICES[1]])
    ax.set_zlabel(FEATURE_NAMES[X3D_INDICES[2]])
    ax.set_title("P(virginica) in 3D (0–1 scale, slice at median petal length)")
    ax.legend(loc="upper left", fontsize=8)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    W = np.asarray(state["weights"])
    b = np.asarray(state["biases"])
    xx, yy = grid
    scores = (W[1] - W[0])[None, :] + b[None, :]      # (grid points, 3 classes)
    prob = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)

    ax.cla()
    for k, name in enumerate(["setosa", "versicolor", "virginica"]):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], c=CLASS_COLORS[k], marker=CLASS_MARKERS[k],
                   edgecolor="k", s=35, label=name)
        ax.contour(xx, yy, prob[:, k].reshape(shape), levels=[0.5],
                   colors=[CLASS_COLORS[k]], linewidths=1.5)
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")
    ax.set_title("Saved training state: 0.5 probability contours")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    return ax
