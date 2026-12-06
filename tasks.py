"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Define colormaps for the 2D decision regions
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
cmap_bold = ['#FF0000', '#00FF00', '#0000FF']

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # Plot the background decision regions using contourf
    ax.contourf(xx, yy, region, cmap=cmap_light, alpha=0.8, levels=[-0.5, 0.5, 1.5, 2.5])
    # Overlay the actual observed flowers as scatter points
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(cmap_bold), edgecolors='k', s=40)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("2D Decision Regions")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # Loop through each class to plot its probability map
    for i in range(len(class_names)):
        ax = axes[i]
        # Plot the probability heatmap with a fixed 0-1 scale
        im = ax.contourf(xx, yy, probabilities[:, :, i], levels=20, cmap='viridis', vmin=0, vmax=1)
        ax.set_title(f"P({class_names[i]})")
        ax.set_xlabel("Petal length (cm)")
        if i == 0:
            ax.set_ylabel("Petal width (cm)")
        # Add colorbar to indicate probability scale
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # Plot the 3D observed points
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='coolwarm', edgecolors='k', s=40, depthshade=True)
    
    # Extract model weights (coef) and bias (intercept) to calculate the boundary
    coef, intercept = model.coef_[0], model.intercept_[0]
    x1, x2 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 20), 
                         np.linspace(X[:, 1].min(), X[:, 1].max(), 20))
    
    # Solve for x3 using the plane equation w1*x1 + w2*x2 + w3*x3 + b = 0
    x3 = -(coef[0] * x1 + coef[1] * x2 + intercept) / coef[2]
    # Clip the plane to stay within the data bounds
    x3 = np.clip(x3, X[:, 2].min(), X[:, 2].max())
    
    # Plot the semi-transparent decision plane
    ax.plot_surface(x1, x2, x3, alpha=0.3, color='gray')
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Decision Boundary (P=0.5)")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # Generate a 3D probe grid for visualization
    n = 12
    x1, x2, x3 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), n),
                             np.linspace(X[:, 1].min(), X[:, 1].max(), n),
                             np.linspace(X[:, 2].min(), X[:, 2].max(), n))
    
    # Flatten grid and predict probability for the 'virginica' class (index 1)
    grid_points = np.c_[x1.ravel(), x2.ravel(), x3.ravel()]
    probs = model.predict_proba(grid_points)[:, 1]
    
    # Scatter the probes colored by predicted probability
    sc = ax.scatter(x1.ravel(), x2.ravel(), x3.ravel(), c=probs, cmap='viridis', vmin=0, vmax=1, s=30, alpha=0.7)
    ax.figure.colorbar(sc, ax=ax, fraction=0.03, pad=0.1, label='P(Virginica)')
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Probability Probes")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def plot_task4_extension(ax, model, X, y):
    # 1. Generate the 3D probe grid (same as Task 3)
    n = 12
    x1, x2, x3 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), n),
                             np.linspace(X[:, 1].min(), X[:, 1].max(), n),
                             np.linspace(X[:, 2].min(), X[:, 2].max(), n))
    grid_points = np.c_[x1.ravel(), x2.ravel(), x3.ravel()]
    probs = model.predict_proba(grid_points)[:, 1]
    
    # 2. Plot the colored probability probes
    sc = ax.scatter(x1.ravel(), x2.ravel(), x3.ravel(), c=probs, cmap='viridis', vmin=0, vmax=1, s=30, alpha=0.5)
    
    # 3. Calculate and overlay the red decision plane (from Task 2)
    coef, intercept = model.coef_[0], model.intercept_[0]
    xx1, xx2 = np.meshgrid(np.linspace(X[:, 0].min(), X[:, 0].max(), 20), 
                           np.linspace(X[:, 1].min(), X[:, 1].max(), 20))
    xx3 = -(coef[0] * xx1 + coef[1] * xx2 + intercept) / coef[2]
    xx3 = np.clip(xx3, X[:, 2].min(), X[:, 2].max())
    
    # Overlay the boundary plane in red to show the geometric separation
    ax.plot_surface(xx1, xx2, xx3, alpha=0.3, color='red')
    
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Task 4: Combined Boundary & Probabilities")
    ax.figure.colorbar(sc, ax=ax, fraction=0.03, pad=0.1, label='P(Virginica)')


# Placeholder for optional animation extension
def draw_frame(ax, state, grid, shape, X, y):
    pass
