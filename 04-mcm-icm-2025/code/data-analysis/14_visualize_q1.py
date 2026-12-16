import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def plot_xy_points(df, direction_filter, title):
    """
    Plot the points (x, y) in 2D for a specific direction.

    Parameters:
    df (pd.DataFrame): DataFrame containing the gradient components.
    direction_filter (function): A filter function to select specific direction.
    title (str): Title for the plot.
    """
    # Filter data based on the provided direction filter
    df_filtered = df[direction_filter(df['grad_x'], df['grad_y'], df['grad_z'])]

    if df_filtered.empty:
        print(f"Skipping {title}: No data points found.")
        return

    x, y = df_filtered['x'], df_filtered['y']

    # Plot the points
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, s=20, alpha=0.8, edgecolor='k')  # Plot points without color
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(title, fontsize=14)
    plt.grid(False)  # Remove grid for a cleaner look
    plt.tight_layout()
    plt.show()


def plot_all_directions(df):
    """
    Plot all directions together in one 3D gradient field with scaled vectors and dynamic axis limits.
    Use different colors for upward and downward directions.

    Parameters:
    df (pd.DataFrame): DataFrame containing the gradient components.
    """
    x, y, z = df['x'], df['y'], df['z']
    grad_x, grad_y, grad_z = df['grad_x'], df['grad_y'], df['grad_z']

    # Normalize the vectors for consistent arrow length
    magnitudes = np.sqrt(grad_x ** 2 + grad_y ** 2 + grad_z ** 2)
    grad_x_normalized = grad_x / (magnitudes + 1e-8)
    grad_y_normalized = grad_y / (magnitudes + 1e-8)
    grad_z_normalized = grad_z / (magnitudes + 1e-8)

    # Scale vector lengths
    scale_factor = 0.05  # Reduce overall length
    grad_x_normalized *= scale_factor
    grad_y_normalized *= scale_factor
    grad_z_normalized *= scale_factor

    # Compute dynamic axis limits
    x_min, x_max = x.min() - scale_factor, x.max() + scale_factor
    y_min, y_max = y.min() - scale_factor, y.max() + scale_factor
    z_min, z_max = z.min() - scale_factor, z.max() + scale_factor

    fig = plt.figure(figsize=(12, 10))  # Increase canvas size
    ax = fig.add_subplot(111, projection='3d')

    # Define color based on grad_z (upward or downward)
    colors = np.where(grad_z > 0, 'b', 'r')  # Blue for upward, red for downward

    ax.quiver(
        x, y, z, grad_x_normalized, grad_y_normalized, grad_z_normalized,
        length=1, arrow_length_ratio=0.2, color=colors, alpha=0.8
    )

    # Set dynamic axis limits
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('All Directions Combined (Upward: Blue, Downward: Red)', fontsize=14)
    ax.set_facecolor('#f8f8f8')  # Set a light background color
    ax.grid(False)  # Remove grid
    plt.tight_layout()
    plt.show()


def analyze_directions_with_stylish_pie(df):
    """
    Analyze the distribution of gradient directions and visualize results using stylish pie charts.

    Parameters:
    df (pd.DataFrame): DataFrame containing the gradient components.
    """
    # Define direction categories based on grad_x, grad_y, grad_z
    df['direction'] = 'Undefined'  # Default category
    df.loc[(df['grad_x'] > 0) & (df['grad_y'] > 0) & (df['grad_z'] > 0), 'direction'] = 'Up-Right'
    df.loc[(df['grad_x'] < 0) & (df['grad_y'] > 0) & (df['grad_z'] > 0), 'direction'] = 'Up-Left'
    df.loc[(df['grad_x'] > 0) & (df['grad_y'] < 0) & (df['grad_z'] > 0), 'direction'] = 'Down-Right'
    df.loc[(df['grad_x'] < 0) & (df['grad_y'] < 0) & (df['grad_z'] > 0), 'direction'] = 'Down-Left'
    df.loc[(df['grad_x'] > 0) & (df['grad_y'] > 0) & (df['grad_z'] < 0), 'direction'] = 'Back-Up-Right'
    df.loc[(df['grad_x'] < 0) & (df['grad_y'] > 0) & (df['grad_z'] < 0), 'direction'] = 'Back-Up-Left'
    df.loc[(df['grad_x'] > 0) & (df['grad_y'] < 0) & (df['grad_z'] < 0), 'direction'] = 'Back-Down-Right'
    df.loc[(df['grad_x'] < 0) & (df['grad_y'] < 0) & (df['grad_z'] < 0), 'direction'] = 'Back-Down-Left'

    # Count points in each direction
    direction_counts = df['direction'].value_counts()

    # Add colors dynamically based on the number of directions
    colors = plt.cm.cool(np.linspace(0, 1, len(direction_counts)))

    # Pie chart for direction counts
    plt.figure(figsize=(10, 8))
    wedges, texts, autotexts = plt.pie(
        direction_counts,
        labels=direction_counts.index,
        autopct=lambda p: f'{p:.1f}%\n({int(p*sum(direction_counts)/100)})',
        startangle=140,
        colors=colors,
        explode=[0.05] * len(direction_counts),  # Explode each slice slightly
        shadow=True,  # Add shadow for a 3D effect
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5},  # Stylish edge
        textprops={'fontsize': 12}
    )

    # Style autotexts (percentages)
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    plt.title('Gradient Direction Distribution (Stylish)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # Overall trends
    trends = {
        'Upwards (grad_z > 0)': len(df[df['grad_z'] > 0]),
        'Downwards (grad_z < 0)': len(df[df['grad_z'] < 0]),
        'Rightwards (grad_x > 0)': len(df[df['grad_x'] > 0]),
        'Leftwards (grad_x < 0)': len(df[df['grad_x'] < 0]),
        'Forwards (grad_y > 0)': len(df[df['grad_y'] > 0]),
        'Backwards (grad_y < 0)': len(df[df['grad_y'] < 0])
    }

    # Add colors for overall trends
    overall_colors = plt.cm.plasma(np.linspace(0, 1, len(trends)))

    # Pie chart for overall trends
    plt.figure(figsize=(10, 8))
    wedges, texts, autotexts = plt.pie(
        trends.values(),
        labels=trends.keys(),
        autopct=lambda p: f'{p:.1f}%\n({int(p*sum(trends.values())/100)})',
        startangle=140,
        colors=overall_colors,
        explode=[0.05] * len(trends),  # Explode each slice slightly
        shadow=True,  # Add shadow for a 3D effect
        wedgeprops={'edgecolor': 'black', 'linewidth': 1.5},  # Stylish edge
        textprops={'fontsize': 12}
    )

    # Style autotexts (percentages)
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    plt.title('Overall Gradient Trends (Stylish)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()


def p1():
    # Load data
    df = pd.read_csv("q1.csv")

    # If needed, sample data to improve performance
    if len(df) > 50:
        df = df.sample(50, random_state=42)

    # Define direction filters
    filters = [
        (lambda gx, gy, gz: (gx > 0) & (gy > 0) & (gz > 0), "X>0, Y>0, Z>0"),
        (lambda gx, gy, gz: (gx < 0) & (gy > 0) & (gz > 0), "X<0, Y>0, Z>0"),
        (lambda gx, gy, gz: (gx > 0) & (gy < 0) & (gz > 0), "X>0, Y<0, Z>0"),
        (lambda gx, gy, gz: (gx < 0) & (gy < 0) & (gz > 0), "X<0, Y<0, Z>0"),
        (lambda gx, gy, gz: (gx > 0) & (gy > 0) & (gz < 0), "X>0, Y>0, Z<0"),
        (lambda gx, gy, gz: (gx < 0) & (gy > 0) & (gz < 0), "X<0, Y>0, Z<0"),
        (lambda gx, gy, gz: (gx > 0) & (gy < 0) & (gz < 0), "X>0, Y<0, Z<0"),
        (lambda gx, gy, gz: (gx < 0) & (gy < 0) & (gz < 0), "X<0, Y<0, Z<0"),
    ]

    # Plot each direction separately as XY scatter plots
    for direction_filter, title in filters:
        plot_xy_points(df, direction_filter, title)

    # Plot all directions together
    plot_all_directions(df)

def p2():
    # Load data
    df = pd.read_csv("q1.csv")

    # Analyze directions
    analyze_directions_with_stylish_pie(df)

p1()