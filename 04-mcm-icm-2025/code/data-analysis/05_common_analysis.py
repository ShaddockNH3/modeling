import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from matplotlib import cm

def reduce_data(df, sampling_fraction=0.1, grid_rounding=1):
    """
    Reduce the size of the DataFrame by random sampling and grid rounding.

    Parameters:
    df (pd.DataFrame): Original DataFrame.
    sampling_fraction (float): Fraction of data to randomly sample (default is 10%).
    grid_rounding (int): Decimal places for grid rounding (default is 1).

    Returns:
    pd.DataFrame: Reduced DataFrame.
    """
    print(f"Original data points: {len(df)}")

    # Step 1: Random sampling
    df = df.sample(frac=sampling_fraction, random_state=42)
    print(f"After random sampling: {len(df)}")

    # Step 2: Grid rounding
    df['x_rounded'] = df['x'].round(grid_rounding)
    df['y_rounded'] = df['y'].round(grid_rounding)
    df['z_rounded'] = df['z'].round(grid_rounding)
    df = df.drop_duplicates(subset=['x_rounded', 'y_rounded', 'z_rounded'])
    df = df.drop(columns=['x_rounded', 'y_rounded', 'z_rounded'])
    print(f"After grid rounding: {len(df)}")

    return df

def plot_frequency_by_y(df):
    """
    Plot the frequency curve for each y-section.

    Parameters:
    df (pd.DataFrame): DataFrame containing x, y, z, and hmax_minus_z.
    """
    # Step 1: Group data by y-coordinate and calculate total hmax_minus_z for each y
    grouped = df.groupby('y')['hmax_minus_z'].sum().reset_index()
    grouped = grouped.sort_values(by='y')  # Sort by y for a smooth curve

    # Step 2: Plot the frequency curve
    plt.figure(figsize=(10, 6))
    plt.plot(grouped['y'], grouped['hmax_minus_z'], label='Frequency by Y-Section', linewidth=2, color='darkorange')
    plt.xlabel('Y (Section)', fontsize=14)
    plt.ylabel('Total Frequency (Sum of hmax_minus_z)', fontsize=14)
    plt.title('Frequency Curve by Y-Section', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.gca().set_facecolor('#f0f0f0')  # Set a soft background color
    plt.grid(False)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_curl_field(df):
    """
    Plot the curl field in 2D.

    Parameters:
    df (pd.DataFrame): DataFrame containing the curl components.
    """
    x, y = df['x'], df['y']
    curl_x, curl_y = df['curl_x'], df['curl_y']

    plt.figure(figsize=(8, 6))
    plt.quiver(x, y, curl_x, curl_y, angles='xy', scale_units='xy', scale=1, color='purple', linewidth=1.5, alpha=0.8)
    plt.xlabel('X', fontsize=14)
    plt.ylabel('Y', fontsize=14)
    plt.title('2D Curl Field', fontsize=16, fontweight='bold')
    plt.gca().set_facecolor('#f8f8f8')  # Set a soft background color
    plt.grid(False)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.show()

def plot_divergence_heatmap(df):
    """
    Plot a heatmap for the divergence field.

    Parameters:
    df (pd.DataFrame): DataFrame containing the divergence values.
    """
    # Create pivot table for heatmap
    heatmap_data = df.pivot_table(index='y', columns='x', values='div')

    # Check if heatmap_data is empty
    if heatmap_data.empty:
        print("Heatmap data is empty. Please check the input DataFrame for valid x, y, and div values.")
        return

    plt.figure(figsize=(8, 6))
    sns.heatmap(heatmap_data, cmap='coolwarm', annot=False, cbar=True, linewidths=0.5, linecolor='black', alpha=0.9)
    plt.title('Divergence Heatmap', fontsize=16, fontweight='bold')
    plt.xlabel('X', fontsize=14)
    plt.ylabel('Y', fontsize=14)
    plt.xticks(fontsize=12, rotation=45)
    plt.yticks(fontsize=12, rotation=0)
    plt.gca().set_facecolor('#f8f8f8')  # Set a soft background color
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Example DataFrame
    df = pd.read_csv("q1.csv")

    # Plot frequency curve by y-section
    #plot_frequency_by_y(df)


    # Reduce data size
    df = reduce_data(df, sampling_fraction=0.1, grid_rounding=1)

    # Curl field visualization
    plot_curl_field(df)

    # Divergence heatmap visualization
    #plot_divergence_heatmap(df)

