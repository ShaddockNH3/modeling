import open3d as o3d
import pandas as pd
import numpy as np


def process_converted_file_to_csv(file, output_csv):
    pcd = o3d.io.read_point_cloud(file)
    points = np.asarray(pcd.points)

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    hmax = np.max(z)
    hmax_z = hmax - z

    data = pd.DataFrame({
        "x": x,
        "y": y,
        "z": z,
        "hmax_z": hmax_z
    })
    data.to_csv(output_csv, index=False)
    print(f"Data saved to {output_csv}")


for i in range(1,7):
    name=str(i)+".ply"
    process_converted_file_to_csv(name, "data"+str(i)+".csv")