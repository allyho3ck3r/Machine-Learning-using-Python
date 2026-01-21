# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 23:11:19 2025

@author: allyh
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

raw_data = [
    [18.0, 7.0, 169.1, "Female"],
    [18.0, 7.0, 157.48, "Female"],
    [18.0, 7.5, 168.8, "Female"],
    [18.5, 7.0, 166.34, "Female"],
    [17.0, 8.0, 167.64, "Female"],
    [17.0, 7.5, 161.3, "Female"],
    [16.5, 7.5, 165.1, "Female"],
    [16.0, 7.0, 159.27, "Female"],
    [16.7, 6.9, 160.02, "Female"],
    [15.0, 7.0, 152.4, "Female"],
    [17.0, 8.0, 172.7, "Female"],
    [17.0, 7.5, 162.56, "Female"],
    [15.0, 7.0, 153.1, "Female"],
    [17.0, 8.0, 165.1, "Female"],
    [17.0, 7.5, 152.4, "Female"],
    [17.5, 8.0, 152.8, "Female"],
    [17.0, 8.0, 165.1, "Female"],
    [18.5, 11.0, 175.26, "Male"],
    [18.0, 9.5, 182.88, "Male"],
    [17.5, 9.0, 185.88, "Male"],
    [19.0, 9.5, 170.18, "Male"],
    [19.5, 8.5, 170.0, "Male"],
    [21.0, 9.0, 193.5, "Male"],
    [18.0, 9.0, 172.0, "Male"],
    [18.0, 9.0, 182.88, "Male"],
    [17.5, 9.0, 177.8, "Male"],
    [19.0, 10.0, 172.5, "Male"],
    [20.0, 9.0, 187.96, "Male"],
    [18.5, 7.5, 185.42, "Male"],
    [17.0, 10.0, 170.18, "Male"],
    [23.0, 10.0, 188.0, "Male"],
    [18.0, 9.0, 182.88, "Male"],
    [20.7, 9.5, 182.0, "Male"],
    [18.0, 8.0, 180.0, "Male"],
    [18.0, 9.0, 182.88, "Male"],
    [20.7, 10.0, 182.88, "Male"],
    [19.0, 8.5, 188.0, "Male"],
    [18.0, 10.0, 177.0, "Male"],
    [17.5, 9.5, 176.0, "Male"],
    [19.0, 9.5, 190.5, "Male"],
    [30.0, 14.0, "Noise"]
]

def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def find_neighbors(points, point_idx, epsilon):
    neighbors = []
    for i, other_point in enumerate(points):
        if euclidean_distance(points[point_idx], other_point) <= epsilon:
            neighbors.append(i)
    if point_idx not in neighbors:
        neighbors.append(point_idx)
    return neighbors

def dbscan(points, epsilon, min_pts):
    labels = [-1] * len(points)
    cluster_id = 0
    
    for i in range(len(points)):
        if labels[i] != -1:
            continue
        
        neighbors = find_neighbors(points, i, epsilon)
        
        if len(neighbors) < min_pts:
            labels[i] = -1
            continue
        
        cluster_id += 1
        labels[i] = cluster_id
        queue = list(neighbors)
        
        while queue:
            idx = queue.pop()
            if labels[idx] == -1:
                labels[idx] = cluster_id
            if labels[idx] != -1:
                continue
            labels[idx] = cluster_id
            new_neighbors = find_neighbors(points, idx, epsilon)
            if len(new_neighbors) >= min_pts:
                queue.extend(new_neighbors)
    
    return labels

def plot_clusters(points, labels, true_labels, dim_choice):
    unique_clusters = set(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

    if dim_choice == '2':
        fig, ax = plt.subplots()
        for cluster, color in zip(unique_clusters, colors):
            cluster_points = np.array([points[i] for i in range(len(points)) if labels[i] == cluster])
            if cluster == -1:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], color='black', label='Noise', marker='x', s=100)
            else:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], color=color, label=f'Cluster {cluster}', s=100)

        for i, (x, y) in enumerate(points):
            ax.text(x + 0.1, y + 0.1, str(true_labels[i]), fontsize=8)

        ax.set_xlabel("Hand Length (cm)")
        ax.set_ylabel("Hand Width (cm)")
        ax.set_title("DBSCAN Clustering of Hand Measurements")
        ax.legend()
        ax.grid(True)
        plt.show()

    elif dim_choice == '3':
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        for cluster, color in zip(unique_clusters, colors):
            cluster_points = np.array([points[i] for i in range(len(points)) if labels[i] == cluster])
            if cluster == -1:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2], color='black', label='Noise', marker='x', s=100)
            else:
                ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2], color=color, label=f'Cluster {cluster}', s=100)

        for i, (x, y, z) in enumerate(points):
            ax.text(x + 0.1, y + 0.1, z + 0.1, str(true_labels[i]), fontsize=8)

        ax.set_xlabel("Hand Length (cm)")
        ax.set_ylabel("Hand Width (cm)")
        ax.set_zlabel("Height (cm)")
        ax.set_title("DBSCAN Clustering of Hand Measurements")
        ax.legend()
        plt.show()

from sklearn.preprocessing import StandardScaler

def dbscan_with_normalization(points, epsilon, min_pts):
    scaler = StandardScaler()
    points_scaled = scaler.fit_transform(points)

    labels = dbscan(points_scaled, epsilon, min_pts)
    return labels

def classify_user_input(user_input, points, cluster_labels, true_labels, epsilon):
    scaler = StandardScaler()
    user_input_scaled = scaler.fit_transform([user_input])
    neighbors = [i for i, p in enumerate(points) if euclidean_distance(user_input_scaled, scaler.transform([points[i]])) <= epsilon]
    
    if not neighbors:
        return "Could not classify — user input is likely noise (no nearby points)."
    
    neighbor_clusters = [cluster_labels[i] for i in neighbors if cluster_labels[i] != -1]
    if not neighbor_clusters:
        return "Could not classify — nearest neighbors are noise points."
    
    cluster_id = Counter(neighbor_clusters).most_common(1)[0][0]
    gender_votes = [true_labels[i] for i in range(len(points)) if cluster_labels[i] == cluster_id]
    predicted_gender = Counter(gender_votes).most_common(1)[0][0]
    
    return f"Based on DBSCAN, the predicted gender is: {predicted_gender} (Cluster {cluster_id})"

dim_choice = input("Choose dimensionality (2 for Hand Length & Hand Width, 3 for adding Height): ")

filtered_data = [d for d in raw_data if len(d) == 4 and d[3] != "Noise"]

if dim_choice == '3':
    points = np.array([[d[0], d[1], d[2]] for d in filtered_data])
    true_labels = [d[3] for d in filtered_data]
else:
    points = np.array([[d[0], d[1]] for d in filtered_data])
    true_labels = [d[3] for d in filtered_data]

epsilon = 2.0
min_pts = 3

clusters = dbscan_with_normalization(points, epsilon, min_pts)

plot_clusters(points, clusters, true_labels, dim_choice)

try:
    user_length = float(input("Enter your hand length (cm): "))
    user_width = float(input("Enter your hand width (cm): "))
    user_height = float(input("Enter your height (cm): ")) if dim_choice == '3' else None
    user_point = [user_length, user_width] if dim_choice == '2' else [user_length, user_width, user_height]
    
    prediction = classify_user_input(user_point, points, clusters, true_labels, epsilon)
    print(prediction)
except ValueError:
    print("Invalid input. Please enter numerical values.")
