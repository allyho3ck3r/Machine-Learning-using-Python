# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 18:46:48 2025

@author: allyh
"""

import numpy as np
import math
import matplotlib.pyplot as plt

data = [
    [18.0, 7.0, "Female"], [18.0, 7.0, "Female"], [18.0, 7.5, "Female"],
    [18.5, 7.0, "Female"], [17.0, 8.0, "Female"], [19.0, 7.5, "Female"],
    [18.0, 8.0, "Female"], [17.5, 7.5, "Female"], [19.0, 8.0, "Female"],
    [20.0, 7.5, "Female"], [19.5, 8.0, "Female"], [17.0, 7.0, "Female"],
    [16.5, 7.5, "Female"], [17.5, 8.0, "Female"], [20.0, 8.0, "Female"],
    [21.0, 8.5, "Male"], [22.0, 9.0, "Male"], [20.5, 8.5, "Male"],
    [21.5, 9.0, "Male"], [23.0, 9.5, "Male"], [22.5, 9.0, "Male"],
    [24.0, 10.0, "Male"], [21.0, 9.0, "Male"], [23.5, 9.5, "Male"],
    [24.5, 10.5, "Male"], [25.0, 10.0, "Male"], [22.0, 9.5, "Male"],
    [23.0, 9.5, "Male"], [24.0, 10.0, "Male"], [25.5, 10.5, "Male"],
    [26.0, 11.0, "Male"], [27.0, 11.5, "Male"], [25.0, 10.5, "Male"],
    [26.5, 11.0, "Male"]
]

X = np.array([[row[0], row[1]] for row in data])
genders = [row[2] for row in data]

K = 2

def Kmeans(Data, K):
    plt.close('all')
    Centroids = Data[np.random.choice(Data.shape[0], K, replace=False)]
    colors = [np.random.rand(3,) for _ in range(K)]
    y_pred = np.empty(len(Data))
    plt.figure(figsize=(10, 7))
    plt.scatter(Data[:, 0], Data[:, 1], color='green', linewidth=4)
    plt.scatter(Centroids[:, 0], Centroids[:, 1], color="magenta", linewidth=4)
    print("Data points are:", Data)
    for h in range(10):
        print('iteration', h)
        for cont, i in enumerate(Data):
            print('cont', cont)
            Dist = np.zeros(K)
            for j in range(K):
                Dist[j] = math.dist(i, Centroids[j])
                print('Distance centroid:', j, 'to point', cont, Data[cont], Dist[j])
            y_pred[cont] = np.argmin(Dist)
            print('the cluster predicted for Data:', Data[cont], 'is', y_pred[cont])
        
        old_centroids = Centroids.copy()
        for j in range(K):
            CenData = Data[y_pred == j]
            print ('CenData is', CenData)
            if len(CenData) > 0:
                Centroids[j] = np.mean(CenData, axis=0)
        
        if np.array_equal(old_centroids, Centroids):
            print("Converged after", h + 1, "iterations")
            break
        
        plt.figure(figsize=(10, 7))
        for k in range(K):
            plt.scatter(Data[y_pred == k, 0], Data[y_pred == k, 1], color=colors[k], linewidth=4)
        plt.scatter(Centroids[:, 0], Centroids[:, 1], color="magenta", linewidth=4)
        plt.title(f'K-Means Iteration {h}')
        plt.show()
        
    return Centroids, y_pred

Centroids, y_pred = Kmeans(X, K)

if genders:
    plt.figure(figsize=(10, 7))
    color_map = {"Male": "blue", "Female": "red"}
    for gender in set(genders):
        subset = np.array([X[i] for i in range(len(genders)) if genders[i] == gender])
        plt.scatter(subset[:, 0], subset[:, 1], c=color_map[gender], label=gender)
    plt.scatter(Centroids[:, 0], Centroids[:, 1], c='magenta', marker='x', s=100, label='Centroids')
    plt.xlabel("Length (cm)")
    plt.ylabel("Width (cm)")
    plt.legend()
    plt.title("Hand Measurements Clustered by Gender")
    plt.show()
