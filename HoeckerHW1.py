# -*- coding: utf-8 -*-
"""
Created on Mon Feb 17 15:31:55 2025

@author: allyh
"""

import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = pd.read_csv("hand_measurements.csv")
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
X = df[['Length (cm)', 'Width (cm)']].values
y = df['Gender'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(df.head())

def KNN(K, newPoint, Data, y):
    Distance = np.zeros(len(Data))
    for position, data in enumerate(Data):
        Distance[position] = math.dist(newPoint, data)
    df = pd.DataFrame({'Distance': Distance, 'Class': y})
    df.sort_values(by=['Distance'], inplace=True)
    Votes = np.array(df['Class'][0:K])
    unique, counts = np.unique(Votes, return_counts=True)
    Class = unique[np.argmax(counts)]
    gender_label = "Female" if Class == 1 else "Male"
    print(f"The assigned class is: {gender_label}")

# input hand measurement
new_hand_measurement = np.array([20, 10])
KNN(5, new_hand_measurement, X_train, y_train)

