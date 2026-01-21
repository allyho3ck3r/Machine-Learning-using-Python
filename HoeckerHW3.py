# -*- coding: utf-8 -*-
"""
Created on Wed Apr  2 16:01:25 2025

@author: allyh
"""

import math

dataset = []

def load_initial_data():
    global dataset
    dataset = [
        [60, 52, 47.92, 100, 90, 70.82, 1, "C"],
        [64, 84, 79.17, 100, 85, 78.12, 0, "B"],
        [96, 84, 45.14, 100, 100, 79.16, 0, "B"],
        [68, 96, 44.44, 100, 85, 90.61, 0, "B"],
        [88, 96, 90.97, 100, 100, 82.21, 1, "A"],
        [60, 76, 50.00, 100, 85, 87.49, 0, "C"],
        [76, 76, 70.83, 100, 80, 90.61, 0, "B"],
        [80, 80, 100.00, 100, 80, 88.53, 1, "A"],
        [92, 100, 60.42, 100, 100, 78.12, 1, "A"],
        [72, 60, 50.00, 100, 85, 53.12, 1, "C"],
        [88, 72, 62.50, 100, 85, 59.37, 0, "B"],
        [68, 68, 45.83, 0, 80, 92.70, 0, "C"],
        [88, 64, 33.33, 100, 0, 16.66, 0, "D"],
        [84, 84, 80.56, 100, 90, 73.95, 1, "B"],
        [84, 88, 90.97, 100, 100, 76.03, 1, "A"],
        [84, 84, 45.83, 100, 85, 70.82, 0, "B"],
        [60, 68, 16.67, 100, 100, 71.87, 0, "C"],
        [72, 64, 100.00, 100, 85, 91.66, 0, "B"],
        [72, 76, 90.97, 100, 90, 93.74, 1, "A"],
        [76, 84, 67.36, 100, 85, 89.57, 0, "B"],
        [88, 76, 86.81, 100, 85, 78.12, 1, "A"],
        [84, 96, 100.00, 100, 90, 92.70, 1, "A"],
        [72, 72, 86.67, 100, 85, 83.32, 1, "B"],
        [88, 68, 84.03, 100, 85, 80.20, 1, "A"],
        [68, 92, 65.97, 100, 80, 73.95, 1, "C"],
        [60, 68, 38.89, 100, 100, 72.54, 0, "C"],
        [88, 84, 79.86, 100, 100, 88.23, 1, "A"],
        [68, 80, 95.14, 100, 100, 83.32, 1, "A"],
        [64, 52, 78.47, 100, 100, 78.91, 1, "B"],
        [52, 72, 86.11, 100, 100, 80.38, 1, "B"],
        [64, 68, 72.21, 100, 100, 82.84, 0, "C"],
        [68, 60, 72.92, 100, 100, 77.94, 1, "B"],
        [72, 88, 72.08, 100, 100, 71.56, 1, "B"],
        [68, 72, 78.47, 100, 100, 86.26, 1, "B"],
        [64, 56, 61.81, 100, 100, 65.68, 1, "C"],
        [80, 0, 52.78, 100, 100, 72.54, 1, "C"],
        [68, 0, 30.00, 0, 100, 77.93, 0, "D"],
        [64, 68, 75.00, 100, 100, 79.41, 1, "B"],
        [76, 76, 72.22, 100, 100, 86.75, 1, "B"],
        [64, 56, 57.64, 100, 100, 66.66, 1, "C"],
        [84, 84, 93.06, 100, 100, 83.32, 1, "A"],
        [88, 88, 93.75, 100, 100, 91.16, 1, "A"],
        [80, 72, 93.06, 100, 100, 82.35, 0, "B"],
        [72, 64, 91.67, 100, 100, 86.76, 0, "B"],
        [88, 88, 62.50, 100, 100, 47.06, 1, "B"]
    ]

features = ["Mid Exam", "Fin Exam", "HW Av", "Project 1", "Project 2", "Part Av", "Essay"]

def entropy(group):
    labels = [row[-1] for row in group]
    total = len(labels)
    if total == 0:
        return 0
    counts = {label: labels.count(label) for label in set(labels)}
    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)
    return ent

def information_gain(parent, left, right):
    total = len(parent)
    weight_left = len(left) / total
    weight_right = len(right) / total
    gain = entropy(parent) - (weight_left * entropy(left) + weight_right * entropy(right))
    return gain

def split_data(index, value, dataset):
    left, right = [], []
    for row in dataset:
        if row[index] <= value:
            left.append(row)
        else:
            right.append(row)
    return left, right

def build_tree(dataset):
    labels = [row[-1] for row in dataset]
    if len(set(labels)) == 1:
        return labels[0]
    best_gain, best_split = 0, None
    for index in range(len(dataset[0]) - 1):
        for value in set(row[index] for row in dataset):
            left, right = split_data(index, value, dataset)
            gain = information_gain(dataset, left, right)
            if gain > best_gain:
                best_gain, best_split = gain, (index, value, left, right)
    if best_gain == 0:
        return max(set(labels), key=labels.count)
    left_branch = build_tree(best_split[2])
    right_branch = build_tree(best_split[3])
    return {'index': best_split[0], 'value': best_split[1], 'left': left_branch, 'right': right_branch}

def classify(tree, row):
    if isinstance(tree, str):
        return tree
    if row[tree['index']] <= tree['value']:
        return classify(tree['left'], row)
    else:
        return classify(tree['right'], row)


def add_new_data(new_data):
    dataset.append(new_data)
    global tree
    tree = build_tree(dataset)
    print("New data added and model retrained.")

load_initial_data()
tree = build_tree(dataset)

print("Enter student data for classification:")
user_data = [float(input(f"{feature}: ")) for feature in features]

prediction = classify(tree, user_data)
print(f"\nPredicted final grade: {prediction}")

user_data.append(prediction)
add_new_data(user_data)
