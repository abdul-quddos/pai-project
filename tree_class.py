import numpy as np
from collections import Counter

class DecisionTreeNode:
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.left = None
        self.right = None
        self.prediction = None
        self.is_leaf = False

class DecisionTreeFromScratch:
    
    
    def __init__(self, max_depth=10, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.n_classes = None
    
    def gini_index(self, y):
        if len(y) == 0:
            return 0
        counts = Counter(y)
        probabilities = []
        for class_label in range(self.n_classes):
            prob = counts.get(class_label, 0) / len(y)
            probabilities.append(prob)
        gini = 1 - sum([p**2 for p in probabilities])
        return gini
    
    def weighted_gini_index(self, y_left, y_right):
        n_left = len(y_left)
        n_right = len(y_right)
        total = n_left + n_right
        if total == 0:
            return 0
        gini_left = self.gini_index(y_left)
        gini_right = self.gini_index(y_right)
        weighted_gini = (n_left * gini_left + n_right * gini_right) / total
        return weighted_gini
    
    def find_best_split(self, X, y):
        best_gini = float('inf')
        best_feature = None
        best_threshold = None
        n_samples, n_features = X.shape
        for feature_idx in range(n_features):
            feature_values = X[:, feature_idx]
            unique_values = np.unique(feature_values)
            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i+1]) / 2
                left_indices = feature_values <= threshold
                right_indices = feature_values > threshold
                if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
                    continue
                y_left = y[left_indices]
                y_right = y[right_indices]
                gini = self.weighted_gini_index(y_left, y_right)
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature_idx
                    best_threshold = threshold
        return best_feature, best_threshold, best_gini
    
    def majority_class(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]
    
    def build_tree(self, X, y, depth):
        node = DecisionTreeNode()
        if depth >= self.max_depth:
            node.is_leaf = True
            node.prediction = self.majority_class(y)
            return node
        if len(y) < self.min_samples_split:
            node.is_leaf = True
            node.prediction = self.majority_class(y)
            return node
        if len(np.unique(y)) == 1:
            node.is_leaf = True
            node.prediction = y[0]
            return node
        best_feature, best_threshold, best_gini = self.find_best_split(X, y)
        if best_feature is None:
            node.is_leaf = True
            node.prediction = self.majority_class(y)
            return node
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = X[:, best_feature] > best_threshold
        X_left = X[left_indices]
        y_left = y[left_indices]
        X_right = X[right_indices]
        y_right = y[right_indices]
        node.feature_index = best_feature
        node.threshold = best_threshold
        node.left = self.build_tree(X_left, y_left, depth + 1)
        node.right = self.build_tree(X_right, y_right, depth + 1)
        return node
    
    def fit(self, X, y):
        self.n_classes = len(np.unique(y))
        self.root = self.build_tree(X, y, depth=0)
        print("Decision tree training complete!")
    
    def predict_one(self, x, node):
        if node.is_leaf:
            return node.prediction
        if x[node.feature_index] <= node.threshold:
            return self.predict_one(x, node.left)
        else:
            return self.predict_one(x, node.right)
    
    def predict(self, X):
        predictions = []
        for i in range(len(X)):
            pred = self.predict_one(X[i], self.root)
            predictions.append(pred)
        return np.array(predictions)
    
    def accuracy(self, X_test, y_test):
        
        predictions = self.predict(X_test)
        correct = np.sum(predictions == y_test)
        accuracy = correct / len(y_test)
        return accuracy