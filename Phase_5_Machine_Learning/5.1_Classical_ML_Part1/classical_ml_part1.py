"""
Classical Machine Learning Part 1: Regression, Trees, and Boosting
Comprehensive implementations of fundamental ML algorithms with mathematical foundations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_regression, make_classification, load_boston, load_iris
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. LINEAR AND LOGISTIC REGRESSION

class LinearRegression:
    """Custom Linear Regression implementation with mathematical foundations"""

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearRegression':
        """Fit linear regression using gradient descent"""

        print("\\n📈 Training Linear Regression (Gradient Descent)")
        print("-" * 50)

        # Initialize parameters
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent
        for iteration in range(self.n_iterations):
            # Forward pass
            y_pred = self._predict(X)

            # Calculate cost (Mean Squared Error)
            cost = self._compute_cost(y, y_pred)
            self.cost_history.append(cost)

            # Backward pass (gradient calculation)
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Print progress
            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}: Cost = {cost".6f"}")

        print(f"✅ Training complete! Final cost: {self.cost_history[-1]".6f"}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        return self._predict(X)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Internal prediction method"""
        return np.dot(X, self.weights) + self.bias

    def _compute_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Mean Squared Error"""
        return np.mean((y_true - y_pred) ** 2)

    def get_coefficients(self) -> np.ndarray:
        """Get model coefficients"""
        return np.append(self.bias, self.weights)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate R-squared score"""
        y_pred = self.predict(X)
        return 1 - (np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


class LogisticRegression:
    """Custom Logistic Regression implementation"""

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegression':
        """Fit logistic regression using gradient descent"""

        print("\\n🔄 Training Logistic Regression (Gradient Descent)")
        print("-" * 52)

        # Initialize parameters
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent
        for iteration in range(self.n_iterations):
            # Forward pass (sigmoid activation)
            linear_output = self._linear_output(X)
            y_pred = self._sigmoid(linear_output)

            # Calculate cost (Binary Cross-Entropy)
            cost = self._compute_cost(y, y_pred)
            self.cost_history.append(cost)

            # Backward pass
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Print progress
            if (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}: Cost = {cost".6f"}")

        print(f"✅ Training complete! Final cost: {self.cost_history[-1]".6f"}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make binary predictions"""
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        linear_output = self._linear_output(X)
        return self._sigmoid(linear_output)

    def _linear_output(self, X: np.ndarray) -> np.ndarray:
        """Calculate linear combination"""
        return np.dot(X, self.weights) + self.bias

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-z))

    def _compute_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute Binary Cross-Entropy"""
        epsilon = 1e-15  # Prevent log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# 2. DECISION TREES

class DecisionTreeNode:
    """Node class for Decision Tree"""

    def __init__(self, feature_index: int = None, threshold: float = None,
                 left: 'DecisionTreeNode' = None, right: 'DecisionTreeNode' = None,
                 value: float = None, is_leaf: bool = False):
        self.feature_index = feature_index  # Index of feature to split on
        self.threshold = threshold          # Threshold value for split
        self.left = left                    # Left subtree
        self.right = right                  # Right subtree
        self.value = value                  # Predicted value (for leaf nodes)
        self.is_leaf = is_leaf              # Whether this is a leaf node


class DecisionTreeRegressor:
    """Custom Decision Tree Regressor"""

    def __init__(self, max_depth: int = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTreeRegressor':
        """Fit decision tree regressor"""

        print("\\n🌳 Training Decision Tree Regressor")
        print("-" * 35)

        # Initialize feature importances
        self.feature_importances_ = np.zeros(X.shape[1])

        # Build tree
        self.root = self._build_tree(X, y, depth=0)

        print("✅ Decision tree training complete!")
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> DecisionTreeNode:
        """Recursively build decision tree"""

        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or n_labels == 1:
            return DecisionTreeNode(value=np.mean(y), is_leaf=True)

        # Find best split
        best_feature, best_threshold = self._find_best_split(X, y)

        if best_feature is None:
            return DecisionTreeNode(value=np.mean(y), is_leaf=True)

        # Update feature importance
        self.feature_importances_[best_feature] += n_samples

        # Split data
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = X[:, best_feature] > best_threshold

        # Check minimum samples per leaf
        if np.sum(left_indices) < self.min_samples_leaf or \
           np.sum(right_indices) < self.min_samples_leaf:
            return DecisionTreeNode(value=np.mean(y), is_leaf=True)

        # Create child nodes
        left_child = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right_child = self._build_tree(X[right_indices], y[right_indices], depth + 1)

        return DecisionTreeNode(
            feature_index=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child
        )

    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Find the best feature and threshold for splitting"""

        best_feature = None
        best_threshold = None
        best_mse = float('inf')

        for feature_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feature_idx])

            for threshold in thresholds:
                left_indices = X[:, feature_idx] <= threshold
                right_indices = X[:, feature_idx] > threshold

                if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
                    continue

                left_y = y[left_indices]
                right_y = y[right_indices]

                mse = (np.sum((left_y - np.mean(left_y)) ** 2) +
                       np.sum((right_y - np.mean(right_y)) ** 2)) / len(y)

                if mse < best_mse:
                    best_mse = mse
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        return np.array([self._predict_single(x, self.root) for x in X])

    def _predict_single(self, x: np.ndarray, node: DecisionTreeNode) -> float:
        """Predict single sample"""
        if node.is_leaf:
            return node.value

        if x[node.feature_index] <= node.threshold:
            return self._predict_single(x, node.left)
        else:
            return self._predict_single(x, node.right)


class DecisionTreeClassifier:
    """Custom Decision Tree Classifier"""

    def __init__(self, max_depth: int = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTreeClassifier':
        """Fit decision tree classifier"""

        print("\\n🌳 Training Decision Tree Classifier")
        print("-" * 37)

        self.classes_ = np.unique(y)
        self.feature_importances_ = np.zeros(X.shape[1])

        self.root = self._build_tree(X, y, depth=0)

        print("✅ Decision tree training complete!")
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> DecisionTreeNode:
        """Recursively build decision tree"""

        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or n_classes == 1:
            # Return leaf node with majority class
            majority_class = self._majority_class(y)
            return DecisionTreeNode(value=majority_class, is_leaf=True)

        # Find best split
        best_feature, best_threshold = self._find_best_split(X, y)

        if best_feature is None:
            majority_class = self._majority_class(y)
            return DecisionTreeNode(value=majority_class, is_leaf=True)

        # Update feature importance
        self.feature_importances_[best_feature] += n_samples

        # Split data
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = X[:, best_feature] > best_threshold

        # Check minimum samples per leaf
        if np.sum(left_indices) < self.min_samples_leaf or \
           np.sum(right_indices) < self.min_samples_leaf:
            majority_class = self._majority_class(y)
            return DecisionTreeNode(value=majority_class, is_leaf=True)

        # Create child nodes
        left_child = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right_child = self._build_tree(X[right_indices], y[right_indices], depth + 1)

        return DecisionTreeNode(
            feature_index=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child
        )

    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Find best split for classification"""

        best_feature = None
        best_threshold = None
        best_gini = float('inf')

        for feature_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feature_idx])

            for threshold in thresholds:
                left_indices = X[:, feature_idx] <= threshold
                right_indices = X[:, feature_idx] > threshold

                if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
                    continue

                left_y = y[left_indices]
                right_y = y[right_indices]

                gini = self._gini_impurity(left_y, right_y)

                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold

    def _gini_impurity(self, left_y: np.ndarray, right_y: np.ndarray) -> float:
        """Calculate Gini impurity for split"""

        def gini(y):
            if len(y) == 0:
                return 0
            class_counts = np.bincount(y)
            probabilities = class_counts / len(y)
            return 1 - np.sum(probabilities ** 2)

        n_left = len(left_y)
        n_right = len(right_y)
        n_total = n_left + n_right

        return (n_left / n_total) * gini(left_y) + (n_right / n_total) * gini(right_y)

    def _majority_class(self, y: np.ndarray) -> int:
        """Find majority class"""
        return np.bincount(y).argmax()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        return np.array([self._predict_single(x, self.root) for x in X])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (simplified)"""
        predictions = self.predict(X)
        # For simplicity, return 1.0 for predicted class, 0.0 for others
        n_classes = len(self.classes_)
        proba = np.zeros((len(X), n_classes))
        for i, pred in enumerate(predictions):
            class_idx = np.where(self.classes_ == pred)[0][0]
            proba[i, class_idx] = 1.0
        return proba

    def _predict_single(self, x: np.ndarray, node: DecisionTreeNode) -> int:
        """Predict single sample"""
        if node.is_leaf:
            return node.value

        if x[node.feature_index] <= node.threshold:
            return self._predict_single(x, node.left)
        else:
            return self._predict_single(x, node.right)


# 3. RANDOM FOREST

class RandomForestRegressor:
    """Custom Random Forest Regressor"""

    def __init__(self, n_estimators: int = 100, max_depth: int = None,
                 min_samples_split: int = 2, max_features: str = 'sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestRegressor':
        """Fit random forest regressor"""

        print(f"\\n🌲 Training Random Forest Regressor ({self.n_estimators} trees)")
        print("-" * 60)

        self.trees = []
        n_samples, n_features = X.shape

        # Determine number of features to consider
        if self.max_features == 'sqrt':
            n_features_subset = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            n_features_subset = int(np.log2(n_features))
        else:
            n_features_subset = n_features

        # Train individual trees
        for i in range(self.n_estimators):
            print(f"Training tree {i + 1}/{self.n_estimators}...")

            # Bootstrap sampling
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]

            # Create and train tree
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )

            # Select random subset of features
            feature_indices = np.random.choice(n_features, size=n_features_subset, replace=False)
            X_subset = X_bootstrap[:, feature_indices]

            tree.fit(X_subset, y_bootstrap)
            tree.feature_indices = feature_indices  # Store for prediction

            self.trees.append(tree)

        # Calculate feature importances
        self.feature_importances_ = np.zeros(n_features)
        for tree in self.trees:
            if hasattr(tree, 'feature_importances_'):
                # Map back to original feature space
                for i, feat_idx in enumerate(tree.feature_indices):
                    self.feature_importances_[feat_idx] += tree.feature_importances_[i]

        self.feature_importances_ /= self.n_estimators

        print("✅ Random Forest training complete!")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions (average of all trees)"""
        predictions = np.zeros((X.shape[0], self.n_estimators))

        for i, tree in enumerate(self.trees):
            X_subset = X[:, tree.feature_indices]
            predictions[:, i] = tree.predict(X_subset)

        return np.mean(predictions, axis=1)


class RandomForestClassifier:
    """Custom Random Forest Classifier"""

    def __init__(self, n_estimators: int = 100, max_depth: int = None,
                 min_samples_split: int = 2, max_features: str = 'sqrt'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestClassifier':
        """Fit random forest classifier"""

        print(f"\\n🌲 Training Random Forest Classifier ({self.n_estimators} trees)")
        print("-" * 62)

        self.classes_ = np.unique(y)
        self.trees = []
        n_samples, n_features = X.shape

        # Determine number of features to consider
        if self.max_features == 'sqrt':
            n_features_subset = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            n_features_subset = int(np.log2(n_features))
        else:
            n_features_subset = n_features

        # Train individual trees
        for i in range(self.n_estimators):
            print(f"Training tree {i + 1}/{self.n_estimators}...")

            # Bootstrap sampling
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]

            # Create and train tree
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )

            # Select random subset of features
            feature_indices = np.random.choice(n_features, size=n_features_subset, replace=False)
            X_subset = X_bootstrap[:, feature_indices]

            tree.fit(X_subset, y_bootstrap)
            tree.feature_indices = feature_indices  # Store for prediction

            self.trees.append(tree)

        # Calculate feature importances
        self.feature_importances_ = np.zeros(n_features)
        for tree in self.trees:
            if hasattr(tree, 'feature_importances_'):
                # Map back to original feature space
                for i, feat_idx in enumerate(tree.feature_indices):
                    self.feature_importances_[feat_idx] += tree.feature_importances_[i]

        self.feature_importances_ /= self.n_estimators

        print("✅ Random Forest training complete!")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions (majority vote)"""
        predictions = np.zeros((X.shape[0], self.n_estimators))

        for i, tree in enumerate(self.trees):
            X_subset = X[:, tree.feature_indices]
            predictions[:, i] = tree.predict(X_subset)

        # Majority vote
        return self.classes_[np.argmax(np.apply_along_axis(np.bincount, 1, predictions.astype(int)), axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        predictions = np.zeros((X.shape[0], self.n_estimators))

        for i, tree in enumerate(self.trees):
            X_subset = X[:, tree.feature_indices]
            predictions[:, i] = tree.predict(X_subset)

        # Calculate probabilities
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for i in range(X.shape[0]):
            class_counts = np.bincount(predictions[i].astype(int), minlength=len(self.classes_))
            proba[i] = class_counts / self.n_estimators

        return proba


# 4. GRADIENT BOOSTING

class GradientBoostingRegressor:
    """Custom Gradient Boosting Regressor"""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.initial_prediction = None
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GradientBoostingRegressor':
        """Fit gradient boosting regressor"""

        print(f"\\n🚀 Training Gradient Boosting Regressor ({self.n_estimators} trees)")
        print("-" * 68)

        # Initialize with mean prediction
        self.initial_prediction = np.mean(y)
        predictions = np.full_like(y, self.initial_prediction, dtype=float)

        self.trees = []

        for i in range(self.n_estimators):
            # Calculate residuals (negative gradients)
            residuals = y - predictions

            # Fit tree to residuals
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=2)
            tree.fit(X, residuals)

            # Make predictions with this tree
            tree_predictions = tree.predict(X)

            # Update predictions
            predictions += self.learning_rate * tree_predictions

            self.trees.append(tree)

            # Print progress
            if (i + 1) % 20 == 0:
                mse = np.mean(residuals ** 2)
                print(f"Tree {i + 1}/{self.n_estimators}: MSE = {mse".6f"}")

        # Calculate feature importances
        self.feature_importances_ = np.zeros(X.shape[1])
        for tree in self.trees:
            if hasattr(tree, 'feature_importances_'):
                self.feature_importances_ += tree.feature_importances_

        self.feature_importances_ /= self.n_estimators

        print("✅ Gradient Boosting training complete!")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        predictions = np.full(X.shape[0], self.initial_prediction)

        for tree in self.trees:
            tree_predictions = tree.predict(X)
            predictions += self.learning_rate * tree_predictions

        return predictions


# 5. COMPREHENSIVE ML DEMONSTRATION

class ClassicalMLDemonstrator:
    """Comprehensive classical ML algorithms demonstration"""

    def __init__(self):
        self.datasets = self._generate_sample_datasets()

    def _generate_sample_datasets(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Generate sample datasets for demonstration"""

        print("\\n📥 Generating Sample Datasets")
        print("-" * 30)

        # Regression dataset
        X_reg, y_reg = make_regression(
            n_samples=1000, n_features=10, noise=0.1, random_state=42
        )

        # Classification dataset
        X_clf, y_clf = make_classification(
            n_samples=1000, n_features=10, n_informative=5, n_redundant=2,
            n_classes=2, random_state=42
        )

        # Multi-class classification
        X_multi, y_multi = make_classification(
            n_samples=1000, n_features=10, n_informative=5, n_redundant=2,
            n_classes=3, random_state=42
        )

        datasets = {
            'regression': {'X': X_reg, 'y': y_reg},
            'binary_classification': {'X': X_clf, 'y': y_clf},
            'multiclass_classification': {'X': X_multi, 'y': y_multi}
        }

        print("✅ Sample datasets generated:")
        for name, data in datasets.items():
            print(f"  {name}: {data['X'].shape}")

        return datasets

    def demonstrate_linear_regression(self) -> Dict[str, Any]:
        """Demonstrate linear regression"""

        print("\\n📈 LINEAR REGRESSION DEMONSTRATION")
        print("=" * 40)

        data = self.datasets['regression']
        X_train, X_test, y_train, y_test = train_test_split(
            data['X'], data['y'], test_size=0.2, random_state=42
        )

        # Custom implementation
        custom_lr = LinearRegression(learning_rate=0.01, n_iterations=1000)
        custom_lr.fit(X_train, y_train)

        # Predictions
        y_pred_train = custom_lr.predict(X_train)
        y_pred_test = custom_lr.predict(X_test)

        # Metrics
        train_mse = mean_squared_error(y_train, y_pred_train)
        test_mse = mean_squared_error(y_test, y_pred_test)
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)

        print(f"Train MSE: {train_mse".4f"}")
        print(f"Test MSE: {test_mse".4f"}")
        print(f"Train R²: {train_r2".4f"}")
        print(f"Test R²: {test_r2".4f"}")

        # Compare with sklearn
        from sklearn.linear_model import LinearRegression as SklearnLR
        sklearn_lr = SklearnLR()
        sklearn_lr.fit(X_train, y_train)
        sklearn_pred = sklearn_lr.predict(X_test)
        sklearn_mse = mean_squared_error(y_test, sklearn_pred)
        sklearn_r2 = r2_score(y_test, sklearn_pred)

        print(f"\\nSklearn comparison - MSE: {sklearn_mse".4f"}, R²: {sklearn_r2".4f"}")

        return {
            'custom': {'mse': test_mse, 'r2': test_r2},
            'sklearn': {'mse': sklearn_mse, 'r2': sklearn_r2}
        }

    def demonstrate_logistic_regression(self) -> Dict[str, Any]:
        """Demonstrate logistic regression"""

        print("\\n🔄 LOGISTIC REGRESSION DEMONSTRATION")
        print("=" * 40)

        data = self.datasets['binary_classification']
        X_train, X_test, y_train, y_test = train_test_split(
            data['X'], data['y'], test_size=0.2, random_state=42
        )

        # Custom implementation
        custom_lr = LogisticRegression(learning_rate=0.01, n_iterations=1000)
        custom_lr.fit(X_train, y_train)

        # Predictions
        y_pred = custom_lr.predict(X_test)
        y_pred_proba = custom_lr.predict_proba(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Accuracy: {accuracy".4f"}")
        print(f"Precision: {precision".4f"}")
        print(f"Recall: {recall".4f"}")
        print(f"F1-Score: {f1".4f"}")

        # Compare with sklearn
        from sklearn.linear_model import LogisticRegression as SklearnLR
        sklearn_lr = SklearnLR()
        sklearn_lr.fit(X_train, y_train)
        sklearn_pred = sklearn_lr.predict(X_test)
        sklearn_accuracy = accuracy_score(y_test, sklearn_pred)

        print(f"\\nSklearn comparison - Accuracy: {sklearn_accuracy".4f"}")

        return {
            'custom': {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1},
            'sklearn': {'accuracy': sklearn_accuracy}
        }

    def demonstrate_decision_trees(self) -> Dict[str, Any]:
        """Demonstrate decision trees"""

        print("\\n🌳 DECISION TREES DEMONSTRATION")
        print("=" * 35)

        # Regression
        print("\\n📈 Decision Tree Regression:")
        reg_data = self.datasets['regression']
        X_train, X_test, y_train, y_test = train_test_split(
            reg_data['X'], reg_data['y'], test_size=0.2, random_state=42
        )

        tree_reg = DecisionTreeRegressor(max_depth=5)
        tree_reg.fit(X_train, y_train)

        y_pred_reg = tree_reg.predict(X_test)
        mse_reg = mean_squared_error(y_test, y_pred_reg)
        r2_reg = r2_score(y_test, y_pred_reg)

        print(f"Regression - MSE: {mse_reg".4f"}, R²: {r2_reg".4f"}")

        # Classification
        print("\\n🔍 Decision Tree Classification:")
        clf_data = self.datasets['binary_classification']
        X_train, X_test, y_train, y_test = train_test_split(
            clf_data['X'], clf_data['y'], test_size=0.2, random_state=42
        )

        tree_clf = DecisionTreeClassifier(max_depth=5)
        tree_clf.fit(X_train, y_train)

        y_pred_clf = tree_clf.predict(X_test)
        accuracy_clf = accuracy_score(y_test, y_pred_clf)
        f1_clf = f1_score(y_test, y_pred_clf)

        print(f"Classification - Accuracy: {accuracy_clf".4f"}, F1: {f1_clf".4f"}")

        return {
            'regression': {'mse': mse_reg, 'r2': r2_reg},
            'classification': {'accuracy': accuracy_clf, 'f1': f1_clf}
        }

    def demonstrate_random_forest(self) -> Dict[str, Any]:
        """Demonstrate random forest"""

        print("\\n🌲 RANDOM FOREST DEMONSTRATION")
        print("=" * 35)

        # Regression
        print("\\n📈 Random Forest Regression:")
        reg_data = self.datasets['regression']
        X_train, X_test, y_train, y_test = train_test_split(
            reg_data['X'], reg_data['y'], test_size=0.2, random_state=42
        )

        rf_reg = RandomForestRegressor(n_estimators=50, max_depth=10)
        rf_reg.fit(X_train, y_train)

        y_pred_reg = rf_reg.predict(X_test)
        mse_reg = mean_squared_error(y_test, y_pred_reg)
        r2_reg = r2_score(y_test, y_pred_reg)

        print(f"Regression - MSE: {mse_reg".4f"}, R²: {r2_reg".4f"}")
        print(f"Feature importances range: {rf_reg.feature_importances_.min()".4f"} - {rf_reg.feature_importances_.max()".4f"}")

        # Classification
        print("\\n🔍 Random Forest Classification:")
        clf_data = self.datasets['binary_classification']
        X_train, X_test, y_train, y_test = train_test_split(
            clf_data['X'], clf_data['y'], test_size=0.2, random_state=42
        )

        rf_clf = RandomForestClassifier(n_estimators=50, max_depth=10)
        rf_clf.fit(X_train, y_train)

        y_pred_clf = rf_clf.predict(X_test)
        accuracy_clf = accuracy_score(y_test, y_pred_clf)
        f1_clf = f1_score(y_test, y_pred_clf)

        print(f"Classification - Accuracy: {accuracy_clf".4f"}, F1: {f1_clf".4f"}")

        return {
            'regression': {'mse': mse_reg, 'r2': r2_reg},
            'classification': {'accuracy': accuracy_clf, 'f1': f1_clf}
        }

    def demonstrate_gradient_boosting(self) -> Dict[str, Any]:
        """Demonstrate gradient boosting"""

        print("\\n🚀 GRADIENT BOOSTING DEMONSTRATION")
        print("=" * 40)

        # Regression
        print("\\n📈 Gradient Boosting Regression:")
        reg_data = self.datasets['regression']
        X_train, X_test, y_train, y_test = train_test_split(
            reg_data['X'], reg_data['y'], test_size=0.2, random_state=42
        )

        gb_reg = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=3)
        gb_reg.fit(X_train, y_train)

        y_pred_reg = gb_reg.predict(X_test)
        mse_reg = mean_squared_error(y_test, y_pred_reg)
        r2_reg = r2_score(y_test, y_pred_reg)

        print(f"Regression - MSE: {mse_reg".4f"}, R²: {r2_reg".4f"}")
        print(f"Feature importances range: {gb_reg.feature_importances_.min()".4f"} - {gb_reg.feature_importances_.max()".4f"}")

        # Compare with XGBoost (if available)
        try:
            import xgboost as xgb

            print("\\n🔥 XGBoost Comparison:")
            xgb_reg = xgb.XGBRegressor(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=42)
            xgb_reg.fit(X_train, y_train)

            xgb_pred = xgb_reg.predict(X_test)
            xgb_mse = mean_squared_error(y_test, xgb_pred)
            xgb_r2 = r2_score(y_test, xgb_pred)

            print(f"XGBoost - MSE: {xgb_mse".4f"}, R²: {xgb_r2".4f"}")

            return {
                'gradient_boosting': {'mse': mse_reg, 'r2': r2_reg},
                'xgboost': {'mse': xgb_mse, 'r2': xgb_r2}
            }

        except ImportError:
            print("XGBoost not available for comparison")

            return {
                'gradient_boosting': {'mse': mse_reg, 'r2': r2_reg}
            }

    def run_comprehensive_comparison(self) -> Dict[str, Any]:
        """Run comprehensive algorithm comparison"""

        print("\\n🏆 COMPREHENSIVE ALGORITHM COMPARISON")
        print("=" * 45)

        results = {}

        # Linear Regression
        results['linear_regression'] = self.demonstrate_linear_regression()

        # Logistic Regression
        results['logistic_regression'] = self.demonstrate_logistic_regression()

        # Decision Trees
        results['decision_trees'] = self.demonstrate_decision_trees()

        # Random Forest
        results['random_forest'] = self.demonstrate_random_forest()

        # Gradient Boosting
        results['gradient_boosting'] = self.demonstrate_gradient_boosting()

        # Summary comparison
        print("\\n📊 ALGORITHM PERFORMANCE SUMMARY")
        print("-" * 35)

        print("\\nRegression Performance (R²):")
        for algo, metrics in results.items():
            if 'regression' in metrics:
                r2 = metrics['regression'].get('r2', 'N/A')
                print(f"  {algo}: {r2}")

        print("\\nClassification Performance (Accuracy):")
        for algo, metrics in results.items():
            if 'classification' in metrics:
                acc = metrics['classification'].get('accuracy', 'N/A')
                print(f"  {algo}: {acc}")

        return results


# 6. MAIN DEMONSTRATION

def main():
    """Run complete classical ML demonstration"""

    print("🤖 CLASSICAL MACHINE LEARNING - PART 1")
    print("=" * 50)

    # Initialize demonstrator
    demonstrator = ClassicalMLDemonstrator()

    # Run comprehensive comparison
    results = demonstrator.run_comprehensive_comparison()

    print("\\n✅ Classical ML Part 1 demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Implemented Linear and Logistic Regression from scratch")
    print("• Built custom Decision Tree algorithms for regression and classification")
    print("• Created Random Forest ensemble methods")
    print("• Developed Gradient Boosting algorithms")
    print("• Understood mathematical foundations of ML algorithms")
    print("• Compared custom implementations with scikit-learn")

    print("\\n📈 Algorithm Capabilities Demonstrated:")
    print("• Linear Regression: Continuous target prediction with gradient descent")
    print("• Logistic Regression: Binary classification with sigmoid activation")
    print("• Decision Trees: Non-parametric learning with recursive partitioning")
    print("• Random Forest: Ensemble learning with bootstrap aggregation")
    print("• Gradient Boosting: Sequential learning with gradient optimization")

    print("\\n🚀 Ready for Classical ML Part 2:")
    print("• Model evaluation and cross-validation")
    print("• Hyperparameter tuning and optimization")
    print("• Kaggle competition strategies")
    print("• Production ML pipeline development")


if __name__ == "__main__":
    main()
