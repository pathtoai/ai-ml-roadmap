"""
Classical Machine Learning Part 2: Evaluation, Tuning, and Kaggle Competition
Comprehensive model evaluation, hyperparameter optimization, and competition strategies
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, confusion_matrix
from sklearn.metrics import classification_report, roc_curve, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification, make_regression
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. MODEL EVALUATION FRAMEWORK

class ModelEvaluator:
    """Comprehensive model evaluation framework"""

    def __init__(self, X_train: np.ndarray, X_test: np.ndarray,
                 y_train: np.ndarray, y_test: np.ndarray):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def evaluate_classification(self, model, model_name: str = "Model") -> Dict[str, float]:
        """Comprehensive classification evaluation"""

        print(f"\\n📊 Evaluating {model_name} (Classification)")
        print("-" * 45)

        # Make predictions
        y_pred = model.predict(self.X_test)
        y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None

        # Calculate metrics
        metrics = {}

        # Basic metrics
        metrics['accuracy'] = accuracy_score(self.y_test, y_pred)
        metrics['precision'] = precision_score(self.y_test, y_pred, average='weighted')
        metrics['recall'] = recall_score(self.y_test, y_pred, average='weighted')
        metrics['f1_score'] = f1_score(self.y_test, y_pred, average='weighted')

        # ROC AUC (if probabilities available)
        if y_pred_proba is not None:
            try:
                if len(np.unique(self.y_test)) == 2:  # Binary classification
                    metrics['roc_auc'] = roc_auc_score(self.y_test, y_pred_proba)
                else:  # Multi-class
                    metrics['roc_auc'] = roc_auc_score(self.y_test, model.predict_proba(self.X_test), multi_class='ovr')
            except:
                metrics['roc_auc'] = None

        # Cross-validation scores
        cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Display results
        print(f"Accuracy: {metrics['accuracy']".4f"}")
        print(f"Precision: {metrics['precision']".4f"}")
        print(f"Recall: {metrics['recall']".4f"}")
        print(f"F1-Score: {metrics['f1_score']".4f"}")
        if metrics.get('roc_auc') is not None:
            print(f"ROC AUC: {metrics['roc_auc']".4f"}")
        print(f"CV Score: {metrics['cv_mean']".4f"} ± {metrics['cv_std']:".4f"")

        return metrics

    def evaluate_regression(self, model, model_name: str = "Model") -> Dict[str, float]:
        """Comprehensive regression evaluation"""

        print(f"\\n📈 Evaluating {model_name} (Regression)")
        print("-" * 40)

        # Make predictions
        y_pred = model.predict(self.X_test)

        # Calculate metrics
        metrics = {}

        metrics['mse'] = mean_squared_error(self.y_test, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(self.y_test, y_pred)
        metrics['r2_score'] = r2_score(self.y_test, y_pred)

        # Adjusted R-squared
        n = len(self.X_test)
        p = self.X_test.shape[1]
        metrics['adjusted_r2'] = 1 - (1 - metrics['r2_score']) * (n - 1) / (n - p - 1)

        # Cross-validation scores
        cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='r2')
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()

        # Display results
        print(f"MSE: {metrics['mse']".4f"}")
        print(f"RMSE: {metrics['rmse']".4f"}")
        print(f"MAE: {metrics['mae']".4f"}")
        print(f"R² Score: {metrics['r2_score']".4f"}")
        print(f"Adjusted R²: {metrics['adjusted_r2']".4f"}")
        print(f"CV Score: {metrics['cv_mean']".4f"} ± {metrics['cv_std']:".4f"")

        return metrics

    def plot_evaluation_curves(self, model, model_name: str = "Model"):
        """Plot ROC curve and other evaluation plots"""

        print(f"\\n📊 Generating evaluation plots for {model_name}")
        print("-" * 50)

        # ROC Curve (for classification)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if len(np.unique(self.y_test)) == 2 else model.predict_proba(self.X_test)

            if len(np.unique(self.y_test)) == 2:  # Binary classification
                fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
                auc_score = roc_auc_score(self.y_test, y_pred_proba)

                plt.figure(figsize=(10, 6))
                plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc_score".3f"})')
                plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title(f'ROC Curve - {model_name}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()

            # Confusion Matrix
            y_pred = model.predict(self.X_test)
            cm = confusion_matrix(self.y_test, y_pred)

            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=np.unique(self.y_test),
                       yticklabels=np.unique(self.y_test))
            plt.title(f'Confusion Matrix - {model_name}')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.show()

        # Residual Plot (for regression)
        else:
            y_pred = model.predict(self.X_test)

            plt.figure(figsize=(10, 6))
            residuals = self.y_test - y_pred
            plt.scatter(y_pred, residuals, alpha=0.6)
            plt.axhline(y=0, color='red', linestyle='--')
            plt.xlabel('Predicted Values')
            plt.ylabel('Residuals')
            plt.title(f'Residual Plot - {model_name}')
            plt.grid(True, alpha=0.3)
            plt.show()


# 2. HYPERPARAMETER TUNING

class HyperparameterTuner:
    """Comprehensive hyperparameter tuning strategies"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def grid_search_tuning(self, model, param_grid: Dict, model_name: str = "Model") -> Dict:
        """Grid search hyperparameter tuning"""

        print(f"\\n🔍 Grid Search for {model_name}")
        print("-" * 30)

        # Initialize grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='accuracy' if len(np.unique(self.y)) > 2 else 'f1',
            n_jobs=-1, verbose=1
        )

        # Perform grid search
        grid_search.fit(self.X, self.y)

        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_".4f"}")

        # Get results
        results = {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }

        return results

    def random_search_tuning(self, model, param_distributions: Dict,
                           n_iter: int = 100, model_name: str = "Model") -> Dict:
        """Random search hyperparameter tuning"""

        print(f"\\n🎲 Random Search for {model_name} ({n_iter} iterations)")
        print("-" * 55)

        # Initialize random search
        random_search = RandomizedSearchCV(
            model, param_distributions, n_iter=n_iter, cv=5,
            scoring='accuracy' if len(np.unique(self.y)) > 2 else 'f1',
            n_jobs=-1, random_state=42, verbose=1
        )

        # Perform random search
        random_search.fit(self.X, self.y)

        print(f"Best parameters: {random_search.best_params_}")
        print(f"Best cross-validation score: {random_search.best_score_".4f"}")

        # Get results
        results = {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'cv_results': random_search.cv_results_
        }

        return results

    def optuna_tuning(self, model_class, param_space: Dict,
                     n_trials: int = 100, model_name: str = "Model") -> Dict:
        """Optuna hyperparameter optimization"""

        print(f"\\n🎯 Optuna Optimization for {model_name} ({n_trials} trials)")
        print("-" * 60)

        try:
            import optuna

            def objective(trial):
                # Sample parameters
                params = {}
                for param_name, param_info in param_space.items():
                    if param_info['type'] == 'int':
                        params[param_name] = trial.suggest_int(
                            param_name, param_info['low'], param_info['high']
                        )
                    elif param_info['type'] == 'float':
                        params[param_name] = trial.suggest_float(
                            param_name, param_info['low'], param_info['high'],
                            log=param_info.get('log', False)
                        )
                    elif param_info['type'] == 'categorical':
                        params[param_name] = trial.suggest_categorical(
                            param_name, param_info['choices']
                        )

                # Create and evaluate model
                model = model_class(**params)

                # Cross-validation
                scores = cross_val_score(
                    model, self.X, self.y, cv=5,
                    scoring='accuracy' if len(np.unique(self.y)) > 2 else 'f1'
                )

                return scores.mean()

            # Create study
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=n_trials)

            print(f"Best parameters: {study.best_params}")
            print(f"Best value: {study.best_value".4f"}")

            # Plot optimization history
            plt.figure(figsize=(10, 6))
            optuna.visualization.plot_optimization_history(study)
            plt.title(f'Optuna Optimization History - {model_name}')
            plt.show()

            results = {
                'best_params': study.best_params,
                'best_score': study.best_value,
                'study': study
            }

            return results

        except ImportError:
            print("❌ Optuna not installed. Install with: pip install optuna")
            return {}

    def compare_tuning_methods(self) -> Dict[str, Any]:
        """Compare different tuning methods"""

        print("\\n⚖️  COMPARING HYPERPARAMETER TUNING METHODS")
        print("=" * 50)

        results = {}

        # Example: Random Forest tuning
        rf = RandomForestClassifier(random_state=42)

        # Parameter grids
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

        param_distributions = {
            'n_estimators': [50, 100, 150, 200, 250],
            'max_depth': [5, 10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10, 15],
            'min_samples_leaf': [1, 2, 4, 6]
        }

        optuna_space = {
            'n_estimators': {'type': 'int', 'low': 50, 'high': 300},
            'max_depth': {'type': 'int', 'low': 5, 'high': 30},
            'min_samples_split': {'type': 'int', 'low': 2, 'high': 20},
            'min_samples_leaf': {'type': 'int', 'low': 1, 'high': 10}
        }

        # Grid Search
        print("\\n1. Grid Search:")
        grid_results = self.grid_search_tuning(rf, param_grid, "Random Forest")
        results['grid_search'] = grid_results

        # Random Search
        print("\\n2. Random Search:")
        random_results = self.random_search_tuning(rf, param_distributions, n_iter=20, model_name="Random Forest")
        results['random_search'] = random_results

        # Optuna (if available)
        print("\\n3. Optuna Optimization:")
        optuna_results = self.optuna_tuning(RandomForestClassifier, optuna_space, n_trials=20, model_name="Random Forest")
        results['optuna'] = optuna_results

        # Compare results
        print("\\n🏆 TUNING METHODS COMPARISON")
        print("-" * 30)

        print("Method\\t\\tBest Score\\tParameters")
        print("-" * 50)

        for method, result in results.items():
            if result:
                score = result.get('best_score', 'N/A')
                params = str(result.get('best_params', {}))
                print(f"{method"15"}\\t{score".4f"}\\t{params[:50]}...")

        return results


# 3. KAGGLE COMPETITION STRATEGIES

class KaggleCompetitionFramework:
    """Framework for Kaggle competition success"""

    def __init__(self, competition_data: pd.DataFrame, target_column: str):
        self.data = competition_data
        self.target = target_column
        self.X = self.data.drop(columns=[target_column])
        self.y = self.data[target_column]

    def exploratory_data_analysis(self) -> Dict[str, Any]:
        """Comprehensive EDA for competition"""

        print("\\n🔍 KAGGLE EDA FRAMEWORK")
        print("-" * 25)

        analysis = {
            'dataset_info': {
                'shape': self.data.shape,
                'features': len(self.X.columns),
                'target_distribution': self.y.value_counts().to_dict(),
                'missing_values': self.data.isnull().sum().sum()
            },
            'feature_analysis': {},
            'target_analysis': {},
            'feature_importance': {}
        }

        # Feature analysis
        for col in self.X.columns:
            if self.X[col].dtype in ['int64', 'float64']:
                analysis['feature_analysis'][col] = {
                    'type': 'numeric',
                    'mean': self.X[col].mean(),
                    'std': self.X[col].std(),
                    'missing': self.X[col].isnull().sum()
                }
            else:
                analysis['feature_analysis'][col] = {
                    'type': 'categorical',
                    'unique': self.X[col].nunique(),
                    'missing': self.X[col].isnull().sum()
                }

        # Target analysis
        if self.y.dtype in ['int64', 'float64']:
            analysis['target_analysis'] = {
                'type': 'numeric',
                'mean': self.y.mean(),
                'std': self.y.std(),
                'distribution': 'normal' if abs(self.y.skew()) < 0.5 else 'skewed'
            }
        else:
            analysis['target_analysis'] = {
                'type': 'categorical',
                'classes': len(self.y.unique()),
                'class_balance': self.y.value_counts(normalize=True).to_dict()
            }

        print(f"Dataset: {analysis['dataset_info']['shape']}")
        print(f"Features: {analysis['dataset_info']['features']}")
        print(f"Target classes: {len(analysis['target_analysis'].get('classes', []))}")

        return analysis

    def feature_engineering_pipeline(self) -> pd.DataFrame:
        """Complete feature engineering pipeline"""

        print("\\n🔧 FEATURE ENGINEERING PIPELINE")
        print("-" * 35)

        df_engineered = self.X.copy()

        # 1. Handle missing values
        print("1. Handling missing values...")
        for col in df_engineered.columns:
            if df_engineered[col].isnull().sum() > 0:
                if df_engineered[col].dtype in ['int64', 'float64']:
                    df_engineered[col].fillna(df_engineered[col].median(), inplace=True)
                else:
                    df_engineered[col].fillna(df_engineered[col].mode()[0], inplace=True)

        # 2. Create new features
        print("2. Creating new features...")

        # Numeric feature interactions
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns
        for i, col1 in enumerate(numeric_cols):
            for col2 in numeric_cols[i+1:i+3]:  # Limit interactions
                df_engineered[f'{col1}_{col2}_ratio'] = df_engineered[col1] / (df_engineered[col2] + 1e-8)

        # Categorical encoding
        categorical_cols = df_engineered.select_dtypes(include=['object']).columns
        for col in categorical_cols[:3]:  # Limit to avoid explosion
            df_engineered = pd.get_dummies(df_engineered, columns=[col], prefix=col, drop_first=True)

        print(f"✅ Feature engineering complete. New shape: {df_engineered.shape}")

        return df_engineered

    def model_selection_strategy(self, X_fe: pd.DataFrame) -> Dict[str, Any]:
        """Model selection and comparison strategy"""

        print("\\n🎯 MODEL SELECTION STRATEGY")
        print("-" * 30)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_fe, self.y, test_size=0.2, random_state=42, stratify=self.y if self.y.dtype == 'object' else None
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Models to compare
        models = {
            'Logistic Regression': LogisticRegression(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42)
        }

        results = {}

        for name, model in models.items():
            print(f"\\nTraining {name}...")

            # Train model
            model.fit(X_train_scaled, y_train)

            # Evaluate
            if self.y.dtype in ['int64', 'float64']:  # Regression
                y_pred = model.predict(X_test_scaled)
                score = r2_score(y_test, y_pred)
                metric_name = 'R² Score'
            else:  # Classification
                y_pred = model.predict(X_test_scaled)
                score = f1_score(y_test, y_pred, average='weighted')
                metric_name = 'F1 Score'

            results[name] = {
                'model': model,
                'score': score,
                'predictions': y_pred
            }

            print(f"{name} - {metric_name}: {score".4f"}")

        # Select best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['score'])
        best_model = results[best_model_name]

        print(f"\\n🏆 Best Model: {best_model_name} ({best_model['score']".4f"})")

        return {
            'model_comparison': results,
            'best_model': best_model,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled,
            'scaler': scaler
        }

    def ensemble_strategies(self, model_results: Dict) -> Dict[str, Any]:
        """Ensemble learning strategies"""

        print("\\n🤝 ENSEMBLE STRATEGIES")
        print("-" * 25)

        # Extract models and predictions
        models = {name: result['model'] for name, result in model_results.items()}
        predictions = {name: result['predictions'] for name, result in model_results.items()}

        # Simple averaging (for classification probabilities)
        ensemble_pred = None

        if hasattr(list(models.values())[0], 'predict_proba'):
            print("Creating probability-based ensemble...")

            # Get probabilities from each model
            probas = []
            for name, model in models.items():
                proba = model.predict_proba(model_results['X_test_scaled'])
                probas.append(proba)

            # Average probabilities
            ensemble_proba = np.mean(probas, axis=0)
            ensemble_pred = np.argmax(ensemble_proba, axis=1)

            # Map back to original labels if needed
            if hasattr(list(models.values())[0], 'classes_'):
                ensemble_pred = list(models.values())[0].classes_[ensemble_pred]

        # Majority voting (for hard predictions)
        else:
            print("Creating voting-based ensemble...")

            # Stack predictions
            pred_array = np.column_stack(list(predictions.values()))

            # Majority vote
            ensemble_pred = []
            for i in range(pred_array.shape[0]):
                votes = pred_array[i]
                majority_vote = np.bincount(votes).argmax()
                ensemble_pred.append(majority_vote)

        # Evaluate ensemble
        if ensemble_pred is not None:
            ensemble_score = f1_score(self.y.iloc[-len(ensemble_pred):], ensemble_pred, average='weighted')
            print(f"Ensemble F1 Score: {ensemble_score".4f"}")

            return {
                'ensemble_predictions': ensemble_pred,
                'ensemble_score': ensemble_score,
                'base_models': models
            }

        return {}

    def cross_validation_strategy(self, model, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Advanced cross-validation strategies"""

        print("\\n🔄 CROSS-VALIDATION STRATEGIES")
        print("-" * 35)

        # Different CV strategies
        cv_strategies = {
            'KFold': KFold(n_splits=5, shuffle=True, random_state=42),
            'StratifiedKFold': StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        }

        results = {}

        for cv_name, cv in cv_strategies.items():
            print(f"\\n{cv_name}:")

            # Determine scoring metric
            if y.dtype in ['int64', 'float64']:
                scoring = 'r2'
                metric_name = 'R² Score'
            else:
                scoring = 'f1_weighted'
                metric_name = 'F1 Score'

            # Cross-validation
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)

            results[cv_name] = {
                'scores': scores,
                'mean': scores.mean(),
                'std': scores.std()
            }

            print(f"  {metric_name}: {scores.mean()".4f"} ± {scores.std():".4f"")

        # Plot CV results
        plt.figure(figsize=(10, 6))

        cv_names = list(results.keys())
        means = [results[cv]['mean'] for cv in cv_names]
        stds = [results[cv]['std'] for cv in cv_names]

        plt.bar(cv_names, means, yerr=stds, capsize=5, alpha=0.7)
        plt.title('Cross-Validation Strategy Comparison')
        plt.ylabel('Score')
        plt.grid(True, alpha=0.3)
        plt.show()

        return results

    def create_submission_format(self, model, X_test: pd.DataFrame,
                               submission_columns: List[str] = None) -> pd.DataFrame:
        """Create Kaggle submission format"""

        print("\\n📤 CREATING SUBMISSION FORMAT")
        print("-" * 35)

        # Make predictions
        if hasattr(model, 'predict_proba') and len(np.unique(self.y)) > 2:
            # Multi-class: use probabilities
            predictions = model.predict_proba(X_test)
            if submission_columns:
                submission_df = pd.DataFrame(predictions, columns=submission_columns)
            else:
                submission_df = pd.DataFrame(predictions,
                                           columns=[f'Class_{i}' for i in range(predictions.shape[1])])
        else:
            # Binary or regression: use predictions
            predictions = model.predict(X_test)
            if submission_columns:
                submission_df = pd.DataFrame(predictions, columns=submission_columns)
            else:
                submission_df = pd.DataFrame(predictions, columns=['Prediction'])

        print(f"✅ Submission format created: {submission_df.shape}")

        return submission_df


# 4. COMPREHENSIVE ML WORKFLOW

class MLWorkflow:
    """Complete ML workflow for competitions"""

    def __init__(self, data: pd.DataFrame, target_column: str):
        self.data = data
        self.target = target_column
        self.kaggle_framework = KaggleCompetitionFramework(data, target_column)

    def run_complete_workflow(self) -> Dict[str, Any]:
        """Run complete ML competition workflow"""

        print("🚀 COMPLETE ML COMPETITION WORKFLOW")
        print("=" * 45)

        results = {}

        # 1. Exploratory Data Analysis
        print("\\n1. EXPLORATORY DATA ANALYSIS")
        print("-" * 30)

        eda_results = self.kaggle_framework.exploratory_data_analysis()
        results['eda'] = eda_results

        # 2. Feature Engineering
        print("\\n2. FEATURE ENGINEERING")
        print("-" * 25)

        X_engineered = self.kaggle_framework.feature_engineering_pipeline()
        results['features'] = X_engineered

        # 3. Model Selection
        print("\\n3. MODEL SELECTION")
        print("-" * 20)

        model_results = self.kaggle_framework.model_selection_strategy(X_engineered)
        results['models'] = model_results

        # 4. Ensemble Methods
        print("\\n4. ENSEMBLE METHODS")
        print("-" * 20)

        ensemble_results = self.kaggle_framework.ensemble_strategies(model_results['model_comparison'])
        results['ensemble'] = ensemble_results

        # 5. Cross-Validation
        print("\\n5. CROSS-VALIDATION")
        print("-" * 20)

        best_model = model_results['best_model']['model']
        cv_results = self.kaggle_framework.cross_validation_strategy(best_model, X_engineered, self.data[self.target])
        results['cross_validation'] = cv_results

        # 6. Final Model Training
        print("\\n6. FINAL MODEL TRAINING")
        print("-" * 25)

        # Train on full dataset
        final_model = best_model.__class__(**best_model.get_params())
        final_model.fit(X_engineered, self.data[self.target])

        # Create submission format (if test data available)
        submission_df = self.kaggle_framework.create_submission_format(final_model, X_engineered)

        results['final_model'] = final_model
        results['submission'] = submission_df

        print("\\n✅ Complete workflow finished!")
        print(f"📊 Best model score: {model_results['best_model']['score']".4f"}")

        return results


# 5. MAIN DEMONSTRATION

def main():
    """Run complete classical ML Part 2 demonstration"""

    print("🤖 CLASSICAL MACHINE LEARNING - PART 2")
    print("=" * 50)

    # Generate sample competition-style data
    print("\\n📥 GENERATING COMPETITION DATA")
    print("-" * 35)

    # Sample dataset (inspired by Titanic competition)
    np.random.seed(42)
    n_samples = 2000

    data = {
        'PassengerId': range(1, n_samples + 1),
        'Pclass': np.random.choice([1, 2, 3], n_samples, p=[0.24, 0.21, 0.55]),
        'Sex': np.random.choice(['male', 'female'], n_samples),
        'Age': np.random.normal(30, 15, n_samples).clip(0, 80),
        'SibSp': np.random.randint(0, 9, n_samples),
        'Parch': np.random.randint(0, 7, n_samples),
        'Fare': np.random.exponential(32, n_samples),
        'Embarked': np.random.choice(['S', 'C', 'Q'], n_samples, p=[0.72, 0.19, 0.09]),
        'Survived': np.random.choice([0, 1], n_samples, p=[0.62, 0.38])  # Binary target
    }

    df = pd.DataFrame(data)

    # Initialize workflow
    workflow = MLWorkflow(df, 'Survived')

    # Run complete workflow
    results = workflow.run_complete_workflow()

    print("\\n✅ Classical ML Part 2 demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered comprehensive model evaluation techniques")
    print("• Implemented advanced hyperparameter tuning strategies")
    print("• Built complete Kaggle competition workflows")
    print("• Applied ensemble learning and cross-validation")
    print("• Created production-ready ML pipelines")

    print("\\n🏆 Competition Strategies Demonstrated:")
    print("• Systematic EDA and feature engineering")
    print("• Model selection and comparison frameworks")
    print("• Ensemble methods for improved performance")
    print("• Cross-validation for robust evaluation")
    print("• Submission format creation and validation")

    print("\\n🚀 Ready for Deep Learning & NLP:")
    print("• Neural networks and backpropagation")
    print("• CNNs for computer vision")
    print("• RNNs for sequence data")
    print("• Transformers and transfer learning")


if __name__ == "__main__":
    main()
