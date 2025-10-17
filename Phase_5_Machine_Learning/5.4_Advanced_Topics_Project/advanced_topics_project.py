"""
Advanced ML Topics: Model Interpretation, Imbalanced Data, Ensembling & Project Planning
Advanced techniques for production-ready machine learning systems
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. MODEL INTERPRETATION TECHNIQUES

class ModelInterpreter:
    """Comprehensive model interpretation toolkit"""

    def __init__(self, model, X_train: np.ndarray, X_test: np.ndarray,
                 y_train: np.ndarray, y_test: np.ndarray, feature_names: List[str] = None):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names or [f'Feature_{i}' for i in range(X_train.shape[1])]

    def permutation_importance(self, n_repeats: int = 10) -> Dict[str, Any]:
        """Calculate permutation feature importance"""

        print("\\n🔄 CALCULATING PERMUTATION IMPORTANCE")
        print("-" * 40)

        # Get baseline score
        baseline_score = self.model.score(self.X_test, self.y_test)

        # Calculate importance for each feature
        importances = []
        feature_names_sorted = []

        for i, feature_name in enumerate(self.feature_names):
            scores = []

            for _ in range(n_repeats):
                # Create permuted version of this feature
                X_permuted = self.X_test.copy()
                np.random.shuffle(X_permuted[:, i])

                # Calculate score with permuted feature
                permuted_score = self.model.score(X_permuted, self.y_test)
                scores.append(baseline_score - permuted_score)

            importance = np.mean(scores)
            importances.append(importance)
            feature_names_sorted.append(feature_name)

            print(f"{feature_name"15"}: {importance".6f"}")

        # Sort by importance
        indices = np.argsort(importances)[::-1]
        sorted_importances = [importances[i] for i in indices]
        sorted_names = [feature_names_sorted[i] for i in indices]

        # Plot results
        plt.figure(figsize=(10, 6))
        plt.barh(sorted_names[:15], sorted_importances[:15])  # Top 15
        plt.title('Permutation Feature Importance')
        plt.xlabel('Importance')
        plt.grid(True, alpha=0.3)
        plt.show()

        return {
            'importances': dict(zip(self.feature_names, importances)),
            'sorted_features': sorted_names,
            'sorted_importances': sorted_importances
        }

    def partial_dependence_plot(self, features: List[str], grid_resolution: int = 50) -> None:
        """Create partial dependence plots"""

        print("\\n📊 GENERATING PARTIAL DEPENDENCE PLOTS")
        print("-" * 40)

        feature_indices = [self.feature_names.index(f) for f in features]

        fig, axes = plt.subplots(1, len(features), figsize=(5*len(features), 4))

        if len(features) == 1:
            axes = [axes]

        for i, (feature, feature_idx) in enumerate(zip(features, feature_indices)):
            # Create grid of values for this feature
            feature_min = self.X_train[:, feature_idx].min()
            feature_max = self.X_train[:, feature_idx].max()
            grid_values = np.linspace(feature_min, feature_max, grid_resolution)

            # Calculate partial dependence
            pd_values = []

            for value in grid_values:
                # Create dataset with fixed feature value
                X_modified = self.X_test.copy()
                X_modified[:, feature_idx] = value

                # Get predictions
                predictions = self.model.predict_proba(X_modified)[:, 1] if hasattr(self.model, 'predict_proba') else self.model.predict(X_modified)

                # For binary classification, use positive class probability
                if hasattr(self.model, 'predict_proba'):
                    avg_prediction = np.mean(predictions)
                else:
                    avg_prediction = np.mean(predictions)

                pd_values.append(avg_prediction)

            # Plot
            axes[i].plot(grid_values, pd_values)
            axes[i].set_xlabel(feature)
            axes[i].set_ylabel('Partial dependence')
            axes[i].set_title(f'Partial Dependence - {feature}')
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def shap_values_approximation(self, n_samples: int = 100) -> Dict[str, Any]:
        """Approximate SHAP values for model interpretation"""

        print("\\n🎯 APPROXIMATING SHAP VALUES")
        print("-" * 30)

        try:
            # This is a simplified SHAP approximation
            # In practice, you'd use the shap library

            n_features = len(self.feature_names)
            shap_values = np.zeros((len(self.X_test[:n_samples]), n_features))
            base_value = np.mean(self.model.predict(self.X_train))

            for i in range(n_samples):
                for j in range(n_features):
                    # Create version without feature j
                    X_without = self.X_test[i].copy()
                    X_without[j] = self.X_train[:, j].mean()  # Replace with mean

                    # Create version with feature j
                    X_with = self.X_test[i].copy()

                    # Calculate SHAP contribution (simplified)
                    pred_with = self.model.predict(X_with.reshape(1, -1))[0]
                    pred_without = self.model.predict(X_without.reshape(1, -1))[0]

                    shap_values[i, j] = (pred_with - pred_without) / 2

            # Average absolute SHAP values for feature importance
            mean_shap = np.mean(np.abs(shap_values), axis=0)

            # Plot SHAP summary
            plt.figure(figsize=(10, 6))

            # Sort features by importance
            sorted_idx = np.argsort(mean_shap)[::-1]
            sorted_features = [self.feature_names[i] for i in sorted_idx]
            sorted_shap = mean_shap[sorted_idx]

            plt.barh(sorted_features[:15], sorted_shap[:15])
            plt.title('SHAP Feature Importance (Approximation)')
            plt.xlabel('Mean |SHAP value|')
            plt.grid(True, alpha=0.3)
            plt.show()

            return {
                'shap_values': shap_values,
                'mean_shap': dict(zip(self.feature_names, mean_shap)),
                'base_value': base_value
            }

        except Exception as e:
            print(f"❌ SHAP approximation failed: {e}")
            return {}

    def lime_explanation(self, instance_idx: int = 0) -> Dict[str, Any]:
        """LIME-style local explanation"""

        print("\\n🔍 LIME-STYLE LOCAL EXPLANATION")
        print("-" * 35)

        # Select instance to explain
        instance = self.X_test[instance_idx]
        true_prediction = self.y_test[instance_idx] if hasattr(self, 'y_test') else "Unknown"

        print(f"Explaining instance {instance_idx}")
        print(f"True label: {true_prediction}")

        # Generate local neighborhood (simplified LIME)
        n_neighbors = 100
        weights = np.random.exponential(1, n_neighbors)  # Distance-based weights

        # Create perturbed instances
        neighbors = []
        for _ in range(n_neighbors):
            # Perturb the instance
            perturbed = instance + np.random.normal(0, 0.1, len(instance))

            # Get prediction
            pred = self.model.predict(perturbed.reshape(1, -1))[0]

            neighbors.append({
                'instance': perturbed,
                'prediction': pred,
                'weight': 1.0  # Simplified weight
            })

        # Fit local linear model (simplified)
        X_neighbors = np.array([n['instance'] for n in neighbors])
        y_neighbors = np.array([n['prediction'] for n in neighbors])

        # Simple linear regression for explanation
        from sklearn.linear_model import LinearRegression
        explainer = LinearRegression()
        explainer.fit(X_neighbors, y_neighbors)

        # Get feature contributions
        contributions = explainer.coef_

        print("\\nFeature Contributions:")
        for i, (name, contrib) in enumerate(zip(self.feature_names, contributions)):
            print(f"{name"15"}: {contrib"+.4f"}")

        # Plot explanation
        plt.figure(figsize=(10, 6))
        sorted_idx = np.argsort(contributions)[::-1]
        sorted_features = [self.feature_names[i] for i in sorted_idx]
        sorted_contributions = contributions[sorted_idx]

        colors = ['green' if x > 0 else 'red' for x in sorted_contributions]
        plt.barh(sorted_features[:10], sorted_contributions[:10], color=colors)
        plt.title(f'LIME-style Explanation for Instance {instance_idx}')
        plt.xlabel('Contribution to Prediction')
        plt.grid(True, alpha=0.3)
        plt.show()

        return {
            'instance': instance,
            'true_prediction': true_prediction,
            'contributions': dict(zip(self.feature_names, contributions)),
            'local_model': explainer
        }


# 2. IMBALANCED DATA HANDLING

class ImbalancedDataHandler:
    """Comprehensive strategies for handling imbalanced datasets"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def analyze_class_distribution(self) -> Dict[str, Any]:
        """Analyze class distribution and imbalance"""

        print("\\n📊 ANALYZING CLASS DISTRIBUTION")
        print("-" * 35)

        unique_classes, class_counts = np.unique(self.y, return_counts=True)

        # Calculate imbalance metrics
        total_samples = len(self.y)
        class_percentages = class_counts / total_samples * 100

        # Imbalance ratio (majority class / minority class)
        imbalance_ratio = class_counts.max() / class_counts.min()

        # Calculate entropy (measure of balance)
        class_probs = class_counts / total_samples
        entropy = -np.sum(class_probs * np.log2(class_probs + 1e-10))

        print(f"Total samples: {total_samples}")
        print(f"Number of classes: {len(unique_classes)}")
        print(f"Imbalance ratio: {imbalance_ratio".2f"}")
        print(f"Class distribution entropy: {entropy".4f"}")

        # Plot class distribution
        plt.figure(figsize=(10, 6))
        bars = plt.bar(unique_classes, class_counts, alpha=0.7)
        plt.title('Class Distribution')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.grid(True, alpha=0.3)

        # Add percentage labels
        for bar, count, pct in zip(bars, class_counts, class_percentages):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f'{count}\\n({pct".1f"}%)', ha='center', va='bottom')

        plt.show()

        return {
            'class_counts': dict(zip(unique_classes, class_counts)),
            'class_percentages': dict(zip(unique_classes, class_percentages)),
            'imbalance_ratio': imbalance_ratio,
            'entropy': entropy,
            'is_imbalanced': imbalance_ratio > 1.5  # Threshold for imbalance
        }

    def apply_sampling_techniques(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Apply various sampling techniques"""

        print("\\n🔧 APPLYING SAMPLING TECHNIQUES")
        print("-" * 35)

        sampling_results = {}

        # 1. Random Oversampling
        print("1. Random Oversampling...")
        from imblearn.over_sampling import RandomOverSampler

        ros = RandomOverSampler(random_state=42)
        X_ros, y_ros = ros.fit_resample(self.X, self.y)
        sampling_results['random_oversampling'] = (X_ros, y_ros)

        # 2. SMOTE (Synthetic Minority Oversampling Technique)
        print("2. SMOTE...")
        try:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=42, k_neighbors=5)
            X_smote, y_smote = smote.fit_resample(self.X, self.y)
            sampling_results['smote'] = (X_smote, y_smote)
        except ImportError:
            print("   SMOTE not available (install imbalanced-learn)")

        # 3. Random Undersampling
        print("3. Random Undersampling...")
        from imblearn.under_sampling import RandomUnderSampler

        rus = RandomUnderSampler(random_state=42)
        X_rus, y_rus = rus.fit_resample(self.X, self.y)
        sampling_results['random_undersampling'] = (X_rus, y_rus)

        # 4. Tomek Links (undersampling)
        print("4. Tomek Links...")
        try:
            from imblearn.under_sampling import TomekLinks

            tl = TomekLinks()
            X_tl, y_tl = tl.fit_resample(self.X, self.y)
            sampling_results['tomek_links'] = (X_tl, y_tl)
        except ImportError:
            print("   Tomek Links not available (install imbalanced-learn)")

        # Compare distributions
        print("\\n📈 SAMPLING RESULTS COMPARISON")
        print("-" * 35)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Class Distribution After Sampling')

        methods = list(sampling_results.keys())
        for i, method in enumerate(methods[:4]):
            ax = axes[i//2, i%2]
            _, y_sampled = sampling_results[method]
            unique, counts = np.unique(y_sampled, return_counts=True)

            ax.bar(unique, counts, alpha=0.7)
            ax.set_title(method.replace('_', ' ').title())
            ax.set_xlabel('Class')
            ax.set_ylabel('Count')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return sampling_results

    def evaluate_sampling_effectiveness(self, sampling_results: Dict[str, Tuple]) -> Dict[str, Any]:
        """Evaluate effectiveness of sampling techniques"""

        print("\\n⚖️ EVALUATING SAMPLING EFFECTIVENESS")
        print("-" * 40)

        evaluation_results = {}

        # Split original data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=42, stratify=self.y
        )

        # Test different sampling methods
        for method_name, (X_resampled, y_resampled) in sampling_results.items():
            print(f"\\nEvaluating {method_name}...")

            # Split resampled data
            X_train_res, X_test_res, y_train_res, y_test_res = train_test_split(
                X_resampled, y_resampled, test_size=0.3, random_state=42, stratify=y_resampled
            )

            # Train model
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train_res, y_train_res)

            # Evaluate
            y_pred = model.predict(X_test_res)

            metrics = {
                'accuracy': accuracy_score(y_test_res, y_pred),
                'precision': precision_score(y_test_res, y_pred, average='weighted'),
                'recall': recall_score(y_test_res, y_pred, average='weighted'),
                'f1': f1_score(y_test_res, y_pred, average='weighted')
            }

            evaluation_results[method_name] = metrics

            print(f"  Accuracy: {metrics['accuracy']".4f"}")
            print(f"  F1-Score: {metrics['f1']".4f"}")

        # Summary comparison
        print("\\n🏆 SAMPLING METHODS COMPARISON")
        print("-" * 35)

        print("Method\\t\\t\\tAccuracy\\tF1-Score")
        print("-" * 50)

        for method, metrics in evaluation_results.items():
            print(f"{method"20"}\\t{metrics['accuracy']".6f"}\\t{metrics['f1']".6f"}")

        return evaluation_results


# 3. ADVANCED ENSEMBLING

class AdvancedEnsembler:
    """Advanced ensemble learning techniques"""

    def __init__(self, base_models: Dict[str, Any]):
        self.base_models = base_models
        self.ensemble_models = {}

    def create_voting_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> VotingClassifier:
        """Create hard/soft voting ensemble"""

        print("\\n🗳️  CREATING VOTING ENSEMBLE")
        print("-" * 30)

        # Create voting classifier
        voting_clf = VotingClassifier(
            estimators=list(self.base_models.items()),
            voting='soft' if all(hasattr(model, 'predict_proba') for model in self.base_models.values()) else 'hard'
        )

        # Train ensemble
        voting_clf.fit(X_train, y_train)
        self.ensemble_models['voting'] = voting_clf

        print("✅ Voting ensemble created")

        return voting_clf

    def create_stacking_ensemble(self, X_train: np.ndarray, y_train: np.ndarray,
                               meta_model=None) -> StackingClassifier:
        """Create stacking ensemble"""

        print("\\n📚 CREATING STACKING ENSEMBLE")
        print("-" * 32)

        if meta_model is None:
            meta_model = LogisticRegression()

        # Create stacking classifier
        stacking_clf = StackingClassifier(
            estimators=list(self.base_models.items()),
            final_estimator=meta_model,
            cv=5
        )

        # Train ensemble
        stacking_clf.fit(X_train, y_train)
        self.ensemble_models['stacking'] = stacking_clf

        print("✅ Stacking ensemble created")

        return stacking_clf

    def create_boosting_ensemble(self, X_train: np.ndarray, y_train: np.ndarray) -> AdaBoostClassifier:
        """Create adaptive boosting ensemble"""

        print("\\n🚀 CREATING BOOSTING ENSEMBLE")
        print("-" * 32)

        # Use decision stumps as base learners
        from sklearn.tree import DecisionTreeClassifier

        boosting_clf = AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=100,
            learning_rate=1.0,
            random_state=42
        )

        # Train ensemble
        boosting_clf.fit(X_train, y_train)
        self.ensemble_models['boosting'] = boosting_clf

        print("✅ Boosting ensemble created")

        return boosting_clf

    def compare_ensembles(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Compare different ensemble methods"""

        print("\\n⚖️  COMPARING ENSEMBLE METHODS")
        print("-" * 35)

        results = {}

        for name, model in self.ensemble_models.items():
            print(f"\\nEvaluating {name} ensemble...")

            # Make predictions
            y_pred = model.predict(X_test)

            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1': f1_score(y_test, y_pred, average='weighted')
            }

            results[name] = metrics

            print(f"  Accuracy: {metrics['accuracy']".4f"}")
            print(f"  F1-Score: {metrics['f1']".4f"}")

        # Summary
        print("\\n🏆 ENSEMBLE PERFORMANCE SUMMARY")
        print("-" * 35)

        print("Ensemble\\t\\tAccuracy\\tF1-Score")
        print("-" * 40)

        for ensemble, metrics in results.items():
            print(f"{ensemble"12"}\\t{metrics['accuracy']".6f"}\\t{metrics['f1']".6f"}")

        return results


# 4. PROJECT PLANNING FRAMEWORK

class MLProjectPlanner:
    """Framework for planning ML projects"""

    def __init__(self):
        self.project_templates = self._create_project_templates()

    def _create_project_templates(self) -> Dict[str, Dict[str, Any]]:
        """Create project planning templates"""

        templates = {
            'kaggle_competition': {
                'name': 'Kaggle Competition Entry',
                'phases': [
                    'Problem Understanding & EDA',
                    'Feature Engineering & Selection',
                    'Model Development & Validation',
                    'Ensemble & Stacking',
                    'Final Submission & Documentation'
                ],
                'timeline': '2-4 weeks',
                'team_size': '1-3 people',
                'success_metrics': ['Final ranking', 'Cross-validation score', 'Code quality']
            },

            'production_ml_system': {
                'name': 'Production ML System',
                'phases': [
                    'Requirements Gathering & Data Collection',
                    'Model Development & Validation',
                    'MLOps Pipeline Setup',
                    'Deployment & Monitoring',
                    'Maintenance & Iteration'
                ],
                'timeline': '8-12 weeks',
                'team_size': '3-7 people',
                'success_metrics': ['Model accuracy', 'System reliability', 'Business impact']
            },

            'computer_vision': {
                'name': 'Computer Vision Application',
                'phases': [
                    'Data Collection & Annotation',
                    'Model Architecture Design',
                    'Training & Fine-tuning',
                    'Evaluation & Optimization',
                    'Deployment Integration'
                ],
                'timeline': '6-10 weeks',
                'team_size': '2-5 people',
                'success_metrics': ['Model accuracy', 'Inference speed', 'User experience']
            },

            'nlp_application': {
                'name': 'NLP Application',
                'phases': [
                    'Text Data Collection & Preprocessing',
                    'Model Selection & Architecture',
                    'Training & Fine-tuning',
                    'Evaluation & Performance Testing',
                    'Production Deployment'
                ],
                'timeline': '4-8 weeks',
                'team_size': '2-4 people',
                'success_metrics': ['Model performance', 'Language coverage', 'Scalability']
            }
        }

        return templates

    def create_project_plan(self, project_type: str, project_name: str,
                          timeline_weeks: int = None) -> Dict[str, Any]:
        """Create detailed project plan"""

        if project_type not in self.project_templates:
            available_types = list(self.project_templates.keys())
            print(f"❌ Unknown project type. Available: {available_types}")
            return {}

        template = self.project_templates[project_type].copy()

        print(f"\\n📋 CREATING PROJECT PLAN: {project_name}")
        print("=" * 50)

        print(f"Project Type: {template['name']}")
        print(f"Timeline: {timeline_weeks or 'Default'} weeks")
        print(f"Team Size: {template['team_size']}")

        # Adjust timeline if specified
        if timeline_weeks:
            template['timeline'] = f"{timeline_weeks} weeks"

        # Create detailed phase breakdown
        phases = template['phases']
        phase_details = {}

        for i, phase in enumerate(phases):
            week_start = i * (timeline_weeks // len(phases)) + 1 if timeline_weeks else i + 1
            week_end = (i + 1) * (timeline_weeks // len(phases)) if timeline_weeks else i + 2

            phase_details[phase] = {
                'week_range': f"Week {week_start}-{week_end}",
                'deliverables': self._get_phase_deliverables(phase, project_type),
                'milestones': self._get_phase_milestones(phase, project_type)
            }

        template['detailed_phases'] = phase_details

        # Display project plan
        print("\\n📅 PROJECT PHASES:")
        print("-" * 20)

        for phase in phases:
            details = phase_details[phase]
            print(f"\\n{phase}")
            print(f"  Timeline: {details['week_range']}")
            print("  Deliverables:"            for deliverable in details['deliverables']:
                print(f"    • {deliverable}")
            print("  Milestones:"            for milestone in details['milestones']:
                print(f"    • {milestone}")

        return template

    def _get_phase_deliverables(self, phase: str, project_type: str) -> List[str]:
        """Get deliverables for specific phase"""

        deliverables_map = {
            'kaggle_competition': {
                'Problem Understanding & EDA': [
                    'Comprehensive EDA report',
                    'Data quality assessment',
                    'Feature correlation analysis',
                    'Baseline model performance'
                ],
                'Feature Engineering & Selection': [
                    'Feature engineering pipeline',
                    'Feature selection results',
                    'Cross-validation scores',
                    'Feature importance analysis'
                ],
                'Model Development & Validation': [
                    'Multiple model implementations',
                    'Hyperparameter tuning results',
                    'Model validation metrics',
                    'Performance comparison report'
                ],
                'Ensemble & Stacking': [
                    'Ensemble model implementations',
                    'Stacking architecture design',
                    'Final model selection',
                    'Performance optimization'
                ],
                'Final Submission & Documentation': [
                    'Kaggle submission file',
                    'Technical documentation',
                    'Model explanation report',
                    'Future improvement suggestions'
                ]
            }
        }

        return deliverables_map.get(project_type, {}).get(phase, ['TBD'])

    def _get_phase_milestones(self, phase: str, project_type: str) -> List[str]:
        """Get milestones for specific phase"""

        milestones_map = {
            'kaggle_competition': {
                'Problem Understanding & EDA': [
                    'Complete data exploration',
                    'Establish baseline performance',
                    'Identify key features and patterns'
                ],
                'Feature Engineering & Selection': [
                    'Implement feature engineering',
                    'Achieve 10% improvement over baseline',
                    'Complete feature selection process'
                ],
                'Model Development & Validation': [
                    'Train multiple model types',
                    'Achieve target performance metric',
                    'Complete model validation'
                ],
                'Ensemble & Stacking': [
                    'Implement ensemble methods',
                    'Improve performance by 5%',
                    'Finalize model architecture'
                ],
                'Final Submission & Documentation': [
                    'Create submission file',
                    'Complete all documentation',
                    'Submit to competition'
                ]
            }
        }

        return milestones_map.get(project_type, {}).get(phase, ['TBD'])


# 5. COMPREHENSIVE DEMONSTRATION

class AdvancedMLDemonstrator:
    """Comprehensive advanced ML techniques demonstration"""

    def __init__(self):
        self.datasets = self._generate_sample_datasets()

    def _generate_sample_datasets(self) -> Dict[str, Any]:
        """Generate sample datasets for advanced techniques"""

        print("\\n🔬 GENERATING SAMPLE DATASETS")
        print("-" * 30)

        # Imbalanced classification dataset
        X_imbalanced, y_imbalanced = make_classification(
            n_samples=2000, n_features=20, n_informative=10,
            n_redundant=5, n_classes=3, weights=[0.7, 0.2, 0.1],  # Imbalanced
            random_state=42
        )

        datasets = {
            'imbalanced': (X_imbalanced, y_imbalanced)
        }

        print("✅ Advanced ML datasets generated")

        return datasets

    def demonstrate_model_interpretation(self) -> Dict[str, Any]:
        """Demonstrate model interpretation techniques"""

        print("\\n🔍 MODEL INTERPRETATION DEMONSTRATION")
        print("=" * 40)

        # Generate sample data and train model
        X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train a model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Initialize interpreter
        interpreter = ModelInterpreter(
            model, X_train, X_test, y_train, y_test,
            feature_names=[f'Feature_{i}' for i in range(X.shape[1])]
        )

        # Demonstrate interpretation techniques
        results = {}

        # Permutation importance
        print("\\n1. Permutation Importance:")
        perm_results = interpreter.permutation_importance(n_repeats=5)
        results['permutation'] = perm_results

        # SHAP approximation
        print("\\n2. SHAP Values (Approximation):")
        shap_results = interpreter.shap_values_approximation(n_samples=50)
        results['shap'] = shap_results

        # LIME explanation
        print("\\n3. LIME-style Explanation:")
        lime_results = interpreter.lime_explanation(instance_idx=0)
        results['lime'] = lime_results

        return results

    def demonstrate_imbalanced_data_handling(self) -> Dict[str, Any]:
        """Demonstrate imbalanced data handling"""

        print("\\n⚖️ IMBALANCED DATA HANDLING DEMONSTRATION")
        print("=" * 45)

        X, y = self.datasets['imbalanced']

        # Initialize handler
        handler = ImbalancedDataHandler(X, y)

        # Analyze class distribution
        distribution_analysis = handler.analyze_class_distribution()

        # Apply sampling techniques
        sampling_results = handler.apply_sampling_techniques()

        # Evaluate sampling effectiveness
        evaluation_results = handler.evaluate_sampling_effectiveness(sampling_results)

        return {
            'distribution': distribution_analysis,
            'sampling': sampling_results,
            'evaluation': evaluation_results
        }

    def demonstrate_advanced_ensembling(self) -> Dict[str, Any]:
        """Demonstrate advanced ensembling"""

        print("\\n🤝 ADVANCED ENSEMBLING DEMONSTRATION")
        print("=" * 40)

        # Generate data and split
        X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Define base models
        base_models = {
            'rf': RandomForestClassifier(n_estimators=100, random_state=42),
            'gb': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'svm': SVC(probability=True, random_state=42)
        }

        # Initialize ensembler
        ensembler = AdvancedEnsembler(base_models)

        # Create different ensemble types
        voting_ensemble = ensembler.create_voting_ensemble(X_train, y_train)
        stacking_ensemble = ensembler.create_stacking_ensemble(X_train, y_train)
        boosting_ensemble = ensembler.create_boosting_ensemble(X_train, y_train)

        # Compare ensembles
        ensemble_results = ensembler.compare_ensembles(X_test, y_test)

        return {
            'ensembles': ensembler.ensemble_models,
            'comparison': ensemble_results
        }

    def demonstrate_project_planning(self) -> Dict[str, Any]:
        """Demonstrate project planning"""

        print("\\n📋 PROJECT PLANNING DEMONSTRATION")
        print("=" * 35)

        # Initialize planner
        planner = MLProjectPlanner()

        # Create project plans for different types
        project_plans = {}

        print("\\n1. Kaggle Competition Project:")
        kaggle_plan = planner.create_project_plan('kaggle_competition', 'House Price Prediction', 3)
        project_plans['kaggle'] = kaggle_plan

        print("\\n2. Production ML System Project:")
        production_plan = planner.create_project_plan('production_ml_system', 'Customer Churn Prediction', 10)
        project_plans['production'] = production_plan

        print("\\n3. Computer Vision Project:")
        cv_plan = planner.create_project_plan('computer_vision', 'Image Classification', 8)
        project_plans['computer_vision'] = cv_plan

        return project_plans

    def run_comprehensive_demo(self) -> Dict[str, Any]:
        """Run comprehensive advanced ML demonstration"""

        print("\\n🚀 COMPREHENSIVE ADVANCED ML DEMONSTRATION")
        print("=" * 50)

        results = {}

        # Model Interpretation
        print("\\n1. MODEL INTERPRETATION:")
        interpretation_results = self.demonstrate_model_interpretation()
        results['interpretation'] = interpretation_results

        # Imbalanced Data Handling
        print("\\n2. IMBALANCED DATA HANDLING:")
        imbalanced_results = self.demonstrate_imbalanced_data_handling()
        results['imbalanced'] = imbalanced_results

        # Advanced Ensembling
        print("\\n3. ADVANCED ENSEMBLING:")
        ensemble_results = self.demonstrate_advanced_ensembling()
        results['ensembling'] = ensemble_results

        # Project Planning
        print("\\n4. PROJECT PLANNING:")
        planning_results = self.demonstrate_project_planning()
        results['planning'] = planning_results

        # Summary
        print("\\n📊 ADVANCED ML TECHNIQUES SUMMARY")
        print("-" * 40)

        print("\\nTechnique\\t\\tKey Benefit\\t\\tUse Case")
        print("-" * 60)

        techniques = [
            ("Model Interpretation", "Explainable AI", "Model validation, compliance"),
            ("Imbalanced Data Handling", "Better minority class performance", "Fraud detection, medical diagnosis"),
            ("Advanced Ensembling", "Improved performance", "Competition winning"),
            ("Project Planning", "Structured development", "Team collaboration")
        ]

        for technique, benefit, use_case in techniques:
            print(f"{technique"20"}\\t{benefit"30"}\\t{use_case}")

        return results


# 6. MAIN DEMONSTRATION

def main():
    """Run complete advanced ML demonstration"""

    print("🔬 ADVANCED ML TOPICS & PROJECT PLANNING")
    print("=" * 45)

    # Initialize demonstrator
    demonstrator = AdvancedMLDemonstrator()

    # Run comprehensive demonstration
    results = demonstrator.run_comprehensive_demo()

    print("\\n✅ Advanced ML Topics demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered model interpretation techniques (SHAP, LIME)")
    print("• Implemented comprehensive imbalanced data handling")
    print("• Built advanced ensemble learning systems")
    print("• Created structured project planning frameworks")
    print("• Applied production-ready ML techniques")

    print("\\n🚀 Advanced ML Capabilities Demonstrated:")
    print("• Model Interpretation: Explainable and trustworthy AI")
    print("• Imbalanced Learning: Handling real-world data challenges")
    print("• Ensemble Methods: State-of-the-art performance optimization")
    print("• Project Management: Professional ML project execution")

    print("\\n🎯 Production-Ready Skills Achieved:")
    print("• Model interpretability for business stakeholders")
    print("• Robust handling of imbalanced datasets")
    print("• Advanced ensemble techniques for competitions")
    print("• Structured project planning and execution")

    print("\\n🏆 Complete Machine Learning Journey:")
    print("• Phase 1: Classical ML algorithms from scratch")
    print("• Phase 2: Model evaluation and hyperparameter tuning")
    print("• Phase 3: Deep learning and modern architectures")
    print("• Phase 4: Advanced topics and production techniques")

    print("\\n🎓 Ready for Professional ML Engineering:")
    print("• Competition winning strategies")
    print("• Production ML system development")
    print("• Advanced model interpretation and deployment")
    print("• Project management and team leadership")


if __name__ == "__main__":
    main()
