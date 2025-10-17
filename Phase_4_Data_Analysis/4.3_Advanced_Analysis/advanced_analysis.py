"""
Advanced Analysis: Dimensionality Reduction, Feature Selection, and Automated FE
Comprehensive advanced analytical techniques for feature optimization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.feature_selection import SelectFromModel, chi2
from sklearn.decomposition import PCA, TruncatedSVD, NMF
from sklearn.manifold import TSNE, Isomap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. ADVANCED DIMENSIONALITY REDUCTION

class AdvancedDimensionalityReducer:
    """Advanced dimensionality reduction techniques"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.reducers = {}

    def apply_truncated_svd(self, n_components: int = 2) -> pd.DataFrame:
        """Truncated SVD for sparse data"""

        print(f"\\n🔍 Truncated SVD (n_components={n_components})")
        print("-" * 45)

        # Select numeric columns
        numeric_data = self.data.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 2:
            print("❌ Need at least 2 numeric columns for Truncated SVD")
            return pd.DataFrame()

        print(f"Applying Truncated SVD to {numeric_data.shape[1]} features")

        # Truncated SVD
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        svd_result = svd.fit_transform(numeric_data)

        # Explained variance
        explained_variance = svd.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        print(f"Explained variance: {explained_variance}")
        print(f"Cumulative variance: {cumulative_variance}")

        # Create DataFrame with SVD components
        svd_columns = [f'SVD{i+1}' for i in range(n_components)]
        svd_df = pd.DataFrame(svd_result, columns=svd_columns, index=self.data.index)

        # Visualize SVD
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(svd_result[:, 0], svd_result[:, 1], alpha=0.7)
            plt.xlabel(f'SVD1 ({explained_variance[0]*100".1f"}% variance)')
            plt.ylabel(f'SVD2 ({explained_variance[1]*100".1f"}% variance)')
            plt.title('Truncated SVD: First Two Components')
            plt.grid(True, alpha=0.3)
            plt.show()

        self.reducers['truncated_svd'] = svd

        return svd_df

    def apply_nmf(self, n_components: int = 2) -> pd.DataFrame:
        """Non-negative Matrix Factorization"""

        print(f"\\n🌟 Non-negative Matrix Factorization (n_components={n_components})")
        print("-" * 70)

        # Select numeric columns
        numeric_data = self.data.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 2:
            print("❌ Need at least 2 numeric columns for NMF")
            return pd.DataFrame()

        # Ensure non-negative values (NMF requirement)
        if (numeric_data < 0).any().any():
            print("⚠️  NMF requires non-negative values. Applying absolute transformation.")
            numeric_data = np.abs(numeric_data)

        print(f"Applying NMF to {numeric_data.shape[1]} features")

        # NMF
        nmf = NMF(n_components=n_components, random_state=42, max_iter=1000)
        nmf_result = nmf.fit_transform(numeric_data)

        # Reconstruction error
        reconstruction_error = nmf.reconstruction_err_

        print(f"Reconstruction error: {reconstruction_error".4f"}")

        # Create DataFrame with NMF components
        nmf_columns = [f'NMF{i+1}' for i in range(n_components)]
        nmf_df = pd.DataFrame(nmf_result, columns=nmf_columns, index=self.data.index)

        # Visualize NMF components
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(nmf_result[:, 0], nmf_result[:, 1], alpha=0.7)
            plt.xlabel('NMF1')
            plt.ylabel('NMF2')
            plt.title('NMF: Non-negative Matrix Factorization')
            plt.grid(True, alpha=0.3)
            plt.show()

        self.reducers['nmf'] = nmf

        return nmf_df

    def apply_isomap(self, n_components: int = 2, n_neighbors: int = 5) -> pd.DataFrame:
        """Isomap for manifold learning"""

        print(f"\\n🗺️  Isomap (n_components={n_components}, n_neighbors={n_neighbors})")
        print("-" * 70)

        # Select numeric columns
        numeric_data = self.data.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 3:
            print("❌ Need at least 3 numeric columns for Isomap")
            return pd.DataFrame()

        print(f"Applying Isomap to {numeric_data.shape[1]} features")

        # Isomap
        isomap = Isomap(n_components=n_components, n_neighbors=n_neighbors)
        isomap_result = isomap.fit_transform(numeric_data)

        # Create DataFrame with Isomap components
        isomap_columns = [f'Isomap{i+1}' for i in range(n_components)]
        isomap_df = pd.DataFrame(isomap_result, columns=isomap_columns, index=self.data.index)

        # Visualize Isomap
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(isomap_result[:, 0], isomap_result[:, 1], alpha=0.7)
            plt.xlabel('Isomap1')
            plt.ylabel('Isomap2')
            plt.title('Isomap: Isometric Mapping')
            plt.grid(True, alpha=0.3)
            plt.show()

        self.reducers['isomap'] = isomap

        return isomap_df

    def compare_dimensionality_reduction(self, n_components: int = 2) -> Dict[str, pd.DataFrame]:
        """Compare different dimensionality reduction methods"""

        print(f"\\n⚖️  Comparing Dimensionality Reduction Methods (n_components={n_components})")
        print("-" * 75)

        results = {}

        # PCA
        pca_df = self.apply_pca(n_components)
        if not pca_df.empty:
            results['pca'] = pca_df

        # t-SNE
        tsne_df = self.apply_tsne(n_components)
        if not tsne_df.empty:
            results['tsne'] = tsne_df

        # Truncated SVD
        svd_df = self.apply_truncated_svd(n_components)
        if not svd_df.empty:
            results['truncated_svd'] = svd_df

        # NMF
        nmf_df = self.apply_nmf(n_components)
        if not nmf_df.empty:
            results['nmf'] = nmf_df

        # Isomap
        isomap_df = self.apply_isomap(n_components)
        if not isomap_df.empty:
            results['isomap'] = isomap_df

        print(f"\\n✅ Generated {len(results)} dimensionality reduction results")

        return results


# 2. ADVANCED FEATURE SELECTION

class AdvancedFeatureSelector:
    """Advanced feature selection techniques"""

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        self.X = X.copy()
        self.y = y.copy()

    def statistical_tests(self) -> Dict[str, List[str]]:
        """Statistical tests for feature selection"""

        print("\\n📊 Statistical Feature Selection")
        print("-" * 35)

        results = {}

        # ANOVA F-test for classification
        if self.y.dtype in ['object', 'category']:
            selector = SelectKBest(score_func=f_classif, k='all')
            selector.fit(self.X, self.y)
            f_scores = selector.scores_

            # Select top features
            k = min(20, len(f_scores))
            top_indices = np.argsort(f_scores)[-k:]
            results['f_classif'] = self.X.columns[top_indices].tolist()

            print(f"F-classif top {k} features:")
            for i, idx in enumerate(top_indices[::-1]):
                feature = self.X.columns[idx]
                score = f_scores[idx]
                print(f"  {i+1}. {feature}: {score".4f"}")

        # Chi-square for categorical features
        categorical_cols = [col for col in self.X.columns if self.X[col].dtype == 'object']
        if categorical_cols:
            try:
                chi2_selector = SelectKBest(score_func=chi2, k=min(10, len(categorical_cols)))
                X_cat = pd.get_dummies(self.X[categorical_cols])
                chi2_selector.fit(X_cat, self.y)
                chi2_scores = chi2_selector.scores_

                top_indices = np.argsort(chi2_scores)[-min(10, len(chi2_scores)):]
                results['chi2'] = X_cat.columns[top_indices].tolist()

                print(f"\\nChi-square top features:")
                for i, idx in enumerate(top_indices[::-1]):
                    feature = X_cat.columns[idx]
                    score = chi2_scores[idx]
                    print(f"  {i+1}. {feature}: {score".4f"}")

            except Exception as e:
                print(f"Chi-square test failed: {e}")

        return results

    def model_based_selection(self, method: str = 'lasso') -> List[str]:
        """Model-based feature selection"""

        print(f"\\n🤖 Model-Based Selection: {method}")
        print("-" * 35)

        if method == 'lasso':
            # Use Lasso for feature selection
            if self.y.dtype in ['object', 'category']:
                estimator = Lasso(alpha=0.01, random_state=42)
            else:
                estimator = Lasso(alpha=0.01, random_state=42)

        elif method == 'ridge':
            if self.y.dtype in ['object', 'category']:
                estimator = Ridge(alpha=1.0, random_state=42)
            else:
                estimator = Ridge(alpha=1.0, random_state=42)

        elif method == 'rf':
            if self.y.dtype in ['object', 'category']:
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)

        else:
            print(f"❌ Unknown method: {method}")
            return []

        # SelectFromModel
        selector = SelectFromModel(estimator, prefit=False)
        X_selected = selector.fit_transform(self.X, self.y)

        # Get selected feature names
        selected_features = self.X.columns[selector.get_support()].tolist()

        print(f"Selected {len(selected_features)} features using {method}:")
        for feature in selected_features:
            print(f"  {feature}")

        return selected_features

    def recursive_feature_elimination(self, n_features: int = 10) -> List[str]:
        """Recursive Feature Elimination"""

        print(f"\\n🔄 Recursive Feature Elimination (n_features={n_features})")
        print("-" * 55)

        # Choose estimator based on target type
        if self.y.dtype in ['object', 'category']:
            estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            estimator = RandomForestRegressor(n_estimators=100, random_state=42)

        # RFE
        selector = RFE(estimator, n_features_to_select=n_features)
        X_selected = selector.fit_transform(self.X, self.y)

        # Get selected features and rankings
        selected_features = self.X.columns[selector.support_].tolist()
        feature_rankings = selector.ranking_

        print(f"Selected {len(selected_features)} features:")
        for i, feature in enumerate(selected_features):
            ranking = feature_rankings[self.X.columns.get_loc(feature)]
            print(f"  {feature}: ranking {ranking}")

        return selected_features

    def permutation_importance(self, model_type: str = 'rf') -> List[str]:
        """Permutation importance for feature selection"""

        print(f"\\n🔀 Permutation Importance ({model_type})")
        print("-" * 40)

        # Train model first
        if model_type == 'rf':
            if self.y.dtype in ['object', 'category']:
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            print(f"❌ Unknown model type: {model_type}")
            return []

        # Fit model
        model.fit(self.X, self.y)

        # Calculate permutation importance
        from sklearn.inspection import permutation_importance

        perm_importance = permutation_importance(model, self.X, self.y, random_state=42)

        # Get feature importance scores
        importance_scores = perm_importance.importances_mean

        # Select top features
        k = min(15, len(importance_scores))
        top_indices = np.argsort(importance_scores)[-k:]
        selected_features = self.X.columns[top_indices].tolist()

        print(f"Top {len(selected_features)} features by permutation importance:")
        for i, idx in enumerate(top_indices[::-1]):
            feature = self.X.columns[idx]
            score = importance_scores[idx]
            print(f"  {i+1}. {feature}: {score".4f"}")

        return selected_features

    def select_features_by_performance(self, max_features: int = 20) -> List[str]:
        """Select features based on model performance"""

        print(f"\\n🏆 Performance-Based Feature Selection (max_features={max_features})")
        print("-" * 65)

        # Choose model
        if self.y.dtype in ['object', 'category']:
            model = RandomForestClassifier(n_estimators=50, random_state=42)
        else:
            model = RandomForestRegressor(n_estimators=50, random_state=42)

        best_score = 0
        best_features = []

        # Try different numbers of features
        for k in range(1, min(max_features + 1, self.X.shape[1] + 1)):
            # Use SelectKBest to get top k features
            selector = SelectKBest(score_func=f_classif, k=k)
            X_selected = selector.fit_transform(self.X, self.y)

            # Cross-validation score
            scores = cross_val_score(model, X_selected, self.y, cv=3, scoring='accuracy' if self.y.dtype in ['object', 'category'] else 'neg_mean_squared_error')

            avg_score = np.mean(scores)
            std_score = np.std(scores)

            print(f"k={k}: CV score = {avg_score".4f"} ± {std_score".4f"}")

            if avg_score > best_score:
                best_score = avg_score
                best_features = self.X.columns[selector.get_support()].tolist()

        print(f"\\nBest performance: {best_score:".4f"with {len(best_features)} features")
        print("Selected features:")
        for feature in best_features:
            print(f"  {feature}")

        return best_features


# 3. AUTOMATED FEATURE ENGINEERING

class AutomatedFeatureEngineer:
    """Automated feature engineering with Featuretools"""

    def __init__(self, entities: Dict[str, pd.DataFrame], relationships: List[Dict]):
        self.entities = entities
        self.relationships = relationships

    def generate_features(self, max_depth: int = 2, n_jobs: int = 1) -> pd.DataFrame:
        """Generate features using Featuretools"""

        print(f"\\n🤖 Automated Feature Engineering (max_depth={max_depth})")
        print("-" * 55)

        try:
            import featuretools as ft

            # Create EntitySet
            es = ft.EntitySet(id="data")

            # Add entities
            for entity_name, df in self.entities.items():
                es = es.entity_from_dataframe(
                    entity_id=entity_name,
                    dataframe=df,
                    index=f"{entity_name}_id" if f"{entity_name}_id" in df.columns else df.index.name
                )

            # Add relationships
            for relationship in self.relationships:
                es = es.add_relationship(
                    relationship['parent'],
                    relationship['child'],
                    relationship['parent_column'],
                    relationship['child_column']
                )

            print(f"EntitySet created with {len(self.entities)} entities")

            # Deep Feature Synthesis
            features, feature_names = ft.dfs(
                entityset=es,
                target_entity=list(self.entities.keys())[0],
                max_depth=max_depth,
                features=ft.dfs_feature=ft.feature_base.feature_base.FeatureBase(),
                n_jobs=n_jobs,
                verbose=True
            )

            print(f"✅ Generated {len(features)} features")
            print(f"Feature matrix shape: {features.shape}")

            return features

        except ImportError:
            print("❌ Featuretools not installed. Install with: pip install featuretools")
            return pd.DataFrame()

    def create_sample_featuretools_data(self) -> Dict[str, pd.DataFrame]:
        """Create sample data for Featuretools demonstration"""

        print("\\n📥 Creating Sample Data for Featuretools")
        print("-" * 45)

        # Customers entity
        customers_data = {
            'customer_id': range(1, 101),
            'signup_date': pd.date_range('2022-01-01', periods=100, freq='D'),
            'country': np.random.choice(['USA', 'Canada', 'UK'], 100),
            'age': np.random.randint(18, 70, 100),
            'subscription_tier': np.random.choice(['Basic', 'Premium'], 100, p=[0.7, 0.3])
        }

        # Sessions entity
        sessions_data = []
        for customer_id in range(1, 101):
            n_sessions = np.random.randint(1, 10)
            for session in range(n_sessions):
                sessions_data.append({
                    'session_id': len(sessions_data) + 1,
                    'customer_id': customer_id,
                    'session_date': pd.Timestamp('2023-01-01') + pd.Timedelta(days=np.random.randint(0, 365)),
                    'duration_minutes': np.random.exponential(30),
                    'pages_viewed': np.random.randint(1, 20),
                    'device_type': np.random.choice(['desktop', 'mobile', 'tablet'], 1)[0]
                })

        # Transactions entity
        transactions_data = []
        for customer_id in range(1, 101):
            n_transactions = np.random.randint(0, 15)
            for trans in range(n_transactions):
                transactions_data.append({
                    'transaction_id': len(transactions_data) + 1,
                    'customer_id': customer_id,
                    'transaction_date': pd.Timestamp('2023-01-01') + pd.Timedelta(days=np.random.randint(0, 365)),
                    'amount': np.random.exponential(50),
                    'category': np.random.choice(['food', 'entertainment', 'shopping', 'transport'], 1)[0]
                })

        datasets = {
            'customers': pd.DataFrame(customers_data),
            'sessions': pd.DataFrame(sessions_data),
            'transactions': pd.DataFrame(transactions_data)
        }

        print("Sample datasets created:")
        for name, df in datasets.items():
            print(f"  {name}: {len(df)} records")

        return datasets

    def demonstrate_automated_fe(self) -> pd.DataFrame:
        """Demonstrate automated feature engineering"""

        # Create sample data
        datasets = self.create_sample_featuretools_data()

        # Define relationships
        relationships = [
            {
                'parent': 'customers',
                'child': 'sessions',
                'parent_column': 'customer_id',
                'child_column': 'customer_id'
            },
            {
                'parent': 'customers',
                'child': 'transactions',
                'parent_column': 'customer_id',
                'child_column': 'customer_id'
            }
        ]

        # Initialize automated feature engineer
        fe_engineer = AutomatedFeatureEngineer(datasets, relationships)

        # Generate features
        features_df = fe_engineer.generate_features(max_depth=2)

        return features_df


# 4. FEATURE IMPORTANCE AND INTERPRETATION

class FeatureInterpreter:
    """Feature importance analysis and interpretation"""

    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names

    def plot_feature_importance(self, top_k: int = 20) -> None:
        """Plot feature importance"""

        print(f"\\n📊 Feature Importance Analysis (top {top_k})")
        print("-" * 45)

        if hasattr(self.model, 'feature_importances_'):
            # Tree-based models
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            # Linear models
            importances = np.abs(self.model.coef_)
        else:
            print("❌ Model doesn't have feature importance attributes")
            return

        # Get top k features
        indices = np.argsort(importances)[-top_k:]
        top_features = [self.feature_names[i] for i in indices]
        top_importances = importances[indices]

        # Plot
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_features)), top_importances)
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance')
        plt.title(f'Top {len(top_features)} Feature Importances')
        plt.grid(True, alpha=0.3)

        # Add importance values on bars
        for i, (bar, importance) in enumerate(zip(bars, top_importances)):
            plt.text(importance + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{importance".4f"}', va='center', fontsize=10)

        plt.tight_layout()
        plt.show()

    def permutation_importance_analysis(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """Permutation importance analysis"""

        print("\\n🔀 Permutation Importance Analysis")
        print("-" * 40)

        from sklearn.inspection import permutation_importance

        # Calculate permutation importance
        perm_importance = permutation_importance(
            self.model, X_test, y_test,
            n_repeats=10, random_state=42
        )

        # Create results DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        })

        # Sort by importance
        importance_df = importance_df.sort_values('importance_mean', ascending=False)

        print("Top features by permutation importance:")
        for i, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance_mean']".4f"} ± {row['importance_std']".4f"}")

        # Plot permutation importance
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(15)

        plt.errorbar(range(len(top_features)), top_features['importance_mean'],
                    yerr=top_features['importance_std'], fmt='o', capsize=5)
        plt.xticks(range(len(top_features)), top_features['feature'], rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Permutation Importance')
        plt.title('Permutation Importance with Standard Deviation')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        return importance_df


# 5. INTEGRATED ADVANCED ANALYSIS WORKFLOW

class AdvancedAnalysisWorkflow:
    """Complete advanced analysis workflow"""

    def __init__(self):
        self.sample_data = self._generate_advanced_data()

    def _generate_advanced_data(self) -> pd.DataFrame:
        """Generate sample data for advanced analysis"""

        np.random.seed(42)
        n_samples = 2000

        data = {
            'feature_1': np.random.normal(0, 1, n_samples),
            'feature_2': np.random.normal(5, 2, n_samples),
            'feature_3': np.random.exponential(2, n_samples),
            'feature_4': np.random.uniform(-1, 1, n_samples),
            'feature_5': np.random.normal(10, 3, n_samples),
            'feature_6': np.random.exponential(1, n_samples),
            'feature_7': np.random.normal(-2, 1.5, n_samples),
            'feature_8': np.random.uniform(0, 10, n_samples),
            'feature_9': np.random.normal(3, 0.5, n_samples),
            'feature_10': np.random.exponential(3, n_samples),
            'target': np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
        }

        return pd.DataFrame(data)

    def run_complete_advanced_workflow(self) -> Dict[str, Any]:
        """Run complete advanced analysis workflow"""

        print("🚀 COMPLETE ADVANCED ANALYSIS WORKFLOW")
        print("=" * 50)

        df = self.sample_data.copy()
        print(f"Starting with dataset: {df.shape}")

        results = {}

        # 1. Dimensionality Reduction
        print("\\n1. DIMENSIONALITY REDUCTION")
        print("-" * 30)

        reducer = AdvancedDimensionalityReducer(df.drop('target', axis=1))
        dim_reduction_results = reducer.compare_dimensionality_reduction(n_components=2)
        results['dimensionality_reduction'] = dim_reduction_results

        # 2. Feature Selection
        print("\\n2. FEATURE SELECTION")
        print("-" * 20)

        X = df.drop('target', axis=1)
        y = df['target']

        selector = AdvancedFeatureSelector(X, y)

        # Statistical tests
        statistical_results = selector.statistical_tests()
        results['statistical_selection'] = statistical_results

        # Model-based selection
        model_features = selector.model_based_selection('rf')
        results['model_based_selection'] = model_features

        # Recursive Feature Elimination
        rfe_features = selector.recursive_feature_elimination(n_features=5)
        results['rfe_selection'] = rfe_features

        # Performance-based selection
        perf_features = selector.select_features_by_performance(max_features=8)
        results['performance_selection'] = perf_features

        # 3. Automated Feature Engineering
        print("\\n3. AUTOMATED FEATURE ENGINEERING")
        print("-" * 35)

        fe_engineer = AutomatedFeatureEngineer({}, [])
        automated_features = fe_engineer.demonstrate_automated_fe()
        results['automated_features'] = automated_features

        # 4. Feature Importance Analysis
        print("\\n4. FEATURE IMPORTANCE ANALYSIS")
        print("-" * 30)

        # Train model for importance analysis
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)

        interpreter = FeatureInterpreter(model, X.columns.tolist())
        interpreter.plot_feature_importance(top_k=10)

        # Split for permutation importance
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model.fit(X_train, y_train)
        perm_importance_df = interpreter.permutation_importance_analysis(X_test, y_test)
        results['permutation_importance'] = perm_importance_df

        # 5. Summary
        print("\\n📊 WORKFLOW SUMMARY")
        print("-" * 20)

        print(f"Original features: {len(df.columns) - 1}")
        print(f"Dimensionality reduction methods: {len(dim_reduction_results)}")
        print(f"Feature selection methods: 4")
        print(f"Automated features generated: {len(automated_features.columns) if not automated_features.empty else 0}")

        return results


# 6. MAIN DEMONSTRATION

def main():
    """Run complete advanced analysis demonstration"""

    print("🔬 ADVANCED ANALYSIS DEMONSTRATION")
    print("=" * 40)

    # Initialize workflow
    workflow = AdvancedAnalysisWorkflow()

    # Run complete workflow
    results = workflow.run_complete_advanced_workflow()

    print("\\n✅ Advanced analysis demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered advanced dimensionality reduction (Truncated SVD, NMF, Isomap)")
    print("• Applied sophisticated feature selection techniques")
    print("• Implemented automated feature engineering with Featuretools")
    print("• Analyzed feature importance and model interpretability")
    print("• Compared multiple feature selection and reduction methods")
    print("• Built comprehensive analytical workflows")

    print("\\n🚀 Advanced Analysis Capabilities:")
    print("• Reduced high-dimensional data while preserving information")
    print("• Identified most important features for model performance")
    print("• Automated feature generation for complex datasets")
    print("• Provided model interpretability and feature insights")
    print("• Enabled efficient preprocessing for large-scale ML")


if __name__ == "__main__":
    main()
