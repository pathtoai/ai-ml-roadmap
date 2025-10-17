"""
Feature Engineering: Encoding, Feature Creation, and Preprocessing
Comprehensive feature engineering techniques for machine learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, TargetEncoder
from sklearn.preprocessing import PolynomialFeatures, KBinsDiscretizer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. ENCODING TECHNIQUES

class FeatureEncoder:
    """Comprehensive feature encoding methods"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.encoders = {}

    def one_hot_encoding(self, columns: List[str]) -> pd.DataFrame:
        """One-hot encoding for categorical variables"""

        print(f"\\n🎯 One-Hot Encoding for {len(columns)} columns")
        print("-" * 40)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            print(f"Encoding column: {col}")

            # Get unique values before encoding
            unique_values = self.data[col].nunique()
            print(f"  Unique values: {unique_values}")

            # One-hot encoding
            encoder = OneHotEncoder(sparse=False, drop='first', dtype=int)
            encoded = encoder.fit_transform(self.data[[col]])

            # Create column names
            feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]

            # Add encoded columns
            encoded_df = pd.DataFrame(encoded, columns=feature_names, index=self.data.index)

            # Drop original column and add encoded columns
            result_df = result_df.drop(columns=[col])
            result_df = pd.concat([result_df, encoded_df], axis=1)

            self.encoders[col] = encoder
            print(f"  Created {len(feature_names)} new features")

        print(f"✅ One-hot encoding completed. New shape: {result_df.shape}")

        return result_df

    def label_encoding(self, columns: List[str]) -> pd.DataFrame:
        """Label encoding for ordinal categorical variables"""

        print(f"\\n🏷️  Label Encoding for {len(columns)} columns")
        print("-" * 35)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            print(f"Encoding column: {col}")

            # Label encoding
            encoder = LabelEncoder()
            result_df[f"{col}_encoded"] = encoder.fit_transform(self.data[col])

            self.encoders[col] = encoder
            print(f"  Created encoded column: {col}_encoded")

        print(f"✅ Label encoding completed. New shape: {result_df.shape}")

        return result_df

    def target_encoding(self, columns: List[str], target_column: str) -> pd.DataFrame:
        """Target encoding for categorical variables"""

        print(f"\\n🎯 Target Encoding for {len(columns)} columns")
        print("-" * 40)

        if target_column not in self.data.columns:
            print(f"❌ Target column '{target_column}' not found in dataset")
            return self.data

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            print(f"Target encoding column: {col}")

            # Calculate target means for each category
            target_means = self.data.groupby(col)[target_column].mean()

            # Create mapping
            result_df[f"{col}_target_encoded"] = self.data[col].map(target_means)

            print(f"  Created encoded column: {col}_target_encoded")
            print(f"  Encoding range: {result_df[f'{col}_target_encoded'].min()".3f"} to {result_df[f'{col}_target_encoded'].max()".3f"}")

        print(f"✅ Target encoding completed. New shape: {result_df.shape}")

        return result_df

    def frequency_encoding(self, columns: List[str]) -> pd.DataFrame:
        """Frequency encoding for categorical variables"""

        print(f"\\n📊 Frequency Encoding for {len(columns)} columns")
        print("-" * 40)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            print(f"Frequency encoding column: {col}")

            # Calculate frequency for each category
            frequencies = self.data[col].value_counts(normalize=True)

            # Create mapping
            result_df[f"{col}_freq_encoded"] = self.data[col].map(frequencies)

            print(f"  Created encoded column: {col}_freq_encoded")
            print(f"  Frequency range: {result_df[f'{col}_freq_encoded'].min()".3f"} to {result_df[f'{col}_freq_encoded'].max()".3f"}")

        print(f"✅ Frequency encoding completed. New shape: {result_df.shape}")

        return result_df

    def binary_encoding(self, columns: List[str]) -> pd.DataFrame:
        """Binary encoding for high-cardinality categorical variables"""

        print(f"\\n🔢 Binary Encoding for {len(columns)} columns")
        print("-" * 35)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            print(f"Binary encoding column: {col}")

            # Get unique categories and create binary mapping
            unique_cats = self.data[col].unique()
            n_bits = len(unique_cats).bit_length()

            for i, cat in enumerate(unique_cats):
                binary_rep = format(i, f'0{n_bits}b')
                for j, bit in enumerate(binary_rep):
                    result_df[f"{col}_bit_{j}"] = (self.data[col] == cat).astype(int)

            # Drop original column
            result_df = result_df.drop(columns=[col])

            print(f"  Created {n_bits} binary features for {len(unique_cats)} categories")

        print(f"✅ Binary encoding completed. New shape: {result_df.shape}")

        return result_df


# 2. FEATURE CREATION TECHNIQUES

class FeatureCreator:
    """Advanced feature creation methods"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()

    def create_interaction_features(self, column_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """Create interaction features from column pairs"""

        print(f"\\n🔗 Creating Interaction Features ({len(column_pairs)} pairs)")
        print("-" * 55)

        result_df = self.data.copy()

        for col1, col2 in column_pairs:
            if col1 not in self.data.columns or col2 not in self.data.columns:
                print(f"❌ Columns '{col1}' or '{col2}' not found in dataset")
                continue

            # Different interaction types
            interaction_name = f"{col1}_{col2}_interaction"

            # Addition
            result_df[f"{interaction_name}_add"] = self.data[col1] + self.data[col2]

            # Multiplication
            result_df[f"{interaction_name}_mul"] = self.data[col1] * self.data[col2]

            # Division (with safety check)
            with np.errstate(divide='ignore', invalid='ignore'):
                result_df[f"{interaction_name}_div"] = np.where(
                    self.data[col2] != 0,
                    self.data[col1] / self.data[col2],
                    0
                )

            print(f"  Created interaction features for {col1} × {col2}")

        print(f"✅ Interaction features created. New shape: {result_df.shape}")

        return result_df

    def create_polynomial_features(self, columns: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features"""

        print(f"\\n📈 Creating Polynomial Features (degree {degree})")
        print("-" * 50)

        if not all(col in self.data.columns for col in columns):
            print("❌ Some columns not found in dataset")
            return self.data

        # Select numeric columns for polynomial features
        numeric_cols = [col for col in columns if pd.api.types.is_numeric_dtype(self.data[col])]

        if len(numeric_cols) == 0:
            print("❌ No numeric columns found for polynomial features")
            return self.data

        print(f"Creating polynomial features for {len(numeric_cols)} numeric columns")

        # Polynomial features
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        poly_features = poly.fit_transform(self.data[numeric_cols])

        # Get feature names
        feature_names = poly.get_feature_names_out(numeric_cols)

        # Create DataFrame with polynomial features
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=self.data.index)

        # Combine with original data
        result_df = pd.concat([self.data, poly_df], axis=1)

        print(f"✅ Created {len(feature_names)} polynomial features")
        print(f"New shape: {result_df.shape}")

        return result_df

    def create_time_based_features(self, datetime_column: str) -> pd.DataFrame:
        """Create time-based features from datetime column"""

        print(f"\\n⏰ Creating Time-Based Features from '{datetime_column}'")
        print("-" * 60)

        if datetime_column not in self.data.columns:
            print(f"❌ Datetime column '{datetime_column}' not found")
            return self.data

        result_df = self.data.copy()

        # Convert to datetime if not already
        result_df[datetime_column] = pd.to_datetime(result_df[datetime_column])

        # Extract time components
        result_df[f"{datetime_column}_year"] = result_df[datetime_column].dt.year
        result_df[f"{datetime_column}_month"] = result_df[datetime_column].dt.month
        result_df[f"{datetime_column}_day"] = result_df[datetime_column].dt.day
        result_df[f"{datetime_column}_hour"] = result_df[datetime_column].dt.hour
        result_df[f"{datetime_column}_dayofweek"] = result_df[datetime_column].dt.dayofweek
        result_df[f"{datetime_column}_quarter"] = result_df[datetime_column].dt.quarter

        # Cyclical encoding for cyclic features
        result_df[f"{datetime_column}_month_sin"] = np.sin(2 * np.pi * result_df[f"{datetime_column}_month"] / 12)
        result_df[f"{datetime_column}_month_cos"] = np.cos(2 * np.pi * result_df[f"{datetime_column}_month"] / 12)
        result_df[f"{datetime_column}_hour_sin"] = np.sin(2 * np.pi * result_df[f"{datetime_column}_hour"] / 24)
        result_df[f"{datetime_column}_hour_cos"] = np.cos(2 * np.pi * result_df[f"{datetime_column}_hour"] / 24)

        print(f"✅ Created {len([col for col in result_df.columns if col.startswith(datetime_column)])} time-based features")

        return result_df

    def create_aggregation_features(self, groupby_columns: List[str], agg_columns: List[str]) -> pd.DataFrame:
        """Create aggregation features"""

        print(f"\\n📊 Creating Aggregation Features")
        print("-" * 35)

        result_df = self.data.copy()

        # Group-wise aggregations
        for group_col in groupby_columns:
            if group_col not in self.data.columns:
                print(f"❌ Groupby column '{group_col}' not found")
                continue

            for agg_col in agg_columns:
                if agg_col not in self.data.columns:
                    print(f"❌ Aggregation column '{agg_col}' not found")
                    continue

                # Create aggregation features
                group_stats = self.data.groupby(group_col)[agg_col].agg(['mean', 'std', 'min', 'max', 'count'])

                # Rename columns to avoid conflicts
                group_stats.columns = [f"{agg_col}_{stat}_by_{group_col}" for stat in group_stats.columns]

                # Merge back
                result_df = result_df.merge(group_stats, left_on=group_col, right_index=True, how='left')

                print(f"  Created aggregation features for {agg_col} by {group_col}")

        print(f"✅ Aggregation features created. New shape: {result_df.shape}")

        return result_df

    def create_binning_features(self, columns: List[str], n_bins: int = 5, strategy: str = 'uniform') -> pd.DataFrame:
        """Create binned features"""

        print(f"\\n📦 Creating Binned Features ({n_bins} bins, {strategy})")
        print("-" * 55)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            if not pd.api.types.is_numeric_dtype(self.data[col]):
                print(f"❌ Column '{col}' is not numeric")
                continue

            print(f"Binning column: {col}")

            # Create bins
            if strategy == 'uniform':
                bins = np.linspace(self.data[col].min(), self.data[col].max(), n_bins + 1)
            elif strategy == 'quantile':
                bins = np.percentile(self.data[col], np.linspace(0, 100, n_bins + 1))
            else:
                bins = n_bins  # Use KBinsDiscretizer

            if strategy in ['uniform', 'quantile']:
                labels = [f"{col}_bin_{i}" for i in range(n_bins)]
                result_df[f"{col}_binned"] = pd.cut(self.data[col], bins=bins, labels=labels, include_lowest=True)
            else:
                # Use KBinsDiscretizer
                discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy)
                binned = discretizer.fit_transform(self.data[[col]])
                result_df[f"{col}_binned"] = binned.flatten()

            print(f"  Created binned feature: {col}_binned")

        print(f"✅ Binning completed. New shape: {result_df.shape}")

        return result_df


# 3. SCALING AND NORMALIZATION

class FeatureScaler:
    """Feature scaling and normalization methods"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.scalers = {}

    def standard_scaling(self, columns: List[str]) -> pd.DataFrame:
        """Standard scaling (Z-score normalization)"""

        print(f"\\n📏 Standard Scaling for {len(columns)} columns")
        print("-" * 45)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            if not pd.api.types.is_numeric_dtype(self.data[col]):
                print(f"❌ Column '{col}' is not numeric")
                continue

            print(f"Scaling column: {col}")

            # Standard scaling
            scaler = StandardScaler()
            result_df[f"{col}_scaled"] = scaler.fit_transform(self.data[[col]]).flatten()

            self.scalers[col] = scaler

            original_stats = f"Original: mean={self.data[col].mean()".2f"}, std={self.data[col].std()".2f"}"
            scaled_stats = f"Scaled: mean={result_df[f'{col}_scaled'].mean()".2f"}, std={result_df[f'{col}_scaled'].std()".2f"}"

            print(f"  {original_stats}")
            print(f"  {scaled_stats}")

        print(f"✅ Standard scaling completed. New shape: {result_df.shape}")

        return result_df

    def minmax_scaling(self, columns: List[str]) -> pd.DataFrame:
        """Min-Max scaling to [0, 1] range"""

        print(f"\\n📐 Min-Max Scaling for {len(columns)} columns")
        print("-" * 45)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            if not pd.api.types.is_numeric_dtype(self.data[col]):
                print(f"❌ Column '{col}' is not numeric")
                continue

            print(f"Scaling column: {col}")

            # Min-Max scaling
            scaler = MinMaxScaler()
            result_df[f"{col}_minmax"] = scaler.fit_transform(self.data[[col]]).flatten()

            self.scalers[col] = scaler

            original_range = f"Original: [{self.data[col].min()".2f"}, {self.data[col].max()".2f"}]"
            scaled_range = f"Scaled: [{result_df[f'{col}_minmax'].min()".2f"}, {result_df[f'{col}_minmax'].max()".2f"}]"

            print(f"  {original_range}")
            print(f"  {scaled_range}")

        print(f"✅ Min-Max scaling completed. New shape: {result_df.shape}")

        return result_df

    def robust_scaling(self, columns: List[str]) -> pd.DataFrame:
        """Robust scaling using median and IQR"""

        print(f"\\n🛡️  Robust Scaling for {len(columns)} columns")
        print("-" * 45)

        result_df = self.data.copy()

        for col in columns:
            if col not in self.data.columns:
                print(f"❌ Column '{col}' not found in dataset")
                continue

            if not pd.api.types.is_numeric_dtype(self.data[col]):
                print(f"❌ Column '{col}' is not numeric")
                continue

            print(f"Scaling column: {col}")

            # Robust scaling
            scaler = RobustScaler()
            result_df[f"{col}_robust"] = scaler.fit_transform(self.data[[col]]).flatten()

            self.scalers[col] = scaler

            median = self.data[col].median()
            q75, q25 = self.data[col].quantile([0.75, 0.25])
            iqr = q75 - q25

            print(f"  Median: {median".2f"}, IQR: {iqr".2f"}")

        print(f"✅ Robust scaling completed. New shape: {result_df.shape}")

        return result_df

    def compare_scaling_methods(self, columns: List[str]) -> None:
        """Compare different scaling methods"""

        print(f"\\n⚖️  Comparing Scaling Methods for {len(columns)} columns")
        print("-" * 55)

        # Create subplots for comparison
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))

        if n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)

        for i, col in enumerate(columns):
            if col not in self.data.columns:
                continue

            row, col_idx = divmod(i, n_cols)

            # Original distribution
            axes[row, col_idx].hist(self.data[col], bins=30, alpha=0.7, label='Original')

            # Standard scaled
            standard_scaled = StandardScaler().fit_transform(self.data[[col]]).flatten()
            axes[row, col_idx].hist(standard_scaled, bins=30, alpha=0.7, label='Standard')

            # Min-Max scaled
            minmax_scaled = MinMaxScaler().fit_transform(self.data[[col]]).flatten()
            axes[row, col_idx].hist(minmax_scaled, bins=30, alpha=0.7, label='Min-Max')

            # Robust scaled
            robust_scaled = RobustScaler().fit_transform(self.data[[col]]).flatten()
            axes[row, col_idx].hist(robust_scaled, bins=30, alpha=0.7, label='Robust')

            axes[row, col_idx].set_title(f'{col} Scaling Comparison')
            axes[row, col_idx].set_xlabel('Value')
            axes[row, col_idx].set_ylabel('Frequency')
            axes[row, col_idx].legend()

        plt.tight_layout()
        plt.show()


# 4. DIMENSIONALITY REDUCTION

class DimensionalityReducer:
    """Dimensionality reduction techniques"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.reducers = {}

    def apply_pca(self, n_components: int = 2) -> pd.DataFrame:
        """Principal Component Analysis"""

        print(f"\\n🔍 Principal Component Analysis (n_components={n_components})")
        print("-" * 60)

        # Select numeric columns
        numeric_data = self.data.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 2:
            print("❌ Need at least 2 numeric columns for PCA")
            return pd.DataFrame()

        print(f"Applying PCA to {numeric_data.shape[1]} features")

        # PCA
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(numeric_data)

        # Explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        print(f"Explained variance: {explained_variance}")
        print(f"Cumulative variance: {cumulative_variance}")

        # Create DataFrame with PCA components
        pca_columns = [f'PC{i+1}' for i in range(n_components)]
        pca_df = pd.DataFrame(pca_result, columns=pca_columns, index=self.data.index)

        # Visualize PCA
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.7)
            plt.xlabel(f'PC1 ({explained_variance[0]*100".1f"}% variance)')
            plt.ylabel(f'PC2 ({explained_variance[1]*100".1f"}% variance)')
            plt.title('PCA: First Two Principal Components')
            plt.grid(True, alpha=0.3)
            plt.show()

        self.reducers['pca'] = pca

        return pca_df

    def apply_tsne(self, n_components: int = 2, perplexity: float = 30.0) -> pd.DataFrame:
        """t-SNE for non-linear dimensionality reduction"""

        print(f"\\n🌊 t-SNE (n_components={n_components}, perplexity={perplexity})")
        print("-" * 65)

        # Select numeric columns
        numeric_data = self.data.select_dtypes(include=[np.number])

        if numeric_data.shape[1] < 2:
            print("❌ Need at least 2 numeric columns for t-SNE")
            return pd.DataFrame()

        print(f"Applying t-SNE to {numeric_data.shape[1]} features")

        # t-SNE
        tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
        tsne_result = tsne.fit_transform(numeric_data)

        # Create DataFrame with t-SNE components
        tsne_columns = [f'tSNE{i+1}' for i in range(n_components)]
        tsne_df = pd.DataFrame(tsne_result, columns=tsne_columns, index=self.data.index)

        # Visualize t-SNE
        if n_components >= 2:
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1], alpha=0.7)
            plt.xlabel('tSNE1')
            plt.ylabel('tSNE2')
            plt.title('t-SNE: Non-linear Dimensionality Reduction')
            plt.grid(True, alpha=0.3)
            plt.show()

        self.reducers['tsne'] = tsne

        return tsne_df

    def apply_umap(self, n_components: int = 2, n_neighbors: int = 15) -> pd.DataFrame:
        """UMAP for dimensionality reduction"""

        print(f"\\n🗺️  UMAP (n_components={n_components}, n_neighbors={n_neighbors})")
        print("-" * 65)

        try:
            from umap import UMAP

            # Select numeric columns
            numeric_data = self.data.select_dtypes(include=[np.number])

            if numeric_data.shape[1] < 2:
                print("❌ Need at least 2 numeric columns for UMAP")
                return pd.DataFrame()

            print(f"Applying UMAP to {numeric_data.shape[1]} features")

            # UMAP
            umap_reducer = UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=42)
            umap_result = umap_reducer.fit_transform(numeric_data)

            # Create DataFrame with UMAP components
            umap_columns = [f'UMAP{i+1}' for i in range(n_components)]
            umap_df = pd.DataFrame(umap_result, columns=umap_columns, index=self.data.index)

            # Visualize UMAP
            if n_components >= 2:
                plt.figure(figsize=(10, 8))
                scatter = plt.scatter(umap_result[:, 0], umap_result[:, 1], alpha=0.7)
                plt.xlabel('UMAP1')
                plt.ylabel('UMAP2')
                plt.title('UMAP: Uniform Manifold Approximation and Projection')
                plt.grid(True, alpha=0.3)
                plt.show()

            self.reducers['umap'] = umap_reducer

            return umap_df

        except ImportError:
            print("❌ UMAP not installed. Install with: pip install umap-learn")
            return pd.DataFrame()


# 5. FEATURE SELECTION METHODS

class FeatureSelector:
    """Feature selection techniques"""

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        self.X = X.copy()
        self.y = y.copy()

    def filter_methods(self, method: str = 'f_classif', k: int = 10) -> List[str]:
        """Filter-based feature selection"""

        print(f"\\n🎯 Filter Method: {method} (k={k})")
        print("-" * 35)

        # SelectKBest with different scoring functions
        if method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=k)
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        else:
            print(f"❌ Unknown method: {method}")
            return []

        # Fit and transform
        X_selected = selector.fit_transform(self.X, self.y)

        # Get selected feature names
        selected_features = self.X.columns[selector.get_support()].tolist()

        # Get feature scores
        feature_scores = selector.scores_

        print(f"Selected {len(selected_features)} features:")
        for i, feature in enumerate(selected_features):
            score = feature_scores[self.X.columns.get_loc(feature)]
            print(f"  {feature}: {score".4f"}")

        return selected_features

    def wrapper_methods(self, estimator_type: str = 'rf', k: int = 10) -> List[str]:
        """Wrapper-based feature selection using RFE"""

        print(f"\\n🎁 Wrapper Method: RFE with {estimator_type} (k={k})")
        print("-" * 50)

        # Choose estimator
        if estimator_type == 'rf':
            if self.y.dtype in ['object', 'category']:
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            print(f"❌ Unknown estimator: {estimator_type}")
            return []

        # Recursive Feature Elimination
        selector = RFE(estimator, n_features_to_select=k)
        X_selected = selector.fit_transform(self.X, self.y)

        # Get selected feature names and rankings
        selected_features = self.X.columns[selector.support_].tolist()
        feature_rankings = selector.ranking_

        print(f"Selected {len(selected_features)} features:")
        for i, feature in enumerate(selected_features):
            ranking = feature_rankings[self.X.columns.get_loc(feature)]
            print(f"  {feature}: ranking {ranking}")

        return selected_features

    def embedded_methods(self, method: str = 'lasso', k: int = 10) -> List[str]:
        """Embedded feature selection methods"""

        print(f"\\n🔗 Embedded Method: {method} (k={k})")
        print("-" * 35)

        if method == 'lasso':
            from sklearn.linear_model import Lasso
            estimator = Lasso(alpha=0.01, random_state=42)
        elif method == 'rf':
            if self.y.dtype in ['object', 'category']:
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            print(f"❌ Unknown method: {method}")
            return []

        # SelectFromModel
        selector = SelectFromModel(estimator, max_features=k)
        X_selected = selector.fit_transform(self.X, self.y)

        # Get selected feature names
        selected_features = self.X.columns[selector.get_support()].tolist()

        print(f"Selected {len(selected_features)} features:")
        for feature in selected_features:
            print(f"  {feature}")

        return selected_features


# 6. INTEGRATED FEATURE ENGINEERING WORKFLOW

class FeatureEngineeringWorkflow:
    """Complete feature engineering workflow"""

    def __init__(self):
        self.sample_data = self._generate_sample_data()

    def _generate_sample_data(self) -> pd.DataFrame:
        """Generate sample dataset for feature engineering"""

        np.random.seed(42)
        n_samples = 1000

        data = {
            'customer_id': range(1, n_samples + 1),
            'age': np.random.normal(35, 12, n_samples).astype(int),
            'income': np.random.normal(50000, 15000, n_samples),
            'tenure_months': np.random.exponential(24, n_samples),
            'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
            'product_category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports'], n_samples),
            'purchase_amount': np.random.exponential(100, n_samples),
            'purchase_date': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
            'customer_satisfaction': np.random.choice([1, 2, 3, 4, 5], n_samples),
            'target': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        }

        return pd.DataFrame(data)

    def run_complete_workflow(self) -> Dict[str, Any]:
        """Run complete feature engineering workflow"""

        print("🚀 COMPLETE FEATURE ENGINEERING WORKFLOW")
        print("=" * 50)

        df = self.sample_data.copy()
        print(f"Starting with dataset: {df.shape}")

        results = {}

        # 1. Encoding
        print("\\n1. FEATURE ENCODING")
        print("-" * 20)

        encoder = FeatureEncoder(df)
        categorical_cols = ['region', 'product_category']

        # One-hot encoding
        df_encoded = encoder.one_hot_encoding(categorical_cols)

        # Label encoding for ordinal features
        ordinal_cols = ['customer_satisfaction']
        df_encoded = encoder.label_encoding(ordinal_cols)

        results['encoded'] = df_encoded

        # 2. Feature Creation
        print("\\n2. FEATURE CREATION")
        print("-" * 20)

        creator = FeatureCreator(df_encoded)

        # Interaction features
        interaction_pairs = [('age', 'income'), ('tenure_months', 'purchase_amount')]
        df_features = creator.create_interaction_features(interaction_pairs)

        # Polynomial features
        numeric_cols = ['age', 'income', 'tenure_months']
        df_features = creator.create_polynomial_features(numeric_cols, degree=2)

        # Time-based features
        df_features = creator.create_time_based_features('purchase_date')

        # Aggregation features
        df_features = creator.create_aggregation_features(['region'], ['purchase_amount', 'income'])

        results['engineered'] = df_features

        # 3. Scaling
        print("\\n3. FEATURE SCALING")
        print("-" * 20)

        scaler = FeatureScaler(df_features)
        numeric_cols_to_scale = ['age', 'income', 'tenure_months', 'purchase_amount']

        df_scaled_standard = scaler.standard_scaling(numeric_cols_to_scale)
        df_scaled_minmax = scaler.minmax_scaling(numeric_cols_to_scale)
        df_scaled_robust = scaler.robust_scaling(numeric_cols_to_scale)

        # Compare scaling methods
        scaler.compare_scaling_methods(numeric_cols_to_scale[:2])

        results['scaled'] = {
            'standard': df_scaled_standard,
            'minmax': df_scaled_minmax,
            'robust': df_scaled_robust
        }

        # 4. Feature Selection
        print("\\n4. FEATURE SELECTION")
        print("-" * 20)

        # Prepare data for feature selection
        feature_cols = [col for col in df_scaled_standard.columns if col != 'target']
        X = df_scaled_standard[feature_cols]
        y = df_scaled_standard['target']

        selector = FeatureSelector(X, y)

        # Filter methods
        filter_features = selector.filter_methods('f_classif', k=10)

        # Wrapper methods
        wrapper_features = selector.wrapper_methods('rf', k=8)

        # Embedded methods
        embedded_features = selector.embedded_methods('rf', k=8)

        results['selected'] = {
            'filter': filter_features,
            'wrapper': wrapper_features,
            'embedded': embedded_features
        }

        # 5. Dimensionality Reduction
        print("\\n5. DIMENSIONALITY REDUCTION")
        print("-" * 30)

        reducer = DimensionalityReducer(X)

        pca_df = reducer.apply_pca(n_components=2)
        tsne_df = reducer.apply_tsne(n_components=2, perplexity=30)
        umap_df = reducer.apply_umap(n_components=2, n_neighbors=15)

        results['reduced'] = {
            'pca': pca_df,
            'tsne': tsne_df,
            'umap': umap_df
        }

        # 6. Summary
        print("\\n📊 WORKFLOW SUMMARY")
        print("-" * 20)

        print(f"Original features: {len(df.columns)}")
        print(f"After encoding: {len(results['encoded'].columns)}")
        print(f"After engineering: {len(results['engineered'].columns)}")
        print(f"Selected features (filter): {len(results['selected']['filter'])}")
        print(f"Selected features (wrapper): {len(results['selected']['wrapper'])}")
        print(f"Selected features (embedded): {len(results['selected']['embedded'])}")

        return results


# 7. MAIN DEMONSTRATION

def main():
    """Run complete feature engineering demonstration"""

    print("🔧 FEATURE ENGINEERING DEMONSTRATION")
    print("=" * 45)

    # Initialize workflow
    workflow = FeatureEngineeringWorkflow()

    # Run complete workflow
    results = workflow.run_complete_workflow()

    print("\\n✅ Feature engineering demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered categorical encoding techniques (one-hot, label, target, frequency)")
    print("• Created interaction, polynomial, and time-based features")
    print("• Applied different scaling methods (standard, min-max, robust)")
    print("• Implemented feature selection (filter, wrapper, embedded methods)")
    print("• Applied dimensionality reduction (PCA, t-SNE, UMAP)")
    print("• Built comprehensive feature engineering pipelines")

    print("\\n📈 Feature Engineering Impact:")
    print("• Enhanced model performance through better feature representation")
    print("• Reduced dimensionality while preserving important information")
    print("• Improved model interpretability and training efficiency")
    print("• Created robust features resistant to outliers and scale differences")


if __name__ == "__main__":
    main()
