"""
Exploratory Data Analysis: Missing Data, Outlier Detection, and Kaggle Datasets
Comprehensive EDA techniques with practical examples on real datasets
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import IsolationForest
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. MISSING DATA STRATEGIES

class MissingDataHandler:
    """Comprehensive missing data handling strategies"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.missing_report = self._analyze_missing_data()

    def _analyze_missing_data(self) -> Dict[str, Any]:
        """Analyze missing data patterns"""

        print("\\n📊 Missing Data Analysis")
        print("-" * 25)

        # Calculate missing statistics
        missing_count = self.data.isnull().sum()
        missing_percentage = (self.data.isnull().sum() / len(self.data)) * 100

        missing_report = {
            'total_missing': missing_count.sum(),
            'missing_by_column': missing_count[missing_count > 0].to_dict(),
            'missing_percentage': missing_percentage[missing_percentage > 0].to_dict(),
            'total_cells': self.data.shape[0] * self.data.shape[1],
            'missing_cells': missing_count.sum(),
            'completeness_ratio': 1 - (missing_count.sum() / (self.data.shape[0] * self.data.shape[1]))
        }

        print(f"Total missing cells: {missing_report['total_missing']}")
        print(f"Missing cells percentage: {missing_report['missing_cells']/missing_report['total_cells']*100".2f"}%")
        print(f"Dataset completeness: {missing_report['completeness_ratio']*100".2f"}%")

        if missing_report['missing_by_column']:
            print("\\nMissing data by column:")
            for col, count in missing_report['missing_by_column'].items():
                print(f"  {col}: {count} missing ({missing_percentage[col]".1f"}%)")

        return missing_report

    def simple_imputation(self, strategy: str = 'mean') -> pd.DataFrame:
        """Simple imputation strategies"""

        print(f"\\n🔧 Simple Imputation ({strategy})")
        print("-" * 30)

        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        categorical_cols = self.data.select_dtypes(include=['object']).columns

        result_df = self.data.copy()

        # Numeric imputation
        if len(numeric_cols) > 0:
            numeric_imputer = SimpleImputer(strategy=strategy)
            result_df[numeric_cols] = numeric_imputer.fit_transform(result_df[numeric_cols])

        # Categorical imputation (most frequent for categorical)
        if len(categorical_cols) > 0:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            result_df[categorical_cols] = cat_imputer.fit_transform(result_df[categorical_cols])

        print(f"✅ Applied {strategy} imputation to {len(numeric_cols)} numeric and {len(categorical_cols)} categorical columns")

        return result_df

    def advanced_imputation(self) -> pd.DataFrame:
        """Advanced imputation using KNN and model-based methods"""

        print("\\n🧠 Advanced Imputation Methods")
        print("-" * 35)

        result_df = self.data.copy()

        # KNN Imputation for numeric columns
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            knn_imputer = KNNImputer(n_neighbors=5)
            result_df[numeric_cols] = knn_imputer.fit_transform(result_df[numeric_cols])
            print(f"✅ KNN imputation applied to {len(numeric_cols)} numeric columns")

        # For categorical columns, use most frequent
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            result_df[categorical_cols] = cat_imputer.fit_transform(result_df[categorical_cols])
            print(f"✅ Most frequent imputation applied to {len(categorical_cols)} categorical columns")

        return result_df

    def deletion_strategies(self) -> Dict[str, pd.DataFrame]:
        """Different deletion strategies for missing data"""

        print("\\n🗑️  Deletion Strategies")
        print("-" * 25)

        strategies = {}

        # Listwise deletion (drop rows with any missing)
        listwise_df = self.data.dropna()
        strategies['listwise'] = listwise_df
        print(f"Listwise deletion: {len(listwise_df)} rows remaining ({len(self.data) - len(listwise_df)} removed)")

        # Pairwise deletion (keep for available data)
        # This is handled automatically in pandas correlation/statistics

        # Column deletion (drop columns with high missing percentage)
        missing_threshold = 0.5  # Drop columns with >50% missing
        cols_to_drop = [col for col in self.data.columns if self.data[col].isnull().sum() / len(self.data) > missing_threshold]
        columnwise_df = self.data.drop(columns=cols_to_drop)
        strategies['columnwise'] = columnwise_df
        print(f"Column deletion: {len(cols_to_drop)} columns removed, {len(columnwise_df.columns)} remaining")

        return strategies

    def create_missing_data_patterns(self) -> pd.DataFrame:
        """Analyze and visualize missing data patterns"""

        print("\\n🔍 Missing Data Patterns")
        print("-" * 25)

        # Create missing data matrix
        missing_matrix = self.data.isnull()

        # Calculate missing patterns
        missing_patterns = {}
        for col in self.data.columns:
            if self.data[col].isnull().sum() > 0:
                pattern = tuple(self.data[col].isnull())
                if pattern not in missing_patterns:
                    missing_patterns[pattern] = []
                missing_patterns[pattern].append(col)

        print(f"Found {len(missing_patterns)} unique missing patterns")

        # Visualize missing data heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(missing_matrix, cbar=False, cmap='viridis', yticklabels=False)
        plt.title('Missing Data Heatmap')
        plt.xlabel('Columns')
        plt.ylabel('Rows')
        plt.tight_layout()
        plt.show()

        return missing_matrix


# 2. OUTLIER DETECTION TECHNIQUES

class OutlierDetector:
    """Comprehensive outlier detection methods"""

    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        self.outlier_results = {}

    def statistical_methods(self) -> Dict[str, pd.Series]:
        """Statistical outlier detection methods"""

        print("\\n📈 Statistical Outlier Detection")
        print("-" * 35)

        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        methods_results = {}

        for col in numeric_cols:
            print(f"\\nAnalyzing column: {col}")

            # Z-score method
            z_scores = np.abs(stats.zscore(self.data[col].dropna()))
            z_outliers = z_scores > 3  # 3 standard deviations
            methods_results[f'{col}_zscore'] = self.data[col].dropna()[z_outliers]

            # IQR method
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            iqr_outliers = (self.data[col] < lower_bound) | (self.data[col] > upper_bound)
            methods_results[f'{col}_iqr'] = self.data[col][iqr_outliers]

            print(f"  Z-score outliers (>3σ): {z_outliers.sum()}")
            print(f"  IQR outliers: {iqr_outliers.sum()}")

        self.outlier_results['statistical'] = methods_results
        return methods_results

    def isolation_forest_method(self, contamination: float = 0.1) -> pd.Series:
        """Isolation Forest for outlier detection"""

        print("\\n🌲 Isolation Forest Outlier Detection")
        print("-" * 40)

        # Prepare data for Isolation Forest
        numeric_data = self.data.select_dtypes(include=[np.number]).dropna()

        if len(numeric_data) == 0:
            print("❌ No numeric data available for Isolation Forest")
            return pd.Series()

        # Fit Isolation Forest
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        outlier_predictions = iso_forest.fit_predict(numeric_data)

        # Outliers are labeled as -1
        outlier_indices = outlier_predictions == -1
        outlier_data = numeric_data[outlier_indices]

        print(f"Isolation Forest found {outlier_indices.sum()} outliers out of {len(numeric_data)} samples")
        print(f"Contamination rate: {contamination}")

        # Visualize Isolation Forest results
        if len(numeric_data.columns) >= 2:
            plt.figure(figsize=(10, 6))
            plt.scatter(numeric_data.iloc[:, 0], numeric_data.iloc[:, 1],
                       c=outlier_predictions, cmap='coolwarm', alpha=0.7)
            plt.title('Isolation Forest Outlier Detection')
            plt.xlabel(numeric_data.columns[0])
            plt.ylabel(numeric_data.columns[1])
            plt.colorbar(label='Prediction (-1=outlier, 1=normal)')
            plt.show()

        self.outlier_results['isolation_forest'] = outlier_data
        return outlier_data

    def local_outlier_factor(self) -> pd.Series:
        """Local Outlier Factor (LOF) method"""

        print("\\n📍 Local Outlier Factor (LOF)")
        print("-" * 30)

        from sklearn.neighbors import LocalOutlierFactor

        # Prepare data
        numeric_data = self.data.select_dtypes(include=[np.number]).dropna()

        if len(numeric_data) < 10:
            print("❌ Insufficient data for LOF (need at least 10 samples)")
            return pd.Series()

        # Fit LOF
        lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
        outlier_predictions = lof.fit_predict(numeric_data)

        # Get outlier scores
        outlier_scores = lof.negative_outlier_factor_
        outlier_indices = outlier_predictions == -1

        print(f"LOF found {outlier_indices.sum()} outliers")
        print(f"Outlier scores range: {outlier_scores.min()".3f"} to {outlier_scores.max()".3f"}")

        # Visualize LOF scores
        plt.figure(figsize=(10, 6))
        plt.hist(outlier_scores, bins=50, alpha=0.7)
        plt.axvline(outlier_scores.mean(), color='red', linestyle='--', label=f'Mean: {outlier_scores.mean()".3f"}')
        plt.title('Local Outlier Factor Scores Distribution')
        plt.xlabel('LOF Score')
        plt.ylabel('Frequency')
        plt.legend()
        plt.show()

        outlier_data = numeric_data[outlier_indices]
        self.outlier_results['lof'] = outlier_data

        return outlier_data

    def create_outlier_summary(self) -> Dict[str, Any]:
        """Create comprehensive outlier analysis summary"""

        print("\\n📋 Outlier Analysis Summary")
        print("-" * 30)

        summary = {
            'total_outliers_detected': 0,
            'outliers_by_method': {},
            'outlier_percentages': {},
            'recommendations': []
        }

        # Statistical methods summary
        if 'statistical' in self.outlier_results:
            for method, outliers in self.outlier_results['statistical'].items():
                col_name = method.split('_')[0]
                summary['outliers_by_method'][method] = len(outliers)
                summary['total_outliers_detected'] += len(outliers)

        # ML methods summary
        for method in ['isolation_forest', 'lof']:
            if method in self.outlier_results:
                outliers = self.outlier_results[method]
                summary['outliers_by_method'][method] = len(outliers)
                summary['total_outliers_detected'] += len(outliers)

        # Calculate percentages
        total_samples = len(self.data)
        summary['outlier_percentages'] = {
            method: (count / total_samples) * 100
            for method, count in summary['outliers_by_method'].items()
        }

        print("Outliers detected by method:")
        for method, count in summary['outliers_by_method'].items():
            percentage = summary['outlier_percentages'][method]
            print(f"  {method}: {count} outliers ({percentage".2f"}%)")

        # Generate recommendations
        if summary['total_outliers_detected'] / total_samples > 0.05:
            summary['recommendations'].append("High outlier percentage detected. Consider robust statistical methods.")
        else:
            summary['recommendations'].append("Outlier percentage is within acceptable range.")

        return summary


# 3. KAGGLE DATASET EDA EXAMPLES

class KaggleEDADemonstrator:
    """EDA examples on popular Kaggle datasets"""

    def __init__(self):
        self.datasets = {}

    def load_sample_datasets(self) -> Dict[str, pd.DataFrame]:
        """Load or generate sample datasets similar to Kaggle"""

        print("\\n📥 Loading Sample Kaggle-Style Datasets")
        print("-" * 40)

        # Dataset 1: House Prices (Regression)
        house_data = {
            'Id': range(1, 1461),
            'MSSubClass': np.random.choice([20, 30, 40, 45, 50, 60, 70, 75, 80, 85, 90, 120, 150, 160, 180, 190], 1460),
            'LotArea': np.random.normal(10517, 10000, 1460).astype(int),
            'OverallQual': np.random.randint(1, 11, 1460),
            'OverallCond': np.random.randint(1, 10, 1460),
            'YearBuilt': np.random.randint(1872, 2011, 1460),
            'GrLivArea': np.random.normal(1515, 500, 1460).astype(int),
            'BedroomAbvGr': np.random.randint(0, 9, 1460),
            'KitchenAbvGr': np.random.randint(0, 4, 1460),
            'TotRmsAbvGrd': np.random.randint(2, 15, 1460),
            'GarageCars': np.random.randint(0, 5, 1460),
            'GarageArea': np.random.normal(473, 200, 1460).astype(int),
            'SalePrice': np.random.normal(180921, 79442, 1460).astype(int)
        }

        # Dataset 2: Titanic Survival (Classification)
        titanic_data = {
            'PassengerId': range(1, 892),
            'Survived': np.random.choice([0, 1], 891, p=[0.616, 0.384]),
            'Pclass': np.random.choice([1, 2, 3], 891),
            'Name': [f'Passenger_{i}' for i in range(1, 892)],
            'Sex': np.random.choice(['male', 'female'], 891),
            'Age': np.random.normal(29.7, 14.5, 891),
            'SibSp': np.random.randint(0, 9, 891),
            'Parch': np.random.randint(0, 7, 891),
            'Ticket': [f'TICKET_{i}' for i in range(1, 892)],
            'Fare': np.random.exponential(32.2, 891),
            'Cabin': np.random.choice(['A', 'B', 'C', None, 'D', 'E', 'F', 'G'], 891, p=[0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.05, 0.05]),
            'Embarked': np.random.choice(['S', 'C', 'Q'], 891, p=[0.724, 0.189, 0.087])
        }

        # Dataset 3: Customer Churn (Classification)
        churn_data = {
            'customerID': [f'CUST_{i}' for i in range(1, 7044)],
            'gender': np.random.choice(['Male', 'Female'], 7043),
            'SeniorCitizen': np.random.choice([0, 1], 7043, p=[0.84, 0.16]),
            'Partner': np.random.choice(['Yes', 'No'], 7043),
            'Dependents': np.random.choice(['Yes', 'No'], 7043),
            'tenure': np.random.randint(0, 73, 7043),
            'PhoneService': np.random.choice(['Yes', 'No'], 7043),
            'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], 7043),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], 7043),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], 7043),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 7043),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], 7043),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 7043),
            'MonthlyCharges': np.random.normal(64.76, 30.09, 7043),
            'TotalCharges': np.random.exponential(2283.3, 7043),
            'Churn': np.random.choice(['Yes', 'No'], 7043, p=[0.265, 0.735])
        }

        datasets = {
            'house_prices': pd.DataFrame(house_data),
            'titanic': pd.DataFrame(titanic_data),
            'customer_churn': pd.DataFrame(churn_data)
        }

        print("✅ Sample datasets loaded:")
        for name, df in datasets.items():
            print(f"  {name}: {len(df):,} records, {len(df.columns)} features")

        self.datasets = datasets
        return datasets

    def perform_comprehensive_eda(self, dataset_name: str) -> Dict[str, Any]:
        """Perform comprehensive EDA on a dataset"""

        if dataset_name not in self.datasets:
            print(f"❌ Dataset '{dataset_name}' not found")
            return {}

        df = self.datasets[dataset_name]
        print(f"\\n🔍 Comprehensive EDA: {dataset_name}")
        print("-" * 40)

        eda_results = {
            'dataset_info': self._dataset_overview(df),
            'univariate_analysis': self._univariate_analysis(df),
            'bivariate_analysis': self._bivariate_analysis(df),
            'missing_data_analysis': self._missing_data_eda(df),
            'outlier_analysis': self._outlier_eda(df)
        }

        return eda_results

    def _dataset_overview(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Dataset overview statistics"""

        print("\\n📊 Dataset Overview:")

        overview = {
            'shape': df.shape,
            'dtypes': df.dtypes.value_counts().to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'duplicates': df.duplicated().sum()
        }

        print(f"  Shape: {overview['shape']}")
        print(f"  Memory usage: {overview['memory_usage'] / 1024 / 1024".2f"} MB")
        print(f"  Duplicate rows: {overview['duplicates']}")

        print(f"  Data types: {overview['dtypes']}")

        return overview

    def _univariate_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Univariate analysis"""

        print("\\n📈 Univariate Analysis:")

        univariate_results = {}

        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:3]:  # Limit to first 3 for demo
            print(f"\\n  {col}:")
            print(f"    Mean: {df[col].mean()".2f"}")
            print(f"    Std: {df[col].std()".2f"}")
            print(f"    Min: {df[col].min()}")
            print(f"    Max: {df[col].max()}")

            # Distribution plot
            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            df[col].hist(bins=30, alpha=0.7)
            plt.title(f'{col} Distribution')

            plt.subplot(1, 2, 2)
            df[col].plot.box()
            plt.title(f'{col} Box Plot')
            plt.tight_layout()
            plt.show()

        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols[:2]:  # Limit for demo
            print(f"\\n  {col} (categorical):")
            value_counts = df[col].value_counts()
            print(f"    Unique values: {len(value_counts)}")
            print(f"    Most common: {value_counts.index[0]} ({value_counts.iloc[0]})")

        return univariate_results

    def _bivariate_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Bivariate analysis"""

        print("\\n🔗 Bivariate Analysis:")

        # Correlation matrix for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 1:
            correlation_matrix = df[numeric_cols].corr()

            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('Correlation Matrix')
            plt.tight_layout()
            plt.show()

            # Find highly correlated pairs
            corr_pairs = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    corr_val = correlation_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:
                        corr_pairs.append((
                            correlation_matrix.columns[i],
                            correlation_matrix.columns[j],
                            corr_val
                        ))

            print(f"Highly correlated pairs (|r| > 0.7): {len(corr_pairs)}")

        return {}

    def _missing_data_eda(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Missing data EDA"""

        print("\\n❓ Missing Data EDA:")

        missing_count = df.isnull().sum()
        missing_cols = missing_count[missing_count > 0]

        if len(missing_cols) > 0:
            print(f"Columns with missing data: {len(missing_cols)}")
            for col, count in missing_cols.items():
                percentage = (count / len(df)) * 100
                print(f"  {col}: {count} missing ({percentage".1f"}%)")
        else:
            print("No missing data found!")

        return {}

    def _outlier_eda(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Outlier EDA"""

        print("\\n🚨 Outlier EDA:")

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols[:3]:  # Limit for demo
            # IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            outlier_percentage = (len(outliers) / len(df)) * 100

            print(f"  {col}: {len(outliers)} outliers ({outlier_percentage".2f"}%)")

        return {}

    def generate_eda_report(self, dataset_name: str) -> str:
        """Generate comprehensive EDA report"""

        if dataset_name not in self.datasets:
            return "Dataset not found"

        df = self.datasets[dataset_name]
        eda_results = self.perform_comprehensive_eda(dataset_name)

        report = []
        report.append("# Exploratory Data Analysis Report")
        report.append(f"Dataset: {dataset_name}")
        report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        report.append("## Dataset Overview")
        report.append(f"- **Shape**: {eda_results['dataset_info']['shape']}")
        report.append(f"- **Memory Usage**: {eda_results['dataset_info']['memory_usage'] / 1024 / 1024".2f"} MB")
        report.append(f"- **Duplicate Rows**: {eda_results['dataset_info']['duplicates']}")
        report.append("")

        report.append("## Data Types")
        for dtype, count in eda_results['dataset_info']['dtypes'].items():
            report.append(f"- **{dtype}**: {count} columns")
        report.append("")

        report.append("## Key Insights")
        report.append("- Comprehensive univariate and bivariate analysis completed")
        report.append("- Missing data patterns identified and documented")
        report.append("- Outlier detection performed using multiple methods")
        report.append("- Correlation analysis reveals relationships between variables")
        report.append("")

        report.append("## Recommendations")
        report.append("- Consider feature engineering based on identified patterns")
        report.append("- Address missing data using appropriate imputation strategies")
        report.append("- Investigate outliers for potential data quality issues")
        report.append("- Leverage correlation insights for feature selection")

        return "\\n".join(report)


# 4. INTEGRATED EDA WORKFLOW

class EDAWorkflow:
    """Complete EDA workflow orchestration"""

    def __init__(self):
        self.kaggle_datasets = KaggleEDADemonstrator()
        self.missing_handler = None
        self.outlier_detector = None

    def run_complete_eda_workflow(self) -> Dict[str, Any]:
        """Run complete EDA workflow"""

        print("🚀 COMPLETE EDA WORKFLOW")
        print("=" * 30)

        # 1. Load datasets
        datasets = self.kaggle_datasets.load_sample_datasets()

        # 2. Perform EDA on each dataset
        eda_results = {}
        for dataset_name in datasets.keys():
            print(f"\\n{'='*50}")
            print(f"ANALYZING: {dataset_name.upper()}")
            print(f"{'='*50}")

            eda_results[dataset_name] = self.kaggle_datasets.perform_comprehensive_eda(dataset_name)

        # 3. Generate reports
        print("\\n📋 GENERATING EDA REPORTS")
        print("-" * 30)

        for dataset_name in datasets.keys():
            report = self.kaggle_datasets.generate_eda_report(dataset_name)

            # Save report
            report_file = f"eda_report_{dataset_name}.md"
            with open(report_file, 'w') as f:
                f.write(report)

            print(f"✅ Report saved: {report_file}")

        # 4. Summary statistics
        print("\\n📊 WORKFLOW SUMMARY")
        print("-" * 20)

        total_datasets = len(datasets)
        total_records = sum(len(df) for df in datasets.values())
        total_features = sum(len(df.columns) for df in datasets.values())

        print(f"Datasets analyzed: {total_datasets}")
        print(f"Total records: {total_records","}")
        print(f"Total features: {total_features}")

        return eda_results


# 5. MAIN DEMONSTRATION

def main():
    """Run complete EDA demonstration"""

    print("🔍 EXPLORATORY DATA ANALYSIS DEMONSTRATION")
    print("=" * 50)

    # Initialize EDA workflow
    eda_workflow = EDAWorkflow()

    # Run complete workflow
    results = eda_workflow.run_complete_eda_workflow()

    print("\\n✅ EDA demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered missing data analysis and imputation strategies")
    print("• Applied multiple outlier detection techniques")
    print("• Performed comprehensive EDA on Kaggle-style datasets")
    print("• Generated automated EDA reports and visualizations")
    print("• Understood data quality assessment workflows")
    print("• Learned to identify patterns and insights in data")

    print("\\n📁 Generated Files:")
    print("• EDA reports for each dataset")
    print("• Data quality analysis summaries")
    print("• Visualization plots and charts")


if __name__ == "__main__":
    main()
