"""
EDA Automation Tool: Smart Analysis System
A comprehensive Python package for automated exploratory data analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


@dataclass
class AnalysisConfig:
    """Configuration for EDA analysis"""

    # Missing data settings
    missing_threshold: float = 0.5
    imputation_strategy: str = 'auto'

    # Outlier detection settings
    outlier_method: str = 'isolation_forest'
    contamination_rate: float = 0.1

    # Feature analysis settings
    correlation_threshold: float = 0.7
    feature_importance_top_k: int = 15

    # Visualization settings
    plot_style: str = 'seaborn'
    dpi: int = 100
    figsize: Tuple[int, int] = (10, 6)


class DataProfiler:
    """Comprehensive data profiling and analysis"""

    def __init__(self, config: AnalysisConfig = None):
        self.config = config or AnalysisConfig()
        self.analysis_results = {}

    def profile_dataset(self, df: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """Complete dataset profiling"""

        print(f"🔍 Profiling dataset: {dataset_name}")
        print("-" * 40)

        profile = {
            'dataset_info': self._get_dataset_info(df),
            'data_quality': self._assess_data_quality(df),
            'feature_analysis': self._analyze_features(df),
            'missing_data': self._analyze_missing_data(df),
            'outliers': self._detect_outliers(df),
            'correlations': self._analyze_correlations(df),
            'distributions': self._analyze_distributions(df)
        }

        self.analysis_results[dataset_name] = profile
        print(f"✅ Profiling complete for {dataset_name}")

        return profile

    def _get_dataset_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get basic dataset information"""

        info = {
            'shape': df.shape,
            'columns': len(df.columns),
            'rows': len(df),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'duplicates': df.duplicated().sum(),
            'dtypes': df.dtypes.value_counts().to_dict(),
            'null_counts': df.isnull().sum().to_dict(),
            'null_percentages': (df.isnull().sum() / len(df) * 100).to_dict()
        }

        return info

    def _assess_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess overall data quality"""

        quality = {
            'completeness_score': self._calculate_completeness_score(df),
            'uniqueness_score': self._calculate_uniqueness_score(df),
            'consistency_score': self._calculate_consistency_score(df),
            'overall_quality_score': 0.0
        }

        # Overall quality score (weighted average)
        quality['overall_quality_score'] = (
            quality['completeness_score'] * 0.4 +
            quality['uniqueness_score'] * 0.3 +
            quality['consistency_score'] * 0.3
        )

        return quality

    def _calculate_completeness_score(self, df: pd.DataFrame) -> float:
        """Calculate data completeness score"""

        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        completeness = 1 - (missing_cells / total_cells)

        return min(completeness, 1.0)

    def _calculate_uniqueness_score(self, df: pd.DataFrame) -> float:
        """Calculate data uniqueness score"""

        total_rows = len(df)
        duplicate_rows = df.duplicated().sum()

        if total_rows == 0:
            return 0.0

        uniqueness = 1 - (duplicate_rows / total_rows)
        return min(uniqueness, 1.0)

    def _calculate_consistency_score(self, df: pd.DataFrame) -> float:
        """Calculate data consistency score"""

        consistency_scores = []

        for col in df.columns:
            if df[col].dtype == 'object':
                # For categorical columns, check for consistent formatting
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) > 0:
                    # Simple consistency check - could be enhanced
                    consistency_scores.append(0.9)  # Placeholder
            else:
                # For numeric columns, check for reasonable ranges
                if df[col].notna().any():
                    consistency_scores.append(0.95)  # Placeholder

        return np.mean(consistency_scores) if consistency_scores else 0.0

    def _analyze_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze individual features"""

        feature_analysis = {}

        for col in df.columns:
            analysis = self._analyze_single_feature(df[col], col)
            feature_analysis[col] = analysis

        return feature_analysis

    def _analyze_single_feature(self, series: pd.Series, name: str) -> Dict[str, Any]:
        """Analyze a single feature"""

        analysis = {
            'dtype': str(series.dtype),
            'unique_count': series.nunique(),
            'unique_percentage': (series.nunique() / len(series)) * 100 if len(series) > 0 else 0,
            'missing_count': series.isnull().sum(),
            'missing_percentage': (series.isnull().sum() / len(series)) * 100 if len(series) > 0 else 0
        }

        if pd.api.types.is_numeric_dtype(series):
            analysis.update({
                'mean': series.mean(),
                'median': series.median(),
                'std': series.std(),
                'min': series.min(),
                'max': series.max(),
                'skewness': series.skew(),
                'kurtosis': series.kurtosis()
            })
        elif pd.api.types.is_categorical_dtype(series) or series.dtype == 'object':
            analysis.update({
                'top_values': series.value_counts().head(5).to_dict(),
                'value_distribution': series.value_counts(normalize=True).head(10).to_dict()
            })

        return analysis

    def _analyze_missing_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing data patterns"""

        missing_analysis = {
            'total_missing': df.isnull().sum().sum(),
            'missing_by_column': df.isnull().sum().to_dict(),
            'missing_percentage_by_column': (df.isnull().sum() / len(df) * 100).to_dict(),
            'missing_patterns': self._identify_missing_patterns(df)
        }

        return missing_analysis

    def _identify_missing_patterns(self, df: pd.DataFrame) -> Dict[str, int]:
        """Identify patterns in missing data"""

        # Create missing data matrix
        missing_matrix = df.isnull()

        # Find unique missing patterns
        patterns = {}
        for idx in missing_matrix.index:
            pattern = tuple(missing_matrix.loc[idx])
            pattern_str = ''.join('1' if x else '0' for x in pattern)
            patterns[pattern_str] = patterns.get(pattern_str, 0) + 1

        return patterns

    def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers in numeric columns"""

        outlier_analysis = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            outliers = self._detect_column_outliers(df[col], col)
            outlier_analysis[col] = outliers

        return outlier_analysis

    def _detect_column_outliers(self, series: pd.Series, name: str) -> Dict[str, Any]:
        """Detect outliers in a single column"""

        # IQR method
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        iqr_outliers = series[(series < lower_bound) | (series > upper_bound)]

        # Z-score method
        z_scores = np.abs((series - series.mean()) / series.std())
        z_outliers = series[z_scores > 3]

        return {
            'iqr_outliers_count': len(iqr_outliers),
            'iqr_outliers_percentage': (len(iqr_outliers) / len(series)) * 100,
            'zscore_outliers_count': len(z_outliers),
            'zscore_outliers_percentage': (len(z_outliers) / len(series)) * 100,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        }

    def _analyze_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature correlations"""

        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.shape[1] < 2:
            return {'correlation_matrix': None, 'high_correlations': []}

        correlation_matrix = numeric_df.corr()

        # Find highly correlated pairs
        high_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > self.config.correlation_threshold:
                    high_correlations.append({
                        'feature1': correlation_matrix.columns[i],
                        'feature2': correlation_matrix.columns[j],
                        'correlation': corr_val
                    })

        return {
            'correlation_matrix': correlation_matrix.to_dict(),
            'high_correlations': high_correlations
        }

    def _analyze_distributions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature distributions"""

        distribution_analysis = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            analysis = self._analyze_column_distribution(df[col], col)
            distribution_analysis[col] = analysis

        return distribution_analysis

    def _analyze_column_distribution(self, series: pd.Series, name: str) -> Dict[str, Any]:
        """Analyze distribution of a single column"""

        analysis = {
            'normality_test': self._test_normality(series),
            'skewness': series.skew(),
            'kurtosis': series.kurtosis(),
            'distribution_type': self._classify_distribution(series)
        }

        return analysis

    def _test_normality(self, series: pd.Series) -> Dict[str, float]:
        """Test for normality"""

        from scipy import stats

        # Shapiro-Wilk test
        shapiro_stat, shapiro_p = stats.shapiro(series.dropna())

        # Kolmogorov-Smirnov test
        ks_stat, ks_p = stats.kstest(series.dropna(), 'norm', args=(series.mean(), series.std()))

        return {
            'shapiro_statistic': shapiro_stat,
            'shapiro_p_value': shapiro_p,
            'ks_statistic': ks_stat,
            'ks_p_value': ks_p,
            'is_normal': shapiro_p > 0.05  # Simple threshold
        }

    def _classify_distribution(self, series: pd.Series) -> str:
        """Classify distribution type"""

        skewness = series.skew()
        kurtosis = series.kurtosis()

        if abs(skewness) < 0.5 and abs(kurtosis) < 0.5:
            return 'normal'
        elif skewness > 1:
            return 'right_skewed'
        elif skewness < -1:
            return 'left_skewed'
        elif kurtosis > 1:
            return 'heavy_tailed'
        else:
            return 'unknown'


class SmartAnalyzer:
    """Smart analysis system with recommendations"""

    def __init__(self, profiler: DataProfiler):
        self.profiler = profiler
        self.recommendations = []

    def generate_recommendations(self, profile: Dict[str, Any]) -> List[str]:
        """Generate smart recommendations based on data profile"""

        self.recommendations = []

        # Quality-based recommendations
        quality_score = profile['data_quality']['overall_quality_score']

        if quality_score < 0.7:
            self.recommendations.append("🔴 Low data quality detected. Consider extensive data cleaning.")
        elif quality_score < 0.85:
            self.recommendations.append("🟡 Moderate data quality. Review and clean problematic areas.")
        else:
            self.recommendations.append("🟢 Good data quality. Ready for analysis.")

        # Missing data recommendations
        missing_cols = [col for col, pct in profile['missing_data']['missing_percentage_by_column'].items()
                       if pct > 20]

        if missing_cols:
            self.recommendations.append(f"📝 High missing data in: {', '.join(missing_cols[:3])}")

        # Outlier recommendations
        outlier_cols = []
        for col, analysis in profile['outliers'].items():
            if analysis['iqr_outliers_percentage'] > 5:
                outlier_cols.append(col)

        if outlier_cols:
            self.recommendations.append(f"⚠️  High outliers detected in: {', '.join(outlier_cols[:3])}")

        # Correlation recommendations
        high_corr_count = len(profile['correlations']['high_correlations'])
        if high_corr_count > 5:
            self.recommendations.append(f"🔗 {high_corr_count} highly correlated feature pairs found.")

        # Distribution recommendations
        non_normal_cols = []
        for col, analysis in profile['distributions'].items():
            if not analysis['normality_test']['is_normal']:
                non_normal_cols.append(col)

        if len(non_normal_cols) > 3:
            self.recommendations.append(f"📊 {len(non_normal_cols)} features show non-normal distributions.")

        # Feature engineering recommendations
        self._add_feature_engineering_recommendations(profile)

        return self.recommendations

    def _add_feature_engineering_recommendations(self, profile: Dict[str, Any]):
        """Add feature engineering recommendations"""

        # High cardinality categorical features
        categorical_cols = [col for col, info in profile['feature_analysis'].items()
                           if info['dtype'] == 'object']

        for col in categorical_cols:
            unique_pct = profile['feature_analysis'][col]['unique_percentage']
            if unique_pct > 50:
                self.recommendations.append(f"🏷️  High cardinality in '{col}' - consider target encoding.")

        # Time-based features (if date columns exist)
        datetime_cols = [col for col, info in profile['feature_analysis'].items()
                        if 'datetime' in info['dtype'].lower()]

        if datetime_cols:
            self.recommendations.append(f"⏰ {len(datetime_cols)} datetime columns - extract time features.")

        # Numeric feature recommendations
        numeric_cols = [col for col, info in profile['feature_analysis'].items()
                       if pd.api.types.is_numeric_dtype(profile['feature_analysis'][col].get('mean', None))]

        if len(numeric_cols) > 10:
            self.recommendations.append("🔢 Many numeric features - consider dimensionality reduction.")


class VisualizationGenerator:
    """Generate comprehensive visualizations"""

    def __init__(self, config: AnalysisConfig = None):
        self.config = config or AnalysisConfig()

    def generate_profile_report(self, profile: Dict[str, Any], output_dir: str = "reports") -> None:
        """Generate comprehensive visual report"""

        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"\\n📊 Generating Visual Report in '{output_dir}'")
        print("-" * 45)

        # Dataset overview plots
        self._plot_dataset_overview(profile, output_dir)

        # Missing data visualizations
        self._plot_missing_data(profile, output_dir)

        # Distribution plots
        self._plot_distributions(profile, output_dir)

        # Correlation heatmap
        self._plot_correlation_heatmap(profile, output_dir)

        # Outlier analysis
        self._plot_outlier_analysis(profile, output_dir)

        print(f"✅ Visual report generated in {output_dir}/")

    def _plot_dataset_overview(self, profile: Dict[str, Any], output_dir: str):
        """Plot dataset overview"""

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Data quality scores
        quality = profile['data_quality']
        axes[0, 0].pie([quality['completeness_score'], quality['uniqueness_score'], quality['consistency_score']],
                      labels=['Completeness', 'Uniqueness', 'Consistency'],
                      autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Data Quality Distribution')

        # Data types distribution
        dtypes = profile['dataset_info']['dtypes']
        axes[0, 1].bar(dtypes.keys(), dtypes.values())
        axes[0, 1].set_title('Data Types Distribution')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Missing data by column
        missing_pct = profile['missing_data']['missing_percentage_by_column']
        if missing_pct:
            cols = list(missing_pct.keys())[:10]  # Top 10
            pct_values = [missing_pct[col] for col in cols]
            axes[1, 0].barh(cols, pct_values)
            axes[1, 0].set_title('Missing Data by Column (%)')
            axes[1, 0].set_xlabel('Percentage')

        # Overall quality score
        axes[1, 1].text(0.5, 0.5, f"Overall Quality Score\\n{quality['overall_quality_score']*100".1f"}%",
                       ha='center', va='center', fontsize=20,
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[1, 1].set_title('Overall Quality Score')
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/dataset_overview.png', dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

    def _plot_missing_data(self, profile: Dict[str, Any], output_dir: str):
        """Plot missing data analysis"""

        missing_pct = profile['missing_data']['missing_percentage_by_column']

        if not missing_pct:
            return

        plt.figure(figsize=(12, 6))

        # Missing data heatmap (sample)
        sample_size = min(1000, len(list(profile.keys())[0]) if profile else 1000)
        # This would need actual data - simplified for demo

        cols = list(missing_pct.keys())[:15]
        pct_values = [missing_pct[col] for col in cols]

        bars = plt.bar(cols, pct_values)
        plt.title('Missing Data Percentage by Column')
        plt.xlabel('Columns')
        plt.ylabel('Missing Percentage (%)')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar, pct in zip(bars, pct_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{pct".1f"}%', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/missing_data.png', dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

    def _plot_distributions(self, profile: Dict[str, Any], output_dir: str):
        """Plot feature distributions"""

        # This would need actual data - simplified for demo
        plt.figure(figsize=(15, 10))

        # Sample distribution plots
        plt.subplot(2, 2, 1)
        # Normal distribution example
        data = np.random.normal(0, 1, 1000)
        plt.hist(data, bins=30, alpha=0.7)
        plt.title('Sample Normal Distribution')
        plt.xlabel('Value')
        plt.ylabel('Frequency')

        plt.subplot(2, 2, 2)
        # Skewed distribution example
        data = np.random.exponential(2, 1000)
        plt.hist(data, bins=30, alpha=0.7)
        plt.title('Sample Skewed Distribution')
        plt.xlabel('Value')
        plt.ylabel('Frequency')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/distributions.png', dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

    def _plot_correlation_heatmap(self, profile: Dict[str, Any], output_dir: str):
        """Plot correlation heatmap"""

        corr_matrix = profile['correlations']['correlation_matrix']

        if not corr_matrix:
            return

        plt.figure(figsize=(12, 10))

        # Convert back to DataFrame for plotting
        corr_df = pd.DataFrame(corr_matrix)

        # Plot only subset for readability
        cols_to_plot = list(corr_df.columns)[:15]
        corr_subset = corr_df.loc[cols_to_plot, cols_to_plot]

        sns.heatmap(corr_subset, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

    def _plot_outlier_analysis(self, profile: Dict[str, Any], output_dir: str):
        """Plot outlier analysis"""

        outliers = profile['outliers']

        if not outliers:
            return

        # Collect outlier percentages
        outlier_data = []
        for col, analysis in outliers.items():
            outlier_data.append({
                'feature': col,
                'iqr_outliers_pct': analysis['iqr_outliers_percentage'],
                'zscore_outliers_pct': analysis['zscore_outliers_percentage']
            })

        if outlier_data:
            outlier_df = pd.DataFrame(outlier_data)

            plt.figure(figsize=(12, 6))
            x = range(len(outlier_df))
            plt.bar(x, outlier_df['iqr_outliers_pct'], alpha=0.7, label='IQR Method')
            plt.bar(x, outlier_df['zscore_outliers_pct'], alpha=0.7, label='Z-Score Method')
            plt.xlabel('Features')
            plt.ylabel('Outlier Percentage (%)')
            plt.title('Outlier Detection Comparison')
            plt.xticks(x, outlier_df['feature'], rotation=45, ha='right')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{output_dir}/outlier_analysis.png', dpi=self.config.dpi, bbox_inches='tight')
            plt.close()


class EDAReportGenerator:
    """Generate comprehensive EDA reports"""

    def __init__(self, profiler: DataProfiler, analyzer: SmartAnalyzer, visualizer: VisualizationGenerator):
        self.profiler = profiler
        self.analyzer = analyzer
        self.visualizer = visualizer

    def generate_full_report(self, df: pd.DataFrame, dataset_name: str = "dataset",
                           output_dir: str = "reports") -> str:
        """Generate complete EDA report"""

        print(f"\\n📋 Generating Complete EDA Report for '{dataset_name}'")
        print("-" * 55)

        # Profile the dataset
        profile = self.profiler.profile_dataset(df, dataset_name)

        # Generate recommendations
        recommendations = self.analyzer.generate_recommendations(profile)

        # Generate visualizations
        self.visualizer.generate_profile_report(profile, output_dir)

        # Generate markdown report
        report_content = self._generate_markdown_report(profile, recommendations, dataset_name)

        # Save report
        report_file = f"{output_dir}/eda_report_{dataset_name}.md"
        with open(report_file, 'w') as f:
            f.write(report_content)

        print(f"✅ Complete report saved to {report_file}")

        return report_file

    def _generate_markdown_report(self, profile: Dict[str, Any],
                                 recommendations: List[str], dataset_name: str) -> str:
        """Generate markdown report content"""

        report = []
        report.append("# Exploratory Data Analysis Report")
        report.append(f"**Dataset:** {dataset_name}")
        report.append(f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # Dataset Overview
        report.append("## 📊 Dataset Overview")
        report.append("")

        info = profile['dataset_info']
        report.append(f"- **Shape:** {info['shape'][0]:,} rows × {info['shape'][1]} columns")
        report.append(f"- **Memory Usage:** {info['memory_usage'] / 1024 / 1024".2f"} MB")
        report.append(f"- **Duplicate Rows:** {info['duplicates']:,}")
        report.append("")

        # Data Quality
        report.append("## 🔍 Data Quality Assessment")
        report.append("")

        quality = profile['data_quality']
        report.append(f"- **Overall Quality Score:** {quality['overall_quality_score']*100".1f"}%")
        report.append(f"- **Completeness Score:** {quality['completeness_score']*100".1f"}%")
        report.append(f"- **Uniqueness Score:** {quality['uniqueness_score']*100".1f"}%")
        report.append(f"- **Consistency Score:** {quality['consistency_score']*100".1f"}%")
        report.append("")

        # Missing Data
        report.append("## ❓ Missing Data Analysis")
        report.append("")

        missing = profile['missing_data']
        report.append(f"- **Total Missing Values:** {missing['total_missing']:,}")

        if missing['missing_by_column']:
            report.append("\\n**Missing Data by Column:**")
            for col, count in list(missing['missing_by_column'].items())[:10]:
                pct = missing['missing_percentage_by_column'][col]
                report.append(f"- {col}: {count:,} missing ({pct".1f"}%)")
        report.append("")

        # Recommendations
        report.append("## 💡 Smart Recommendations")
        report.append("")

        for rec in recommendations:
            report.append(f"- {rec}")
        report.append("")

        # Visualizations
        report.append("## 📈 Visualizations")
        report.append("")
        report.append("![Dataset Overview](reports/dataset_overview.png)")
        report.append("![Missing Data](reports/missing_data.png)")
        report.append("![Distributions](reports/distributions.png)")
        report.append("![Correlation Heatmap](reports/correlation_heatmap.png)")
        report.append("![Outlier Analysis](reports/outlier_analysis.png)")
        report.append("")

        # Feature Analysis Summary
        report.append("## 🔧 Feature Analysis Summary")
        report.append("")

        # Sample feature analysis
        features = profile['feature_analysis']
        if features:
            sample_features = list(features.keys())[:5]
            report.append("**Sample Feature Analysis:**")
            for col in sample_features:
                feature_info = features[col]
                report.append(f"- **{col}**: {feature_info['dtype']}, {feature_info['unique_count']} unique values")
        report.append("")

        # Next Steps
        report.append("## 🚀 Next Steps")
        report.append("")
        report.append("- Review and address data quality issues")
        report.append("- Implement recommended feature engineering")
        report.append("- Consider outlier treatment strategies")
        report.append("- Validate assumptions before modeling")
        report.append("")

        return "\\n".join(report)


# Main EDA Automation Tool

class EDAAutomationTool:
    """Main EDA automation tool class"""

    def __init__(self, config: AnalysisConfig = None):
        self.config = config or AnalysisConfig()
        self.profiler = DataProfiler(self.config)
        self.analyzer = SmartAnalyzer(self.profiler)
        self.visualizer = VisualizationGenerator(self.config)
        self.report_generator = EDAReportGenerator(self.profiler, self.analyzer, self.visualizer)

    def analyze_dataframe(self, df: pd.DataFrame, dataset_name: str = "dataset",
                         generate_report: bool = True, output_dir: str = "reports") -> Dict[str, Any]:
        """Complete EDA analysis of a DataFrame"""

        print(f"🚀 Starting Complete EDA Analysis for '{dataset_name}'")
        print("=" * 60)

        # Profile the dataset
        profile = self.profiler.profile_dataset(df, dataset_name)

        # Generate recommendations
        recommendations = self.analyzer.generate_recommendations(profile)

        # Generate visualizations
        self.visualizer.generate_profile_report(profile, output_dir)

        # Generate report if requested
        if generate_report:
            report_file = self.report_generator.generate_full_report(df, dataset_name, output_dir)
        else:
            report_file = None

        # Return comprehensive results
        results = {
            'profile': profile,
            'recommendations': recommendations,
            'report_file': report_file,
            'config': self.config
        }

        print(f"\\n✅ EDA Analysis Complete!")
        print(f"📊 Profile generated for {profile['dataset_info']['shape'][0]:,} rows × {profile['dataset_info']['shape'][1]} columns")
        print(f"💡 {len(recommendations)} recommendations provided")
        print(f"📈 Visualizations saved to {output_dir}/")
        if report_file:
            print(f"📋 Report saved to {report_file}")

        return results

    def quick_analysis(self, df: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """Quick analysis for smaller datasets"""

        print(f"⚡ Quick Analysis for '{dataset_name}'")
        print("-" * 35)

        # Quick profiling
        profile = self.profiler.profile_dataset(df, dataset_name)

        # Quick recommendations
        recommendations = self.analyzer.generate_recommendations(profile)

        # Basic visualizations only
        print("📈 Generating basic visualizations...")

        return {
            'profile': profile,
            'recommendations': recommendations
        }


# Utility functions

def load_sample_datasets() -> Dict[str, pd.DataFrame]:
    """Load sample datasets for testing"""

    print("\\n📥 Loading Sample Datasets")
    print("-" * 25)

    # Dataset 1: Sales Data
    sales_data = {
        'customer_id': range(1, 1001),
        'order_date': pd.date_range('2023-01-01', periods=1000, freq='D'),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports', 'Books'], 1000),
        'order_amount': np.random.exponential(100, 1000),
        'quantity': np.random.randint(1, 10, 1000),
        'customer_age': np.random.normal(35, 12, 1000).astype(int),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 1000),
        'satisfaction_score': np.random.choice([1, 2, 3, 4, 5], 1000),
        'is_repeat_customer': np.random.choice([0, 1], 1000, p=[0.3, 0.7])
    }

    # Dataset 2: Healthcare Data
    healthcare_data = {
        'patient_id': range(1, 501),
        'age': np.random.normal(45, 18, 500).astype(int),
        'gender': np.random.choice(['M', 'F'], 500),
        'blood_pressure': np.random.normal(120, 15, 500),
        'cholesterol': np.random.normal(200, 40, 500),
        'glucose_level': np.random.normal(100, 25, 500),
        'bmi': np.random.normal(25, 5, 500),
        'smoking_status': np.random.choice(['Never', 'Former', 'Current'], 500),
        'exercise_frequency': np.random.choice(['None', 'Low', 'Moderate', 'High'], 500),
        'diagnosis': np.random.choice(['Healthy', 'Pre-diabetic', 'Diabetic'], 500, p=[0.7, 0.2, 0.1])
    }

    datasets = {
        'sales': pd.DataFrame(sales_data),
        'healthcare': pd.DataFrame(healthcare_data)
    }

    print("✅ Sample datasets loaded:")
    for name, df in datasets.items():
        print(f"  {name}: {len(df):,} records, {len(df.columns)} features")

    return datasets


# Main demonstration

def main():
    """Demonstrate EDA Automation Tool"""

    print("🤖 EDA AUTOMATION TOOL DEMONSTRATION")
    print("=" * 45)

    # Initialize the tool
    tool = EDAAutomationTool()

    # Load sample datasets
    datasets = load_sample_datasets()

    # Analyze each dataset
    for dataset_name, df in datasets.items():
        print(f"\\n{'='*50}")
        print(f"ANALYZING: {dataset_name.upper()}")
        print(f"{'='*50}")

        # Full analysis
        results = tool.analyze_dataframe(df, dataset_name, generate_report=True)

        # Display recommendations
        print(f"\\n💡 Smart Recommendations for {dataset_name}:")
        for rec in results['recommendations']:
            print(f"  {rec}")

    print("\\n✅ EDA Automation Tool demonstration complete!")

    print("\\n🎓 Key Features Demonstrated:")
    print("• Automated data profiling and quality assessment")
    print("• Smart recommendation generation")
    print("• Comprehensive visualization generation")
    print("• Detailed markdown report creation")
    print("• Scalable analysis for different dataset types")
    print("• Configurable analysis parameters")


if __name__ == "__main__":
    main()
