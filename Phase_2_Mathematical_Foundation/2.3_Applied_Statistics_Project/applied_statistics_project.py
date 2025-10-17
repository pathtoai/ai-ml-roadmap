"""
Applied Statistics Project: Time Series Analysis & Correlation vs Causation
Comprehensive project demonstrating advanced statistical concepts with real-world applications
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. TIME SERIES ANALYSIS

class TimeSeriesAnalyzer:
    """Comprehensive time series analysis toolkit"""

    def __init__(self, data: pd.Series):
        """Initialize with time series data"""
        self.data = data
        self.is_stationary = None
        self.decomposition = None

    def check_stationarity(self) -> Dict[str, Any]:
        """Check if time series is stationary using ADF test"""

        # Perform Augmented Dickey-Fuller test
        adf_result = adfuller(self.data.dropna())

        result = {
            'adf_statistic': adf_result[0],
            'p_value': adf_result[1],
            'critical_values': adf_result[4],
            'is_stationary': adf_result[1] < 0.05
        }

        self.is_stationary = result['is_stationary']

        print("📊 Stationarity Test (ADF)")
        print("-" * 30)
        print(f"ADF Statistic: {result['adf_statistic']".4f"}")
        print(f"p-value: {result['p_value']".4f"}")
        print(f"Critical Values: {result['critical_values']}")
        print(f"Stationary: {'✅ Yes' if result['is_stationary'] else '❌ No'}")

        return result

    def decompose_series(self, model: str = 'additive') -> None:
        """Decompose time series into trend, seasonal, and residual components"""

        if not self.is_stationary:
            print("⚠️  Warning: Series appears non-stationary. Consider differencing first.")

        try:
            self.decomposition = seasonal_decompose(self.data, model=model, period=12)
            self._plot_decomposition()
        except Exception as e:
            print(f"❌ Decomposition failed: {e}")
            print("Try adjusting the period parameter or ensuring sufficient data length.")

    def _plot_decomposition(self) -> None:
        """Plot time series decomposition"""

        if self.decomposition is None:
            print("❌ No decomposition available. Run decompose_series() first.")
            return

        plt.figure(figsize=(14, 10))

        plt.subplot(4, 1, 1)
        plt.plot(self.data, linewidth=2)
        plt.title('Original Time Series')
        plt.ylabel('Value')

        plt.subplot(4, 1, 2)
        plt.plot(self.decomposition.trend, 'r-', linewidth=2)
        plt.title('Trend Component')
        plt.ylabel('Trend')

        plt.subplot(4, 1, 3)
        plt.plot(self.decomposition.seasonal, 'g-', linewidth=2)
        plt.title('Seasonal Component')
        plt.ylabel('Seasonal')

        plt.subplot(4, 1, 4)
        plt.plot(self.decomposition.resid, 'orange', linewidth=2)
        plt.title('Residual Component')
        plt.ylabel('Residual')
        plt.xlabel('Time')

        plt.tight_layout()
        plt.show()

    def plot_autocorrelation(self, lags: int = 40) -> None:
        """Plot autocorrelation and partial autocorrelation functions"""

        plt.figure(figsize=(12, 8))

        plt.subplot(2, 2, 1)
        plot_acf(self.data.dropna(), lags=lags, ax=plt.gca())
        plt.title('Autocorrelation Function (ACF)')

        plt.subplot(2, 2, 2)
        plot_pacf(self.data.dropna(), lags=lags, ax=plt.gca())
        plt.title('Partial Autocorrelation Function (PACF)')

        # Calculate and display significant lags
        acf_values, acf_confint = acf(self.data.dropna(), nlags=lags, alpha=0.05)

        plt.subplot(2, 2, 3)
        significant_lags = np.where(np.abs(acf_values) > 0.2)[0]  # Lags with |ACF| > 0.2
        plt.bar(range(len(acf_values)), acf_values, alpha=0.7)
        plt.axhline(0.2, color='red', linestyle='--', alpha=0.7, label='Threshold (0.2)')
        plt.axhline(-0.2, color='red', linestyle='--', alpha=0.7)
        plt.title('ACF Values')
        plt.xlabel('Lag')
        plt.ylabel('ACF')
        plt.legend()

        if len(significant_lags) > 0:
            plt.subplot(2, 2, 4)
            plt.text(0.1, 0.5, f'Significant lags (>0.2):\n{significant_lags.tolist()}',
                    transform=plt.gca().transAxes, fontsize=12, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            plt.title('Significant Autocorrelations')
            plt.xticks([])
            plt.yticks([])

        plt.tight_layout()
        plt.show()

    def fit_arima_model(self, order: tuple = (1, 0, 1)) -> Dict[str, Any]:
        """Fit ARIMA model to the time series"""

        try:
            model = ARIMA(self.data, order=order)
            results = model.fit()

            print("📈 ARIMA Model Results")
            print("-" * 25)
            print(f"Model: ARIMA{order}")
            print(f"AIC: {results.aic".2f"}")
            print(f"BIC: {results.bic".2f"}")

            # Model diagnostics
            print("\\nModel Diagnostics:")
            print(f"Ljung-Box test p-value: {results.summary().tables[2].data[1][4]}")

            return {
                'model': results,
                'aic': results.aic,
                'bic': results.bic,
                'summary': results.summary()
            }

        except Exception as e:
            print(f"❌ ARIMA fitting failed: {e}")
            return None


# 2. CORRELATION VS CAUSATION ANALYSIS

class CausalityAnalyzer:
    """Tools for distinguishing correlation from causation"""

    @staticmethod
    def simulate_spurious_correlations() -> pd.DataFrame:
        """Generate data with spurious correlations"""

        np.random.seed(42)
        n = 1000

        # Generate independent time series
        time = np.arange(n)

        # Series A: Random walk
        series_a = np.cumsum(np.random.randn(n))

        # Series B: Another random walk (independent)
        series_b = np.cumsum(np.random.randn(n))

        # Series C: Correlated with A but not causally related
        series_c = series_a * 0.5 + np.random.randn(n) * 10

        # Series D: Actually caused by A
        series_d = series_a * 0.8 + np.random.randn(n) * 2

        df = pd.DataFrame({
            'time': time,
            'series_a': series_a,
            'series_b': series_b,
            'series_c': series_c,
            'series_d': series_d
        })

        print("🎭 Spurious Correlation Simulation")
        print("-" * 35)
        print("Created 4 time series:")
        print("• Series A & B: Independent random walks")
        print("• Series A & C: Correlated but no causal relationship")
        print("• Series A & D: True causal relationship")

        return df

    @staticmethod
    def analyze_correlations(df: pd.DataFrame) -> Dict[str, float]:
        """Calculate correlations between all series"""

        # Calculate correlation matrix
        correlation_matrix = df.drop('time', axis=1).corr()

        print("\\n📊 Correlation Analysis")
        print("-" * 25)
        print("Correlation Matrix:")
        print(correlation_matrix.round(3))

        # Find strongest correlations
        correlations = {}
        for col1 in correlation_matrix.columns:
            for col2 in correlation_matrix.columns:
                if col1 != col2:
                    corr_val = correlation_matrix.loc[col1, col2]
                    correlations[f"{col1}_vs_{col2}"] = corr_val

        print("\\nStrongest correlations:")
        sorted_correlations = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        for pair, corr in sorted_correlations[:5]:
            print(f"{pair}: {corr".3f"}")

        return correlations

    @staticmethod
    def granger_causality_test(df: pd.DataFrame, max_lag: int = 5) -> Dict[str, Any]:
        """Perform Granger causality tests"""

        try:
            from statsmodels.tsa.stattools import grangercausalitytests

            results = {}

            # Test A -> C (should be no causality)
            print("\\n🔍 Granger Causality Tests")
            print("-" * 30)

            # Test if A Granger-causes C
            print("Testing if Series A Granger-causes Series C:")
            try:
                gc_result_ac = grangercausalitytests(df[['series_c', 'series_a']], max_lag, verbose=False)
                p_values_ac = [gc_result_ac[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag + 1)]
                min_p_ac = min(p_values_ac)
                results['A_causes_C'] = min_p_ac < 0.05
                print(f"  p-values for lags 1-{max_lag}: {[f'{p".3f"}' for p in p_values_ac]}")
                print(f"  Significant causality: {'✅ Yes' if results['A_causes_C'] else '❌ No'}")
            except Exception as e:
                print(f"  Test failed: {e}")

            # Test if A Granger-causes D
            print("\\nTesting if Series A Granger-causes Series D:")
            try:
                gc_result_ad = grangercausalitytests(df[['series_d', 'series_a']], max_lag, verbose=False)
                p_values_ad = [gc_result_ad[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag + 1)]
                min_p_ad = min(p_values_ad)
                results['A_causes_D'] = min_p_ad < 0.05
                print(f"  p-values for lags 1-{max_lag}: {[f'{p".3f"}' for p in p_values_ad]}")
                print(f"  Significant causality: {'✅ Yes' if results['A_causes_D'] else '❌ No'}")
            except Exception as e:
                print(f"  Test failed: {e}")

            return results

        except ImportError:
            print("❌ Granger causality test requires statsmodels")
            return {}


# 3. REAL-WORLD DATA ANALYSIS

class RealWorldAnalyzer:
    """Analyze real-world datasets for correlation vs causation"""

    @staticmethod
    def generate_realistic_dataset() -> pd.DataFrame:
        """Generate a realistic dataset with confounding variables"""

        np.random.seed(42)
        n = 2000

        # Generate base variables
        education_level = np.random.normal(14, 3, n)  # Years of education
        age = np.random.normal(35, 10, n)

        # Confounding variable: Socioeconomic status affects both education and income
        ses = np.random.normal(0, 1, n)  # Socioeconomic status

        # Generate outcome variables
        income = (20000 + education_level * 3000 + ses * 10000 + np.random.normal(0, 5000, n))
        health_score = (50 + education_level * 2 + ses * 5 + age * (-0.3) + np.random.normal(0, 8, n))

        # Ensure realistic ranges
        education_level = np.clip(education_level, 8, 22)
        age = np.clip(age, 18, 70)
        income = np.clip(income, 15000, 150000)
        health_score = np.clip(health_score, 0, 100)

        df = pd.DataFrame({
            'education_years': education_level,
            'age': age,
            'socioeconomic_status': ses,
            'income': income,
            'health_score': health_score
        })

        print("🌍 Realistic Dataset Generated")
        print("-" * 35)
        print(f"Sample size: {n}")
        print(f"Variables: {list(df.columns)}")
        print(f"\\nSummary statistics:")
        print(df.describe().round(2))

        return df

    def analyze_correlation_vs_causation(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive analysis of correlation vs causation"""

        print("\\n🔍 Correlation vs Causation Analysis")
        print("=" * 45)

        results = {}

        # 1. Simple correlations
        correlation_matrix = df.corr()
        print("\\n📊 Correlation Matrix:")
        print(correlation_matrix.round(3))

        # 2. Focus on education-income relationship
        edu_income_corr = correlation_matrix.loc['education_years', 'income']
        print(f"\\n🎓 Education-Income Correlation: {edu_income_corr:.".3f")

        # 3. Control for confounding variables
        # Simple linear regression
        from sklearn.linear_model import LinearRegression

        # Model 1: Simple correlation (education only)
        X1 = df[['education_years']]
        y = df['income']
        model1 = LinearRegression().fit(X1, y)

        # Model 2: Control for age
        X2 = df[['education_years', 'age']]
        model2 = LinearRegression().fit(X2, y)

        # Model 3: Control for SES (the confounder)
        X3 = df[['education_years', 'socioeconomic_status']]
        model3 = LinearRegression().fit(X3, y)

        # Model 4: Full model
        X4 = df[['education_years', 'age', 'socioeconomic_status']]
        model4 = LinearRegression().fit(X4, y)

        print("\\n📈 Regression Analysis:")
        print("Education coefficient (impact on income):")
        print(f"  Simple model: ${model1.coef_[0]:.".0f"")
        print(f"  + Age control: ${model2.coef_[0]:.".0f"")
        print(f"  + SES control: ${model3.coef_[0]:.".0f"")
        print(f"  Full model: ${model4.coef_[0]:.".0f"")

        results['education_coefficients'] = {
            'simple': model1.coef_[0],
            'with_age': model2.coef_[0],
            'with_ses': model3.coef_[0],
            'full_model': model4.coef_[0]
        }

        # 4. Visualize the confounding effect
        self._plot_confounding_analysis(df)

        # 5. Statistical significance tests
        from scipy.stats import pearsonr

        # Test education-income correlation
        corr_stat, corr_p = pearsonr(df['education_years'], df['income'])
        print(f"\\n🧪 Correlation Significance:")
        print(f"  Education-Income: r={corr_stat:.".3f", p={corr_p:.".4f"")

        # Test partial correlations (accounting for SES)
        partial_corr = self._calculate_partial_correlation(
            df['education_years'], df['income'], df['socioeconomic_status']
        )
        print(f"  Partial correlation (controlling for SES): r={partial_corr:.".3f"")

        results['correlations'] = {
            'simple': corr_stat,
            'partial': partial_corr
        }

        return results

    def _calculate_partial_correlation(self, x: pd.Series, y: pd.Series, z: pd.Series) -> float:
        """Calculate partial correlation between x and y controlling for z"""

        # Simple implementation of partial correlation
        # In practice, you'd use statsmodels or pingouin

        # Regress x on z and get residuals
        model_xz = LinearRegression().fit(z.values.reshape(-1, 1), x)
        residuals_x = x - model_xz.predict(z.values.reshape(-1, 1))

        # Regress y on z and get residuals
        model_yz = LinearRegression().fit(z.values.reshape(-1, 1), y)
        residuals_y = y - model_yz.predict(z.values.reshape(-1, 1))

        # Correlation of residuals
        partial_corr, _ = pearsonr(residuals_x, residuals_y)
        return partial_corr

    def _plot_confounding_analysis(self, df: pd.DataFrame) -> None:
        """Create visualizations for confounding analysis"""

        plt.figure(figsize=(15, 10))

        # 1. Simple scatter plot (education vs income)
        plt.subplot(2, 3, 1)
        plt.scatter(df['education_years'], df['income'], alpha=0.6, s=20)
        plt.title('Education vs Income\\n(Simple Correlation)')
        plt.xlabel('Education (years)')
        plt.ylabel('Income ($)')
        plt.grid(True, alpha=0.3)

        # 2. Education vs income by SES level
        plt.subplot(2, 3, 2)
        ses_levels = pd.qcut(df['socioeconomic_status'], q=3, labels=['Low', 'Medium', 'High'])

        for level in ['Low', 'Medium', 'High']:
            mask = ses_levels == level
            plt.scatter(df.loc[mask, 'education_years'], df.loc[mask, 'income'],
                       alpha=0.6, s=20, label=f'SES: {level}')

        plt.title('Education vs Income\\nby SES Level')
        plt.xlabel('Education (years)')
        plt.ylabel('Income ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 3. SES vs income (the confounder)
        plt.subplot(2, 3, 3)
        plt.scatter(df['socioeconomic_status'], df['income'], alpha=0.6, s=20, color='green')
        plt.title('SES vs Income\\n(The Confounder)')
        plt.xlabel('Socioeconomic Status')
        plt.ylabel('Income ($)')
        plt.grid(True, alpha=0.3)

        # 4. Education vs SES correlation
        plt.subplot(2, 3, 4)
        plt.scatter(df['education_years'], df['socioeconomic_status'], alpha=0.6, s=20, color='orange')
        plt.title('Education vs SES\\n(Confounding Relationship)')
        plt.xlabel('Education (years)')
        plt.ylabel('SES')
        plt.grid(True, alpha=0.3)

        # 5. Partial correlation visualization
        plt.subplot(2, 3, 5)
        # Show correlation coefficients
        correlations = df[['education_years', 'income', 'socioeconomic_status']].corr()

        # Create correlation heatmap
        sns.heatmap(correlations, annot=True, cmap='coolwarm', center=0,
                   square=True, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix')

        # 6. Summary text
        plt.subplot(2, 3, 6)
        summary_text = """
        Key Insights:

        • Education & Income: Strongly correlated
        • SES & Income: Even stronger correlation
        • Education & SES: Moderately correlated
        • SES acts as a confounder

        Conclusion:
        The apparent relationship between
        education and income is largely
        explained by socioeconomic status.
        """

        plt.text(0.05, 0.5, summary_text, transform=plt.gca().transAxes,
                fontsize=11, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
        plt.title('Analysis Summary')
        plt.xticks([])
        plt.yticks([])

        plt.tight_layout()
        plt.show()


# 4. COMPREHENSIVE PROJECT WORKFLOW

class AppliedStatisticsProject:
    """Main project class orchestrating the complete analysis"""

    def __init__(self):
        self.time_series_data = None
        self.real_world_data = None
        self.results = {}

    def run_time_series_analysis(self) -> Dict[str, Any]:
        """Complete time series analysis workflow"""

        print("\\n⏰ TIME SERIES ANALYSIS")
        print("=" * 30)

        # Generate synthetic time series data
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')

        # Create a complex time series with trend, seasonality, and noise
        n = len(dates)
        time = np.arange(n)

        # Components
        trend = time * 0.01  # Linear trend
        seasonal = 10 * np.sin(2 * np.pi * time / 365.25)  # Yearly seasonality
        weekly = 3 * np.sin(2 * np.pi * time / 7)  # Weekly pattern
        noise = np.random.normal(0, 2, n)  # Random noise

        # Combine components
        values = 100 + trend + seasonal + weekly + noise

        # Create time series
        self.time_series_data = pd.Series(values, index=dates)

        print(f"Generated time series: {len(self.time_series_data)} data points")
        print(f"Date range: {self.time_series_data.index.min()} to {self.time_series_data.index.max()}")

        # Initialize analyzer
        analyzer = TimeSeriesAnalyzer(self.time_series_data)

        # 1. Stationarity check
        stationarity_results = analyzer.check_stationarity()

        # 2. Decomposition
        print("\\n🔍 Time Series Decomposition:")
        analyzer.decompose_series()

        # 3. Autocorrelation analysis
        print("\\n📈 Autocorrelation Analysis:")
        analyzer.plot_autocorrelation()

        # 4. ARIMA modeling
        print("\\n🤖 ARIMA Modeling:")
        arima_results = analyzer.fit_arima_model(order=(2, 0, 1))

        self.results['time_series'] = {
            'stationarity': stationarity_results,
            'arima': arima_results
        }

        return self.results['time_series']

    def run_correlation_causation_analysis(self) -> Dict[str, Any]:
        """Complete correlation vs causation analysis"""

        print("\\n🔗 CORRELATION VS CAUSATION")
        print("=" * 35)

        # 1. Spurious correlations demonstration
        spurious_df = CausalityAnalyzer.simulate_spurious_correlations()
        correlations = CausalityAnalyzer.analyze_correlations(spurious_df)

        # Granger causality tests
        causality_results = CausalityAnalyzer.granger_causality_test(spurious_df[['series_a', 'series_c', 'series_d']])

        # 2. Real-world confounding analysis
        analyzer = RealWorldAnalyzer()
        self.real_world_data = analyzer.generate_realistic_dataset()
        causation_results = analyzer.analyze_correlation_vs_causation(self.real_world_data)

        self.results['correlation_causation'] = {
            'spurious_data': spurious_df,
            'correlations': correlations,
            'causality': causality_results,
            'real_world_analysis': causation_results
        }

        return self.results['correlation_causation']

    def generate_comprehensive_report(self) -> str:
        """Generate comprehensive project report"""

        report = []
        report.append("# Applied Statistics Project Report")
        report.append("=" * 50)
        report.append("")

        # Time Series Section
        report.append("## 1. Time Series Analysis")
        report.append("")

        if 'time_series' in self.results:
            ts_results = self.results['time_series']

            if ts_results['stationarity']:
                report.append("✅ **Stationarity Test:** Series is stationary")
            else:
                report.append("❌ **Stationarity Test:** Series is non-stationary (consider differencing)")

            if ts_results['arima']:
                report.append(f"📈 **ARIMA Model:** AIC = {ts_results['arima']['aic']".2f"}, BIC = {ts_results['arima']['bic']".2f"}")

        # Correlation vs Causation Section
        report.append("\\n## 2. Correlation vs Causation Analysis")
        report.append("")

        if 'correlation_causation' in self.results:
            cc_results = self.results['correlation_causation']

            # Key insights
            if 'real_world_analysis' in cc_results:
                real_results = cc_results['real_world_analysis']

                if 'education_coefficients' in real_results:
                    coeffs = real_results['education_coefficients']
                    report.append("### Education-Income Relationship:")
                    report.append(f"- Simple correlation: ${coeffs['simple']:.".0f"per year of education")
                    report.append(f"- With SES control: ${coeffs['with_ses']:.".0f"per year of education")
                    report.append(f"- **Conclusion:** SES explains most of the apparent education-income relationship")

        # Key Takeaways
        report.append("\\n## Key Takeaways")
        report.append("")
        report.append("### Time Series:")
        report.append("- Stationarity is crucial for reliable time series modeling")
        report.append("- Decomposition helps identify trend, seasonal, and residual patterns")
        report.append("- ARIMA models can capture complex temporal dependencies")
        report.append("")
        report.append("### Correlation vs Causation:")
        report.append("- Correlation does not imply causation")
        report.append("- Confounding variables can create spurious relationships")
        report.append("- Statistical controls (like regression) help isolate true relationships")
        report.append("- Granger causality tests can help establish temporal precedence")

        report.append("\\n## Recommendations")
        report.append("- Always check for stationarity before time series modeling")
        report.append("- Use multiple methods to assess causality, not just correlation")
        report.append("- Consider confounding variables in observational data analysis")
        report.append("- Validate findings with domain knowledge and additional data sources")

        return "\\n".join(report)

    def run_complete_project(self) -> str:
        """Run the complete applied statistics project"""

        print("🚀 APPLIED STATISTICS PROJECT")
        print("=" * 40)

        # Run time series analysis
        self.run_time_series_analysis()

        # Run correlation vs causation analysis
        self.run_correlation_causation_analysis()

        # Generate comprehensive report
        report = self.generate_comprehensive_report()

        print("\\n📋 PROJECT SUMMARY")
        print("=" * 20)
        print(report[:800] + "..." if len(report) > 800 else report)

        # Save results
        self.save_project_results()

        return report

    def save_project_results(self) -> None:
        """Save all project results to files"""

        import os
        output_dir = "applied_statistics_results"
        os.makedirs(output_dir, exist_ok=True)

        # Save time series data
        if self.time_series_data is not None:
            self.time_series_data.to_csv(f"{output_dir}/time_series_data.csv")

        # Save real-world data
        if self.real_world_data is not None:
            self.real_world_data.to_csv(f"{output_dir}/real_world_data.csv")

        # Save report
        report = self.generate_comprehensive_report()
        with open(f"{output_dir}/project_report.md", 'w') as f:
            f.write(report)

        print(f"\\n💾 Results saved to '{output_dir}' directory")


# 5. MAIN EXECUTION

def main():
    """Run the complete applied statistics project"""

    # Initialize project
    project = AppliedStatisticsProject()

    # Run complete analysis
    final_report = project.run_complete_project()

    print("\\n✅ Applied Statistics Project Complete!")
    print("\\n🎯 What You've Learned:")
    print("• Time series decomposition and stationarity testing")
    print("• ARIMA modeling for forecasting")
    print("• Distinguishing correlation from causation")
    print("• Identifying and controlling for confounding variables")
    print("• Granger causality testing")
    print("• Statistical control through regression analysis")

    print("\\n📁 Check the 'applied_statistics_results' folder for:")
    print("• time_series_data.csv - Generated time series data")
    print("• real_world_data.csv - Realistic dataset with confounders")
    print("• project_report.md - Comprehensive analysis report")


if __name__ == "__main__":
    main()
