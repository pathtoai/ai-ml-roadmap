"""
Python Mini-Project: Data Analysis Dashboard
Comprehensive project demonstrating all Phase 1 concepts:
- Data Structures & Algorithms
- OOP & Design Patterns
- Advanced Python Features (decorators, generators, context managers)
- Virtual Environment Management
- Jupyter Notebooks
- Data Science Tools (NumPy, Pandas, Matplotlib, Seaborn)
"""

import json
import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from contextlib import contextmanager
import functools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# 1. CUSTOM DATA STRUCTURES AND ALGORITHMS

class CircularBuffer:
    """Circular buffer implementation for time series data"""

    def __init__(self, size: int):
        self.size = size
        self.buffer = [None] * size
        self.head = 0
        self.tail = 0
        self.count = 0

    def append(self, item):
        self.buffer[self.head] = item
        self.head = (self.head + 1) % self.size
        if self.count < self.size:
            self.count += 1
        else:
            self.tail = (self.tail + 1) % self.size

    def to_list(self) -> List:
        if self.count == 0:
            return []

        result = []
        for i in range(self.count):
            index = (self.tail + i) % self.size
            result.append(self.buffer[index])
        return result

    def __len__(self):
        return self.count


class DataProcessor:
    """Custom data processing algorithms"""

    @staticmethod
    def moving_average(data: List[float], window: int) -> List[float]:
        """Calculate moving average using custom algorithm"""
        if len(data) < window:
            return []

        result = []
        window_sum = sum(data[:window])

        for i in range(window, len(data) + 1):
            result.append(window_sum / window)
            if i < len(data):
                window_sum = window_sum - data[i - window] + data[i]

        return result

    @staticmethod
    def outlier_detection(data: List[float], threshold: float = 2.0) -> List[int]:
        """Detect outliers using IQR method"""
        if len(data) < 4:
            return []

        sorted_data = sorted(data)
        q1_idx = len(sorted_data) // 4
        q3_idx = 3 * len(sorted_data) // 4

        q1 = sorted_data[q1_idx]
        q3 = sorted_data[q3_idx]
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr

        outliers = []
        for i, value in enumerate(data):
            if value < lower_bound or value > upper_bound:
                outliers.append(i)

        return outliers


# 2. OBJECT-ORIENTED DESIGN WITH DESIGN PATTERNS

@dataclass
class DataPoint:
    """Data class for individual data points"""
    timestamp: pd.Timestamp
    value: float
    category: str
    metadata: Dict[str, Any]


class DataSource(ABC):
    """Abstract base class for data sources"""

    @abstractmethod
    def fetch_data(self, start_date: str, end_date: str) -> List[DataPoint]:
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        pass


class MockDataSource(DataSource):
    """Mock data source for demonstration"""

    def __init__(self, source_name: str = "MockSource"):
        self.source_name = source_name

    def fetch_data(self, start_date: str, end_date: str) -> List[DataPoint]:
        """Generate mock time series data"""
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        data_points = []
        current = start

        while current <= end:
            # Generate realistic-looking data with trends and noise
            days_from_start = (current - start).days
            trend = days_from_start * 0.1
            seasonal = 10 * np.sin(2 * np.pi * days_from_start / 365.25)
            noise = np.random.normal(0, 2)

            value = 100 + trend + seasonal + noise

            data_points.append(DataPoint(
                timestamp=current,
                value=max(0, value),  # Ensure non-negative
                category="metric_a",
                metadata={"quality_score": np.random.uniform(0.8, 1.0)}
            ))

            current += pd.Timedelta(days=1)

        return data_points

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "source_type": "mock",
            "description": "Generated time series data for demonstration",
            "data_range": "2023-01-01 to 2024-12-31"
        }


class DataPipeline:
    """Pipeline pattern for data processing"""

    def __init__(self):
        self.sources: List[DataSource] = []
        self.processors: List[callable] = []

    def add_source(self, source: DataSource):
        self.sources.append(source)

    def add_processor(self, processor: callable):
        self.processors.append(processor)

    def execute(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Execute the entire pipeline"""
        all_data = []

        for source in self.sources:
            raw_data = source.fetch_data(start_date, end_date)
            processed_data = raw_data

            # Apply all processors
            for processor in self.processors:
                processed_data = processor(processed_data)

            # Convert to DataFrame
            df = pd.DataFrame([
                {
                    'timestamp': dp.timestamp,
                    'value': dp.value,
                    'category': dp.category,
                    'source': source.__class__.__name__,
                    **dp.metadata
                }
                for dp in processed_data
            ])

            all_data.append(df)

        # Combine all data
        result_df = pd.concat(all_data, ignore_index=True)
        return result_df.sort_values('timestamp')


class SingletonLogger:
    """Singleton pattern for logging"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.logger = logging.getLogger("DataDashboard")
            cls._instance.logger.setLevel(logging.INFO)

            if not cls._instance.logger.handlers:
                handler = logging.StreamHandler()
                formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
                handler.setFormatter(formatter)
                cls._instance.logger.addHandler(handler)

        return cls._instance

    def info(self, message):
        self.logger.info(message)

    def error(self, message):
        self.logger.error(message)

    def warning(self, message):
        self.logger.warning(message)


# 3. ADVANCED PYTHON FEATURES

def timing_decorator(func):
    """Decorator for timing function execution"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()

        logger = SingletonLogger()
        logger.info(f"{func.__name__} took {end_time - start_time".4f"} seconds")

        return result

    return wrapper


def cache_result(func):
    """Caching decorator for expensive operations"""
    cache = {}

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Create cache key
        key = str(args) + str(sorted(kwargs.items()))

        if key not in cache:
            cache[key] = func(*args, **kwargs)

        return cache[key]

    return wrapper


def validate_dataframe(func):
    """Decorator to validate DataFrame inputs"""

    @functools.wraps(func)
    def wrapper(self, df: pd.DataFrame, *args, **kwargs):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        if df.empty:
            raise ValueError("DataFrame is empty")

        return func(self, df, *args, **kwargs)

    return wrapper


@contextmanager
def data_processing_context(operation_name: str):
    """Context manager for data processing operations"""
    logger = SingletonLogger()
    start_time = time.time()

    logger.info(f"Starting {operation_name}")

    try:
        yield
        end_time = time.time()
        logger.info(f"Completed {operation_name} in {end_time - start_time".4f"} seconds")

    except Exception as e:
        end_time = time.time()
        logger.error(f"Failed {operation_name} after {end_time - start_time".4f"} seconds: {e}")
        raise


def data_generator(n_points: int = 1000):
    """Generator for creating synthetic data points"""
    for i in range(n_points):
        # Generate realistic time series data
        trend = i * 0.01
        seasonal = 5 * np.sin(2 * np.pi * i / 365)
        noise = np.random.normal(0, 1)

        value = 100 + trend + seasonal + noise

        yield {
            'index': i,
            'value': max(0, value),
            'timestamp': pd.Timestamp.now() - pd.Timedelta(days=n_points - i)
        }


# 4. MAIN DASHBOARD CLASS

class DataAnalysisDashboard:
    """Main dashboard class demonstrating all concepts"""

    def __init__(self):
        self.data = None
        self.processed_data = None
        self.logger = SingletonLogger()
        self.pipeline = DataPipeline()

        # Set up pipeline
        self._setup_pipeline()

    def _setup_pipeline(self):
        """Set up the data processing pipeline"""

        # Add data source
        mock_source = MockDataSource("TimeSeriesSource")
        self.pipeline.add_source(mock_source)

        # Add processors
        self.pipeline.add_processor(self._clean_data)
        self.pipeline.add_processor(self._add_features)
        self.pipeline.add_processor(self._detect_anomalies)

    @timing_decorator
    @validate_dataframe
    def load_data(self, start_date: str = "2023-01-01", end_date: str = "2023-12-31") -> pd.DataFrame:
        """Load and process data through the pipeline"""

        with data_processing_context("data loading"):
            self.data = self.pipeline.execute(start_date, end_date)

            self.logger.info(f"Loaded {len(self.data)} data points")
            return self.data.copy()

    @staticmethod
    def _clean_data(data_points: List[DataPoint]) -> List[DataPoint]:
        """Clean and filter data points"""
        cleaned = []

        for point in data_points:
            # Filter out invalid values
            if point.value >= 0 and not np.isnan(point.value):
                # Add data quality checks
                if point.metadata.get('quality_score', 1.0) > 0.5:
                    cleaned.append(point)

        return cleaned

    @staticmethod
    def _add_features(data_points: List[DataPoint]) -> List[DataPoint]:
        """Add derived features to data points"""

        for point in data_points:
            # Add moving average (using custom algorithm)
            values = [p.value for p in data_points]
            point.metadata['moving_avg_7'] = np.mean(values[-7:]) if len(values) >= 7 else point.value

            # Add trend indicator
            if len(values) >= 2:
                point.metadata['trend'] = 'up' if values[-1] > values[-2] else 'down'
            else:
                point.metadata['trend'] = 'stable'

        return data_points

    @staticmethod
    def _detect_anomalies(data_points: List[DataPoint]) -> List[DataPoint]:
        """Detect anomalies in data"""

        if len(data_points) < 10:
            return data_points

        values = [p.value for p in data_points]

        # Use custom outlier detection
        outliers = DataProcessor.outlier_detection(values)

        for i, point in enumerate(data_points):
            point.metadata['is_anomaly'] = i in outliers

        return data_points

    @timing_decorator
    @validate_dataframe
    def generate_visualizations(self, df: pd.DataFrame) -> Dict[str, plt.Figure]:
        """Generate comprehensive visualizations"""

        with data_processing_context("visualization generation"):
            figures = {}

            # Set up the plotting style
            plt.style.use('seaborn-v0_8')

            # 1. Time series plot
            fig1, axes = plt.subplots(2, 2, figsize=(15, 12))

            # Main time series
            axes[0, 0].plot(df['timestamp'], df['value'], linewidth=1.5, alpha=0.8)
            axes[0, 0].set_title('Time Series Data')
            axes[0, 0].set_xlabel('Date')
            axes[0, 0].set_ylabel('Value')
            axes[0, 0].tick_params(axis='x', rotation=45)

            # Rolling statistics
            df_rolling = df.set_index('timestamp')['value'].rolling('30D').mean()
            axes[0, 1].plot(df_rolling.index, df_rolling.values, 'r-', linewidth=2)
            axes[0, 1].set_title('30-Day Rolling Average')
            axes[0, 1].tick_params(axis='x', rotation=45)

            # Distribution
            sns.histplot(df['value'], kde=True, ax=axes[1, 0])
            axes[1, 0].set_title('Value Distribution')
            axes[1, 0].axvline(df['value'].mean(), color='red', linestyle='--',
                             label=f'Mean: {df["value"].mean()".2f"}')
            axes[1, 0].legend()

            # Anomalies
            anomalies = df[df['is_anomaly'] == True] if 'is_anomaly' in df.columns else pd.DataFrame()
            if not anomalies.empty:
                axes[1, 1].scatter(anomalies['timestamp'], anomalies['value'],
                                 color='red', s=50, label='Anomalies', zorder=5)

            normal_data = df[df['is_anomaly'] != True] if 'is_anomaly' in df.columns else df
            axes[1, 1].plot(normal_data['timestamp'], normal_data['value'],
                           'b-', alpha=0.7, label='Normal Data')
            axes[1, 1].set_title('Anomaly Detection')
            axes[1, 1].legend()
            axes[1, 1].tick_params(axis='x', rotation=45)

            plt.tight_layout()
            figures['time_series'] = fig1

            # 2. Statistical summary plot
            fig2, axes = plt.subplots(2, 2, figsize=(15, 10))

            # Correlation heatmap
            numeric_cols = ['value', 'quality_score', 'moving_avg_7']
            available_cols = [col for col in numeric_cols if col in df.columns]

            if len(available_cols) > 1:
                corr_matrix = df[available_cols].corr()
                sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 0])
                axes[0, 0].set_title('Correlation Matrix')

            # Box plot by trend
            if 'trend' in df.columns:
                df['trend_numeric'] = df['trend'].map({'up': 1, 'down': -1, 'stable': 0})
                sns.boxplot(data=df, x='trend', y='value', ax=axes[0, 1])
                axes[0, 1].set_title('Value Distribution by Trend')

            # Performance over time
            if 'performance_score' in df.columns:
                sns.scatterplot(data=df, x='timestamp', y='performance_score', ax=axes[1, 0])
                axes[1, 0].set_title('Performance Score Over Time')
                axes[1, 0].tick_params(axis='x', rotation=45)

            # Summary statistics
            summary_text = f"""
            Dataset Summary:
            • Records: {len(df)}
            • Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}
            • Mean Value: {df['value'].mean()".2f"}
            • Std Value: {df['value'].std()".2f"}
            • Anomalies: {df['is_anomaly'].sum() if 'is_anomaly' in df.columns else 0}
            """

            axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes,
                           fontsize=12, verticalalignment='center',
                           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            axes[1, 1].set_title('Summary Statistics')
            axes[1, 1].set_xticks([])
            axes[1, 1].set_yticks([])

            plt.tight_layout()
            figures['statistics'] = fig2

            return figures

    @timing_decorator
    def run_predictive_model(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run a simple predictive model"""

        with data_processing_context("predictive modeling"):
            # Prepare features for prediction
            df_model = df.copy()
            df_model['day_of_year'] = df_model['timestamp'].dt.dayofyear
            df_model['month'] = df_model['timestamp'].dt.month
            df_model['trend_numeric'] = df_model.get('trend', 'stable').map({'up': 1, 'down': -1, 'stable': 0})

            # Features and target
            feature_cols = ['day_of_year', 'month', 'trend_numeric', 'moving_avg_7']
            available_features = [col for col in feature_cols if col in df_model.columns]

            if len(available_features) < 2:
                return {"error": "Insufficient features for modeling"}

            X = df_model[available_features].fillna(0)
            y = df_model['value']

            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Train model
            model = LinearRegression()
            model.fit(X_train, y_train)

            # Predictions
            y_pred = model.predict(X_test)

            # Metrics
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            return {
                "model": model,
                "mse": mse,
                "r2_score": r2,
                "coefficients": dict(zip(available_features, model.coef_)),
                "intercept": model.intercept_,
                "predictions": y_pred,
                "actual": y_test.values
            }

    @timing_decorator
    def generate_report(self) -> str:
        """Generate a comprehensive analysis report"""

        if self.data is None:
            return "No data available. Please load data first."

        report = []
        report.append("# Data Analysis Dashboard Report")
        report.append("=" * 50)
        report.append("")

        # Basic statistics
        report.append("## Dataset Overview")
        report.append(f"- **Total Records:** {len(self.data)}")
        report.append(f"- **Date Range:** {self.data['timestamp'].min()} to {self.data['timestamp'].max()}")
        report.append(f"- **Value Range:** {self.data['value'].min()".2f"} to {self.data['value'].max()".2f"}")
        report.append(f"- **Mean Value:** {self.data['value'].mean()".2f"} ± {self.data['value'].std():".2f"")
        report.append("")

        # Anomaly detection results
        if 'is_anomaly' in self.data.columns:
            anomaly_count = self.data['is_anomaly'].sum()
            anomaly_rate = anomaly_count / len(self.data) * 100
            report.append("## Anomaly Detection")
            report.append(f"- **Anomalies Detected:** {anomaly_count}")
            report.append(f"- **Anomaly Rate:** {anomaly_rate".2f"}%")
            report.append("")

        # Predictive modeling results
        model_results = self.run_predictive_model(self.data)
        if "error" not in model_results:
            report.append("## Predictive Model Results")
            report.append(f"- **Model:** Linear Regression")
            report.append(f"- **R² Score:** {model_results['r2_score']".4f"}")
            report.append(f"- **MSE:** {model_results['mse']".4f"}")
            report.append("- **Coefficients:**")
            for feature, coef in model_results['coefficients'].items():
                report.append(f"  - {feature}: {coef".4f"}")
            report.append("")

        # Recommendations
        report.append("## Recommendations")
        if 'is_anomaly' in self.data.columns and self.data['is_anomaly'].sum() > 0:
            report.append("- Investigate detected anomalies for potential issues")
        report.append("- Monitor data quality scores and trend indicators")
        report.append("- Consider expanding the dataset for better model performance")
        report.append("- Regular model retraining recommended for time series data")

        return "\n".join(report)

    def save_results(self, output_dir: str = "dashboard_output"):
        """Save all results to files"""

        import os
        os.makedirs(output_dir, exist_ok=True)

        # Save data
        if self.data is not None:
            self.data.to_csv(f"{output_dir}/processed_data.csv", index=False)

        # Save visualizations
        figures = self.generate_visualizations(self.data)
        for name, fig in figures.items():
            fig.savefig(f"{output_dir}/{name}.png", dpi=300, bbox_inches='tight')
            plt.close(fig)

        # Save report
        report = self.generate_report()
        with open(f"{output_dir}/analysis_report.md", 'w') as f:
            f.write(report)

        self.logger.info(f"Results saved to {output_dir}")


# 5. MAIN EXECUTION

def main():
    """Main function demonstrating the complete project"""

    print("🚀 Data Analysis Dashboard - Mini Project")
    print("=" * 50)

    # Initialize dashboard
    dashboard = DataAnalysisDashboard()

    # Load and process data
    print("📊 Loading and processing data...")
    data = dashboard.load_data("2023-01-01", "2023-12-31")

    print(f"✅ Processed {len(data)} data points")

    # Generate visualizations
    print("📈 Generating visualizations...")
    figures = dashboard.generate_visualizations(data)

    print(f"✅ Created {len(figures)} visualization figures")

    # Run predictive model
    print("🔮 Running predictive model...")
    model_results = dashboard.run_predictive_model(data)

    if "error" not in model_results:
        print(f"✅ Model trained with R² = {model_results['r2_score']".4f"}")
    else:
        print(f"❌ Model training failed: {model_results['error']}")

    # Generate and display report
    print("📋 Generating analysis report...")
    report = dashboard.generate_report()

    print("\n" + "=" * 50)
    print("EXECUTIVE SUMMARY")
    print("=" * 50)
    print(report[:500] + "..." if len(report) > 500 else report)

    # Save results
    print("💾 Saving results...")
    dashboard.save_results()

    print("✅ Project complete! Check 'dashboard_output' folder for all results.")


if __name__ == "__main__":
    main()
