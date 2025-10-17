"""
Data Science Tools: NumPy, Pandas, Matplotlib, Seaborn
Comprehensive examples demonstrating essential data science libraries
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. NUMPY EXAMPLES

class NumPyDemonstrator:
    """Comprehensive NumPy examples"""

    @staticmethod
    def array_operations():
        """Basic array creation and operations"""
        print("=== NumPy Array Operations ===")

        # Array creation
        arr1d = np.array([1, 2, 3, 4, 5])
        arr2d = np.array([[1, 2, 3], [4, 5, 6]])
        zeros = np.zeros((3, 4))
        ones = np.ones((2, 3))
        random_arr = np.random.rand(3, 3)

        print(f"1D Array: {arr1d}")
        print(f"2D Array shape: {arr2d.shape}")
        print(f"Zeros array:\\n{zeros}")
        print(f"Random array:\\n{random_arr}")

        # Array operations
        arr = np.array([1, 2, 3, 4, 5])
        print(f"\\nArray + 10: {arr + 10}")
        print(f"Array * 2: {arr * 2}")
        print(f"Array squared: {arr ** 2}")
        print(f"Array sum: {arr.sum()}")
        print(f"Array mean: {arr.mean()}")

    @staticmethod
    def linear_algebra():
        """Linear algebra operations"""
        print("\\n=== NumPy Linear Algebra ===")

        # Matrix operations
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8]])

        print(f"Matrix A:\\n{A}")
        print(f"Matrix B:\\n{B}")
        print(f"A + B:\\n{A + B}")
        print(f"A * B (element-wise):\\n{A * B}")
        print(f"A @ B (matrix multiplication):\\n{A @ B}")

        # Matrix properties
        print(f"Determinant of A: {np.linalg.det(A)}")
        print(f"Inverse of A:\\n{np.linalg.inv(A)}")
        print(f"Eigenvalues of A: {np.linalg.eigvals(A)}")

    @staticmethod
    def statistical_operations():
        """Statistical computations"""
        print("\\n=== NumPy Statistics ===")

        data = np.random.normal(50, 15, 1000)  # Normal distribution

        print(f"Data shape: {data.shape}")
        print(f"Mean: {data.mean()".2f"}")
        print(f"Median: {np.median(data)".2f"}")
        print(f"Std deviation: {data.std()".2f"}")
        print(f"25th percentile: {np.percentile(data, 25)".2f"}")
        print(f"75th percentile: {np.percentile(data, 75)".2f"}")

        # Histogramming
        hist, bins = np.histogram(data, bins=20)
        print(f"Histogram bins: {len(hist)}")
        print(f"Bin edges: {bins[:5]}...{bins[-5:]}")

    @staticmethod
    def advanced_indexing():
        """Advanced indexing techniques"""
        print("\\n=== NumPy Advanced Indexing ===")

        arr = np.array([[1, 2, 3, 4, 5],
                       [6, 7, 8, 9, 10],
                       [11, 12, 13, 14, 15]])

        print(f"Original array:\\n{arr}")

        # Boolean indexing
        mask = arr > 8
        print(f"Elements > 8: {arr[mask]}")

        # Fancy indexing
        rows = [0, 2]
        cols = [1, 3, 4]
        print(f"Selected elements: {arr[rows][:, cols]}")

        # Conditional selection
        even_numbers = arr[arr % 2 == 0]
        print(f"Even numbers: {even_numbers}")


# 2. PANDAS EXAMPLES

class PandasDemonstrator:
    """Comprehensive Pandas examples"""

    @staticmethod
    def data_manipulation():
        """DataFrame creation and manipulation"""
        print("\\n=== Pandas Data Manipulation ===")

        # Create DataFrame
        data = {
            'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
            'Age': [25, 30, 35, 28, 32],
            'City': ['NYC', 'LA', 'Chicago', 'Boston', 'Miami'],
            'Salary': [50000, 60000, 70000, 55000, 65000],
            'Department': ['IT', 'HR', 'Finance', 'IT', 'Marketing']
        }

        df = pd.DataFrame(data)
        print("Original DataFrame:")
        print(df)

        # Basic operations
        print(f"\\nShape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Info:\\n{df.info()}")

        # Selecting data
        print(f"\\nFirst 3 rows:\\n{df.head(3)}")
        print(f"Names column:\\n{df['Name']}")
        print(f"Alice's age: {df[df['Name'] == 'Alice']['Age'].iloc[0]}")

        # Adding columns
        df['Bonus'] = df['Salary'] * 0.1
        df['Total_Compensation'] = df['Salary'] + df['Bonus']

        print(f"\\nDataFrame with new columns:\\n{df}")

    @staticmethod
    def group_operations():
        """GroupBy operations"""
        print("\\n=== Pandas Group Operations ===")

        # Create sample data
        np.random.seed(42)
        data = {
            'Department': np.random.choice(['IT', 'HR', 'Finance', 'Marketing'], 100),
            'Salary': np.random.normal(60000, 15000, 100),
            'Experience': np.random.normal(5, 3, 100),
            'Performance_Score': np.random.normal(3.5, 0.8, 100)
        }

        df = pd.DataFrame(data)

        # Group by department
        dept_stats = df.groupby('Department').agg({
            'Salary': ['mean', 'std', 'count'],
            'Experience': 'mean',
            'Performance_Score': 'mean'
        }).round(2)

        print("Department Statistics:")
        print(dept_stats)

        # Multiple grouping
        df['Salary_Category'] = pd.cut(df['Salary'],
                                     bins=[0, 40000, 60000, 80000, float('inf')],
                                     labels=['Low', 'Medium', 'High', 'Very High'])

        cross_tab = pd.crosstab(df['Department'], df['Salary_Category'])
        print(f"\\nSalary distribution by department:\\n{cross_tab}")

    @staticmethod
    def data_cleaning():
        """Data cleaning techniques"""
        print("\\n=== Pandas Data Cleaning ===")

        # Create messy data
        messy_data = {
            'Name': ['Alice', 'Bob', None, 'Diana', 'Eve', ''],
            'Age': [25, 30, 35, None, 32, 28],
            'City': ['NYC', 'LA', 'Chicago', 'Boston', 'Miami', 'NYC'],
            'Salary': ['$50,000', '$60,000', '70000', '$55,000', '65000', '$70,000']
        }

        df = pd.DataFrame(messy_data)
        print("Original messy data:")
        print(df)

        # Handle missing values
        df['Name'] = df['Name'].fillna('Unknown')
        df['Age'] = df['Age'].fillna(df['Age'].mean())

        # Clean salary column
        df['Salary'] = df['Salary'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)

        # Remove empty strings
        df = df[df['Name'] != '']

        print("\\nCleaned data:")
        print(df)

    @staticmethod
    def time_series_operations():
        """Time series data handling"""
        print("\\n=== Pandas Time Series ===")

        # Create time series data
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        values = np.cumsum(np.random.randn(100)) + 100

        ts_df = pd.DataFrame({
            'Date': dates,
            'Value': values,
            'Category': np.random.choice(['A', 'B', 'C'], 100)
        })

        ts_df = ts_df.set_index('Date')
        print("Time series DataFrame:")
        print(ts_df.head())

        # Time-based operations
        print(f"\\nMean value per month:\\n{ts_df.resample('M')['Value'].mean()}")
        print(f"Rolling mean (window=7):\\n{ts_df['Value'].rolling(window=7).mean().head()}")

        # Date filtering
        start_date = '2023-02-01'
        end_date = '2023-03-01'
        filtered = ts_df[start_date:end_date]
        print(f"\\nData from {start_date} to {end_date}: {len(filtered)} records")


# 3. MATPLOTLIB EXAMPLES

class MatplotlibDemonstrator:
    """Comprehensive Matplotlib examples"""

    @staticmethod
    def basic_plotting():
        """Basic plotting functions"""
        print("\\n=== Matplotlib Basic Plotting ===")

        # Line plot
        x = np.linspace(0, 10, 100)
        y1 = np.sin(x)
        y2 = np.cos(x)

        plt.figure(figsize=(12, 8))

        plt.subplot(2, 2, 1)
        plt.plot(x, y1, 'b-', linewidth=2, label='sin(x)')
        plt.plot(x, y2, 'r--', linewidth=2, label='cos(x)')
        plt.title('Trigonometric Functions')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.grid(True)

        # Scatter plot
        plt.subplot(2, 2, 2)
        x_scatter = np.random.randn(100)
        y_scatter = 2 * x_scatter + np.random.randn(100) * 0.5
        plt.scatter(x_scatter, y_scatter, alpha=0.7, c=y_scatter, cmap='viridis')
        plt.title('Scatter Plot with Color Mapping')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.colorbar()

        # Histogram
        plt.subplot(2, 2, 3)
        data = np.random.normal(0, 1, 1000)
        plt.hist(data, bins=30, alpha=0.7, density=True)
        plt.title('Normal Distribution Histogram')
        plt.xlabel('Value')
        plt.ylabel('Density')

        # Bar plot
        plt.subplot(2, 2, 4)
        categories = ['A', 'B', 'C', 'D', 'E']
        values = [23, 45, 56, 78, 32]
        plt.bar(categories, values, color=['red', 'blue', 'green', 'orange', 'purple'])
        plt.title('Category Values')
        plt.xlabel('Category')
        plt.ylabel('Value')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def advanced_plotting():
        """Advanced plotting features"""
        print("\\n=== Matplotlib Advanced Plotting ===")

        # 3D plotting
        fig = plt.figure(figsize=(12, 8))

        # 3D surface plot
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        X = np.linspace(-5, 5, 50)
        Y = np.linspace(-5, 5, 50)
        X, Y = np.meshgrid(X, Y)
        Z = np.sin(np.sqrt(X**2 + Y**2))
        surf = ax1.plot_surface(X, Y, Z, cmap='viridis')
        ax1.set_title('3D Surface Plot')
        plt.colorbar(surf)

        # Contour plot
        ax2 = fig.add_subplot(2, 2, 2)
        cp = ax2.contour(X, Y, Z, levels=20, cmap='coolwarm')
        ax2.set_title('Contour Plot')
        plt.colorbar(cp)

        # Box plot
        ax3 = fig.add_subplot(2, 2, 3)
        data = [np.random.normal(0, std, 100) for std in range(1, 4)]
        bp = ax3.boxplot(data, patch_artist=True)
        ax3.set_title('Box Plot')
        ax3.set_xlabel('Distribution')
        ax3.set_ylabel('Value')

        # Heatmap
        ax4 = fig.add_subplot(2, 2, 4)
        data_2d = np.random.rand(10, 10)
        im = ax4.imshow(data_2d, cmap='hot')
        ax4.set_title('Heatmap')
        plt.colorbar(im)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def customization():
        """Plot customization techniques"""
        print("\\n=== Matplotlib Customization ===")

        # Custom styling
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Custom colors and styles
        x = np.linspace(0, 2*np.pi, 100)

        axes[0, 0].plot(x, np.sin(x), color='#FF6B6B', linewidth=3, linestyle='-', marker='o', markersize=4)
        axes[0, 0].set_title('Custom Line Style', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('x', fontsize=12)
        axes[0, 0].set_ylabel('sin(x)', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)

        # Multiple lines with legend
        for i, amplitude in enumerate([1, 0.8, 0.6]):
            axes[0, 1].plot(x, amplitude * np.sin(x + i*np.pi/4),
                           label=f'Amplitude {amplitude}',
                           linewidth=2, alpha=0.8)

        axes[0, 1].set_title('Multiple Lines with Legend')
        axes[0, 1].legend(frameon=True, fancybox=True, shadow=True)
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('y')

        # Histogram with KDE
        data = np.random.normal(0, 1, 1000)
        axes[1, 0].hist(data, bins=30, alpha=0.7, density=True, label='Histogram')
        sns.kdeplot(data, ax=axes[1, 0], color='red', linewidth=2, label='KDE')
        axes[1, 0].set_title('Histogram with KDE')
        axes[1, 0].legend()

        # Pie chart
        sizes = [30, 25, 20, 15, 10]
        labels = ['Category A', 'Category B', 'Category C', 'Category D', 'Category E']
        colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
        axes[1, 1].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Pie Chart')

        plt.tight_layout()
        plt.show()


# 4. SEABORN EXAMPLES

class SeabornDemonstrator:
    """Comprehensive Seaborn examples"""

    @staticmethod
    def statistical_plots():
        """Statistical plotting with Seaborn"""
        print("\\n=== Seaborn Statistical Plots ===")

        # Create sample dataset
        np.random.seed(42)
        n = 300
        data = pd.DataFrame({
            'x': np.random.normal(0, 1, n),
            'y': np.random.normal(0, 1, n),
            'category': np.random.choice(['A', 'B', 'C'], n),
            'hue_var': np.random.choice(['Type 1', 'Type 2'], n)
        })

        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Scatter plot with regression
        sns.scatterplot(data=data, x='x', y='y', hue='category', ax=axes[0, 0])
        sns.regplot(data=data, x='x', y='y', scatter=False, ax=axes[0, 0], color='black')
        axes[0, 0].set_title('Scatter Plot with Regression')

        # Box plot
        sns.boxplot(data=data, x='category', y='x', ax=axes[0, 1])
        axes[0, 1].set_title('Box Plot by Category')

        # Violin plot
        sns.violinplot(data=data, x='category', y='x', hue='hue_var', ax=axes[1, 0])
        axes[1, 0].set_title('Violin Plot')

        # Pair plot (smaller dataset for performance)
        subset = data.sample(50)
        sns.scatterplot(data=subset, x='x', y='y', hue='category', ax=axes[1, 1])
        axes[1, 1].set_title('Pair-wise Relationships')

        plt.tight_layout()
        plt.show()

    @staticmethod
    def distribution_plots():
        """Distribution analysis plots"""
        print("\\n=== Seaborn Distribution Plots ===")

        # Generate different distributions
        np.random.seed(42)
        data = {
            'Normal': np.random.normal(0, 1, 1000),
            'Uniform': np.random.uniform(-2, 2, 1000),
            'Exponential': np.random.exponential(1, 1000),
            'Bimodal': np.concatenate([
                np.random.normal(-2, 0.5, 500),
                np.random.normal(2, 0.5, 500)
            ])
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for i, (dist_name, values) in enumerate(data.items()):
            ax = axes[i // 2, i % 2]

            # Histogram with KDE
            sns.histplot(values, kde=True, ax=ax, alpha=0.7)
            ax.set_title(f'{dist_name} Distribution')
            ax.set_xlabel('Value')
            ax.set_ylabel('Density')

            # Add statistical annotations
            ax.axvline(np.mean(values), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(values):.2f}')
            ax.axvline(np.median(values), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(values):.2f}')
            ax.legend()

        plt.tight_layout()
        plt.show()

    @staticmethod
    def correlation_analysis():
        """Correlation and relationship analysis"""
        print("\\n=== Seaborn Correlation Analysis ===")

        # Create correlated dataset
        np.random.seed(42)
        n = 200
        data = pd.DataFrame({
            'Variable_A': np.random.normal(50, 10, n),
            'Variable_B': np.random.normal(30, 5, n),
            'Variable_C': np.random.normal(100, 20, n),
        })

        # Add correlated variables
        data['A_correlated'] = data['Variable_A'] * 0.8 + np.random.normal(0, 5, n)
        data['B_correlated'] = data['Variable_B'] * -0.6 + np.random.normal(0, 3, n)

        # Correlation heatmap
        plt.figure(figsize=(10, 8))
        correlation_matrix = data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Heatmap', fontsize=16)
        plt.tight_layout()
        plt.show()

        # Pair plot for detailed relationships
        plt.figure(figsize=(12, 10))
        subset = data[['Variable_A', 'Variable_B', 'A_correlated', 'B_correlated']]
        sns.pairplot(subset, diag_kind='kde', plot_kws={'alpha': 0.6})
        plt.suptitle('Pair-wise Relationships', y=1.02, fontsize=16)
        plt.show()


# 5. INTEGRATED ANALYSIS EXAMPLE

def comprehensive_data_analysis():
    """Complete data analysis workflow"""
    print("\\n=== Comprehensive Data Analysis Workflow ===")

    # Generate synthetic dataset
    np.random.seed(42)
    n = 1000

    data = {
        'age': np.random.normal(35, 10, n),
        'income': np.random.normal(60000, 20000, n),
        'education_years': np.random.normal(14, 3, n),
        'experience_years': np.random.normal(8, 5, n),
        'department': np.random.choice(['Engineering', 'Marketing', 'Sales', 'HR'], n),
        'performance_score': np.random.normal(3.5, 0.8, n),
        'satisfaction': np.random.normal(7.2, 1.5, n)
    }

    df = pd.DataFrame(data)

    # Ensure realistic ranges
    df['age'] = df['age'].clip(18, 70)
    df['income'] = df['income'].clip(20000, 150000)
    df['education_years'] = df['education_years'].clip(8, 25)
    df['experience_years'] = df['experience_years'].clip(0, 40)
    df['performance_score'] = df['performance_score'].clip(1, 5)
    df['satisfaction'] = df['satisfaction'].clip(1, 10)

    print("Dataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Statistical summary
    print("\\nStatistical Summary:")
    print(df.describe())

    # Correlation analysis
    numeric_cols = ['age', 'income', 'education_years', 'experience_years', 'performance_score', 'satisfaction']
    correlation = df[numeric_cols].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, square=True)
    plt.title('Correlation Matrix', fontsize=16)
    plt.tight_layout()
    plt.show()

    # Distribution analysis
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))

    for i, col in enumerate(numeric_cols):
        ax = axes[i // 2, i % 2]
        sns.histplot(df[col], kde=True, ax=ax)
        ax.set_title(f'{col.replace("_", " ").title()} Distribution')
        ax.axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.1f}')
        ax.legend()

    plt.tight_layout()
    plt.show()

    # Department analysis
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=df, x='department', y='income', palette='Set3')
    plt.title('Income Distribution by Department', fontsize=16)
    plt.xticks(rotation=45)
    plt.show()

    # Scatter plot matrix (sample)
    sample_df = df.sample(200)
    plt.figure(figsize=(12, 10))
    sns.scatterplot(data=sample_df, x='education_years', y='income',
                   hue='department', size='performance_score', sizes=(20, 200), alpha=0.7)
    plt.title('Education vs Income (by Department)', fontsize=16)
    plt.show()

    return df


# Example usage
if __name__ == "__main__":
    # NumPy demonstrations
    NumPyDemonstrator.array_operations()
    NumPyDemonstrator.linear_algebra()
    NumPyDemonstrator.statistical_operations()
    NumPyDemonstrator.advanced_indexing()

    # Pandas demonstrations
    PandasDemonstrator.data_manipulation()
    PandasDemonstrator.group_operations()
    PandasDemonstrator.data_cleaning()
    PandasDemonstrator.time_series_operations()

    # Matplotlib demonstrations
    MatplotlibDemonstrator.basic_plotting()
    MatplotlibDemonstrator.advanced_plotting()
    MatplotlibDemonstrator.customization()

    # Seaborn demonstrations
    SeabornDemonstrator.statistical_plots()
    SeabornDemonstrator.distribution_plots()
    SeabornDemonstrator.correlation_analysis()

    # Comprehensive analysis
    df = comprehensive_data_analysis()

    print("\\n✅ Data Science Tools demonstration complete!")
    print(f"Generated dataset with {df.shape[0]} rows and {df.shape[1]} columns")
