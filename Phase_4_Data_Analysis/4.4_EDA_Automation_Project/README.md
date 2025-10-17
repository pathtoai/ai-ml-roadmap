# 🤖 EDA Automation Tool

A comprehensive Python package for automated exploratory data analysis with intelligent insights and recommendations.

## 🚀 Features

### 🔍 Smart Data Profiling
- **Comprehensive Analysis**: Automated profiling of datasets with detailed statistics
- **Data Quality Assessment**: Completeness, uniqueness, and consistency scoring
- **Missing Data Analysis**: Pattern detection and imputation recommendations
- **Outlier Detection**: Multiple methods (IQR, Z-score, Isolation Forest)

### 📊 Advanced Visualizations
- **Automated Plotting**: Distribution plots, correlation heatmaps, missing data visualizations
- **Interactive Reports**: HTML reports with embedded visualizations
- **Customizable Themes**: Multiple plotting styles and configurations

### 💡 Intelligent Recommendations
- **Smart Insights**: Context-aware recommendations based on data patterns
- **Feature Engineering Suggestions**: Automated suggestions for data transformations
- **Quality Improvement Tips**: Actionable advice for data cleaning and preprocessing

### 🛠️ Easy Integration
- **Python Package**: Easy installation and import
- **Streamlit UI**: Interactive web interface for non-technical users
- **CLI Tool**: Command-line interface for automated workflows

## 📦 Installation

### From PyPI (Recommended)
```bash
pip install eda-automation-tool
```

### From Source
```bash
git clone https://github.com/ai-roadmap/eda-automation-tool.git
cd eda-automation-tool
pip install -e .
```

### With Streamlit UI
```bash
pip install -e ".[streamlit]"
```

## 🚀 Quick Start

### Basic Usage

```python
from eda_tool import EDAAutomationTool
import pandas as pd

# Load your data
df = pd.read_csv('your_dataset.csv')

# Initialize the tool
eda_tool = EDAAutomationTool()

# Run complete analysis
results = eda_tool.analyze_dataframe(df, dataset_name="my_dataset")

# View recommendations
print("Smart Recommendations:")
for rec in results['recommendations']:
    print(f"  • {rec}")

# Generate report
report_file = results['report_file']
print(f"Report saved to: {report_file}")
```

### Command Line Usage

```bash
# Analyze a CSV file
eda-tool analyze --file data.csv --output reports/

# Quick analysis
eda-tool quick --file data.csv

# Generate visualizations only
eda-tool visualize --file data.csv --output plots/
```

### Streamlit Web Interface

```bash
# Launch interactive web app
streamlit run streamlit_app/app.py

# Or with the installed package
eda-tool streamlit
```

## 📊 Sample Datasets

The package includes sample datasets for testing and demonstration:

```python
from eda_tool import load_sample_datasets

# Load sample datasets
datasets = load_sample_datasets()
df = datasets['sales']  # or 'healthcare'
```

## 🔧 Configuration

Customize analysis behavior with configuration options:

```python
from eda_tool import AnalysisConfig

config = AnalysisConfig(
    missing_threshold=0.3,      # Columns with >30% missing data
    correlation_threshold=0.8,  # High correlation threshold
    outlier_method='isolation_forest',
    feature_importance_top_k=20
)

eda_tool = EDAAutomationTool(config)
```

## 📈 Output Examples

### Console Output
```
🔍 Profiling dataset: sales_data
----------------------------------------
✅ Profiling complete for sales_data

💡 Smart Recommendations for sales_data:
  🟢 Good data quality. Ready for analysis.
  📊 8 features show non-normal distributions.
  ⏰ 2 datetime columns - extract time features.
  🔗 3 highly correlated feature pairs found.
```

### Generated Visualizations
- `dataset_overview.png` - Overall data quality and statistics
- `missing_data.png` - Missing data patterns and percentages
- `distributions.png` - Feature distribution plots
- `correlation_heatmap.png` - Feature correlation matrix
- `outlier_analysis.png` - Outlier detection results

### HTML Report
Comprehensive markdown report with:
- Dataset overview and statistics
- Data quality assessment
- Missing data analysis
- Feature analysis insights
- Smart recommendations
- Embedded visualizations

## 🏗️ Architecture

```
eda_tool/
├── eda_automator.py       # Core analysis engine
├── config/                # Configuration files
├── templates/             # Report templates
└── utils/                 # Helper utilities

streamlit_app/
└── app.py                 # Web interface

tests/
├── test_*.py              # Unit tests
└── integration/           # Integration tests
```

## 🧪 Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=eda_tool tests/

# Run specific test
pytest tests/test_eda_automator.py
```

## 📚 Advanced Usage

### Custom Analysis Pipeline

```python
from eda_tool import DataProfiler, SmartAnalyzer, VisualizationGenerator

# Custom workflow
profiler = DataProfiler()
analyzer = SmartAnalyzer(profiler)
visualizer = VisualizationGenerator()

# Profile data
profile = profiler.profile_dataset(df, "custom_dataset")

# Generate insights
recommendations = analyzer.generate_recommendations(profile)

# Create custom visualizations
visualizer.generate_profile_report(profile, "custom_reports")
```

### Integration with ML Pipelines

```python
# Use in ML preprocessing
results = eda_tool.analyze_dataframe(df)

# Get data quality insights before modeling
if results['profile']['data_quality']['overall_quality_score'] > 0.8:
    print("Data quality is good for modeling")
    # Proceed with ML pipeline
else:
    print("Data quality issues detected")
    # Implement data cleaning based on recommendations
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built as part of the AI Roadmap learning series
- Inspired by modern data science best practices
- Thanks to the open-source community for amazing tools and libraries

## 📞 Support

- **Documentation**: [Read the Docs](https://eda-automation-tool.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/ai-roadmap/eda-automation-tool/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ai-roadmap/eda-automation-tool/discussions)

---

**Happy Analyzing! 🎯**
