"""
Streamlit UI for EDA Automation Tool
Interactive web interface for exploratory data analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from eda_automator import EDAAutomationTool, AnalysisConfig, load_sample_datasets
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="🤖 EDA Automation Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize the EDA tool
@st.cache_resource
def get_eda_tool():
    return EDAAutomationTool()

def main():
    """Main Streamlit application"""

    st.markdown('<div class="main-header">🤖 EDA Automation Tool</div>', unsafe_allow_html=True)
    st.markdown("### Smart Exploratory Data Analysis with Automated Insights")

    # Sidebar configuration
    st.sidebar.title("⚙️ Configuration")

    # Analysis configuration
    config = AnalysisConfig()

    config.missing_threshold = st.sidebar.slider(
        "Missing Data Threshold", 0.0, 1.0, 0.5, 0.1
    )

    config.correlation_threshold = st.sidebar.slider(
        "Correlation Threshold", 0.0, 1.0, 0.7, 0.1
    )

    config.outlier_method = st.sidebar.selectbox(
        "Outlier Detection Method",
        ["isolation_forest", "iqr", "zscore"]
    )

    # Initialize tool with config
    eda_tool = get_eda_tool()

    # Main content area
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Upload", "🔍 Analysis", "📈 Visualizations", "💡 Insights"])

    with tab1:
        st.header("📊 Data Upload & Preview")

        # Data upload options
        upload_option = st.radio(
            "Choose data source:",
            ["Upload CSV File", "Use Sample Dataset", "Paste Data"]
        )

        df = None

        if upload_option == "Upload CSV File":
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

            if uploaded_file is not None:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ File uploaded successfully: {uploaded_file.name}")

        elif upload_option == "Use Sample Dataset":
            sample_datasets = load_sample_datasets()
            selected_dataset = st.selectbox(
                "Select sample dataset:",
                list(sample_datasets.keys())
            )

            if selected_dataset:
                df = sample_datasets[selected_dataset]
                st.success(f"✅ Loaded sample dataset: {selected_dataset}")

        elif upload_option == "Paste Data":
            pasted_data = st.text_area(
                "Paste your CSV data here:",
                height=200,
                help="Paste CSV data with headers in the first row"
            )

            if pasted_data:
                try:
                    df = pd.read_csv(io.StringIO(pasted_data))
                    st.success("✅ Data parsed successfully!")
                except Exception as e:
                    st.error(f"❌ Error parsing data: {e}")

        # Data preview
        if df is not None:
            st.subheader("📋 Data Preview")

            # Basic info
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Rows", f"{len(df):,}")
            with col2:
                st.metric("Columns", len(df.columns))
            with col3:
                st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
            with col4:
                st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")

            # Data sample
            st.dataframe(df.head(100), use_container_width=True)

            # Column info
            st.subheader("📊 Column Information")

            col_info = []
            for col in df.columns:
                dtype = str(df[col].dtype)
                unique = df[col].nunique()
                missing = df[col].isnull().sum()
                missing_pct = (missing / len(df)) * 100

                col_info.append({
                    'Column': col,
                    'Data Type': dtype,
                    'Unique Values': unique,
                    'Missing Values': missing,
                    'Missing %': f"{missing_pct:.1f}%"
                })

            col_df = pd.DataFrame(col_info)
            st.dataframe(col_df, use_container_width=True)

            # Store dataframe for other tabs
            st.session_state['dataframe'] = df
            st.session_state['dataset_name'] = f"uploaded_{len(df)}"

    with tab2:
        st.header("🔍 Automated Analysis")

        if 'dataframe' not in st.session_state:
            st.warning("⚠️ Please upload data in the Data Upload tab first.")
            return

        df = st.session_state['dataframe']
        dataset_name = st.session_state.get('dataset_name', 'dataset')

        if st.button("🚀 Run Complete Analysis", type="primary"):
            with st.spinner("Analyzing data... This may take a moment."):
                results = eda_tool.analyze_dataframe(df, dataset_name, generate_report=True)

                # Store results
                st.session_state['analysis_results'] = results

                st.success("✅ Analysis complete!")

        # Display results if available
        if 'analysis_results' in st.session_state:
            results = st.session_state['analysis_results']

            # Quality metrics
            st.subheader("📊 Data Quality Metrics")

            quality = results['profile']['data_quality']

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Overall Quality",
                    f"{quality['overall_quality_score']*100:.1f}%",
                    help="Overall data quality score"
                )
            with col2:
                st.metric(
                    "Completeness",
                    f"{quality['completeness_score']*100:.1f}%",
                    help="Percentage of non-missing values"
                )
            with col3:
                st.metric(
                    "Uniqueness",
                    f"{quality['uniqueness_score']*100:.1f}%",
                    help="Percentage of unique rows"
                )
            with col4:
                st.metric(
                    "Consistency",
                    f"{quality['consistency_score']*100:.1f}%",
                    help="Data consistency score"
                )

            # Missing data analysis
            st.subheader("❓ Missing Data Analysis")

            missing = results['profile']['missing_data']
            total_missing = missing['total_missing']

            if total_missing > 0:
                st.warning(f"⚠️ Found {total_missing:,} missing values ({total_missing/len(df)/len(df.columns)*100:.1f}% of data)")

                # Missing data by column
                missing_df = pd.DataFrame([
                    {'Column': col, 'Missing Count': count, 'Missing %': pct}
                    for col, count in missing['missing_by_column'].items()
                    for col, pct in [missing['missing_percentage_by_column'].items()]
                    if col == col
                ])

                if not missing_df.empty:
                    st.dataframe(missing_df, use_container_width=True)
            else:
                st.success("✅ No missing data detected!")

            # Outlier analysis
            st.subheader("🚨 Outlier Analysis")

            outliers = results['profile']['outliers']

            if outliers:
                outlier_summary = []
                for col, analysis in outliers.items():
                    outlier_summary.append({
                        'Column': col,
                        'IQR Outliers': analysis['iqr_outliers_count'],
                        'IQR %': f"{analysis['iqr_outliers_percentage']:.1f}%",
                        'Z-Score Outliers': analysis['zscore_outliers_count'],
                        'Z-Score %': f"{analysis['zscore_outliers_percentage']:.1f}%"
                    })

                outlier_df = pd.DataFrame(outlier_summary)
                st.dataframe(outlier_df, use_container_width=True)
            else:
                st.info("ℹ️ No outlier analysis available.")

    with tab3:
        st.header("📈 Data Visualizations")

        if 'analysis_results' in st.session_state:
            st.info("📊 Visualizations are generated and saved to the reports/ directory.")

            # Show placeholder for visualizations
            st.subheader("📋 Available Visualizations")

            viz_files = [
                "dataset_overview.png",
                "missing_data.png",
                "distributions.png",
                "correlation_heatmap.png",
                "outlier_analysis.png"
            ]

            cols = st.columns(2)

            for i, viz_file in enumerate(viz_files):
                with cols[i % 2]:
                    st.markdown(f"**{viz_file.replace('_', ' ').title()}**")
                    st.info(f"📁 Generated: {viz_file}")

                    # Placeholder for actual image display
                    st.markdown("*Visualization image would be displayed here*")

        else:
            st.warning("⚠️ Please run analysis first to generate visualizations.")

    with tab4:
        st.header("💡 Smart Insights & Recommendations")

        if 'analysis_results' in st.session_state:
            results = st.session_state['analysis_results']

            # Smart recommendations
            st.subheader("🎯 Smart Recommendations")

            recommendations = results['recommendations']

            if recommendations:
                for rec in recommendations:
                    # Parse recommendation type
                    if "🔴" in rec:
                        st.error(rec)
                    elif "🟡" in rec:
                        st.warning(rec)
                    elif "🟢" in rec:
                        st.success(rec)
                    elif "📝" in rec or "⚠️" in rec or "🔗" in rec or "📊" in rec:
                        st.info(rec)
                    else:
                        st.markdown(f"• {rec}")
            else:
                st.info("ℹ️ No specific recommendations generated.")

            # Feature analysis insights
            st.subheader("🔍 Feature Analysis Insights")

            profile = results['profile']
            feature_analysis = profile['feature_analysis']

            # Summary statistics
            numeric_features = sum(1 for info in feature_analysis.values() if pd.api.types.is_numeric_dtype(list(feature_analysis.keys())[0]))
            categorical_features = len(feature_analysis) - numeric_features

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Numeric Features", numeric_features)
            with col2:
                st.metric("Categorical Features", categorical_features)
            with col3:
                high_corr = len(profile['correlations']['high_correlations'])
                st.metric("High Correlations", high_corr)

            # Correlation insights
            if profile['correlations']['high_correlations']:
                st.subheader("🔗 Highly Correlated Features")

                corr_data = []
                for corr_info in profile['correlations']['high_correlations'][:10]:  # Top 10
                    corr_data.append({
                        'Feature 1': corr_info['feature1'],
                        'Feature 2': corr_info['feature2'],
                        'Correlation': f"{corr_info['correlation']:.3f}"
                    })

                corr_df = pd.DataFrame(corr_data)
                st.dataframe(corr_df, use_container_width=True)

        else:
            st.warning("⚠️ Please run analysis first to see insights.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>🤖 EDA Automation Tool | Built with Streamlit & Python</p>
        <p>Generate comprehensive data analysis reports with smart insights and recommendations</p>
    </div>
    """, unsafe_allow_html=True)


def create_sample_dashboard():
    """Create a sample dashboard for demonstration"""

    st.markdown("## 📊 Sample Dashboard")

    # Sample data for demo
    sample_data = {
        'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May'],
        'Sales': [1000, 1200, 900, 1500, 1300],
        'Customers': [150, 180, 120, 200, 170],
        'Revenue': [15000, 18000, 13500, 22500, 19500]
    }

    df = pd.DataFrame(sample_data)

    # Create sample visualizations
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Sales trend
    axes[0].plot(df['Month'], df['Sales'], marker='o')
    axes[0].set_title('Monthly Sales')
    axes[0].set_ylabel('Sales ($)')

    # Customer growth
    axes[1].bar(df['Month'], df['Customers'])
    axes[1].set_title('Monthly Customers')
    axes[1].set_ylabel('Customers')

    # Revenue distribution
    axes[2].pie(df['Revenue'], labels=df['Month'], autopct='%1.1f%%')
    axes[2].set_title('Revenue Distribution')

    st.pyplot(fig)

    # Sample metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Sales", f"${df['Sales'].sum():,}")
    with col2:
        st.metric("Total Customers", f"{df['Customers'].sum():,}")
    with col3:
        st.metric("Total Revenue", f"${df['Revenue'].sum():,}")
    with col4:
        st.metric("Avg Monthly Sales", f"${df['Sales'].mean():.0f}")


if __name__ == "__main__":
    main()
