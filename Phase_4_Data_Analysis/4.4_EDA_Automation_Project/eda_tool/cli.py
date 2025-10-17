"""
Command Line Interface for EDA Automation Tool
"""

import argparse
import sys
import pandas as pd
from pathlib import Path
from eda_automator import EDAAutomationTool, load_sample_datasets
import warnings
warnings.filterwarnings('ignore')


def main():
    """Main CLI entry point"""

    parser = argparse.ArgumentParser(
        description="🤖 EDA Automation Tool - Smart Exploratory Data Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  eda-tool analyze --file data.csv --output reports/
  eda-tool quick --file data.csv
  eda-tool sample --dataset sales
  eda-tool streamlit
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Run complete EDA analysis')
    analyze_parser.add_argument('--file', '-f', required=True, help='Input CSV file')
    analyze_parser.add_argument('--output', '-o', default='reports', help='Output directory')
    analyze_parser.add_argument('--name', '-n', help='Dataset name (default: filename)')

    # Quick command
    quick_parser = subparsers.add_parser('quick', help='Run quick analysis')
    quick_parser.add_argument('--file', '-f', required=True, help='Input CSV file')
    quick_parser.add_argument('--name', '-n', help='Dataset name')

    # Sample command
    sample_parser = subparsers.add_parser('sample', help='Analyze sample dataset')
    sample_parser.add_argument('--dataset', '-d', required=True,
                              choices=['sales', 'healthcare'],
                              help='Sample dataset to analyze')
    sample_parser.add_argument('--output', '-o', default='reports', help='Output directory')

    # Streamlit command
    streamlit_parser = subparsers.add_parser('streamlit', help='Launch Streamlit web interface')

    # Version command
    subparsers.add_parser('version', help='Show version information')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.command == 'version':
        print("🤖 EDA Automation Tool v1.0.0")
        print("Part of the AI Roadmap learning series")
        return

    elif args.command == 'streamlit':
        launch_streamlit()

    else:
        # Handle file-based commands
        try:
            if args.command == 'analyze':
                run_analysis(args.file, args.output, args.name, full_analysis=True)
            elif args.command == 'quick':
                run_analysis(args.file, 'reports', args.name, full_analysis=False)
            elif args.command == 'sample':
                run_sample_analysis(args.dataset, args.output)

        except Exception as e:
            print(f"❌ Error: {e}")
            sys.exit(1)


def run_analysis(file_path: str, output_dir: str, dataset_name: str = None, full_analysis: bool = True):
    """Run EDA analysis on a file"""

    print(f"🤖 EDA Automation Tool - {'Full' if full_analysis else 'Quick'} Analysis")
    print("=" * 60)

    # Load data
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Loaded dataset: {len(df):,} rows × {len(df.columns)} columns")
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return

    # Determine dataset name
    if not dataset_name:
        dataset_name = Path(file_path).stem

    # Initialize tool
    eda_tool = EDAAutomationTool()

    # Run analysis
    if full_analysis:
        results = eda_tool.analyze_dataframe(df, dataset_name, generate_report=True, output_dir=output_dir)
    else:
        results = eda_tool.quick_analysis(df, dataset_name)

    # Display results
    print("\n📊 Analysis Results:")
    print("-" * 20)

    # Quality metrics
    if full_analysis:
        quality = results['profile']['data_quality']
        print(f"Overall Quality Score: {quality['overall_quality_score']*100".1f"}%")
        print(f"Completeness: {quality['completeness_score']*100".1f"}%")
        print(f"Uniqueness: {quality['uniqueness_score']*100".1f"}%")
        print(f"Consistency: {quality['consistency_score']*100".1f"}%")

        # Missing data summary
        missing = results['profile']['missing_data']
        if missing['total_missing'] > 0:
            print(f"Missing Values: {missing['total_missing']:,}")
        else:
            print("Missing Values: None")

    # Recommendations
    print("\n💡 Smart Recommendations:")
    for rec in results['recommendations']:
        print(f"  • {rec}")

    # Output information
    print(f"\n📁 Output Directory: {output_dir}")
    if full_analysis and results.get('report_file'):
        print(f"📋 Report: {results['report_file']}")
    print("📊 Visualizations: Generated in output directory"

    print("
✅ Analysis complete!"    print(f"💾 Results saved to: {output_dir}/")


def run_sample_analysis(dataset_name: str, output_dir: str):
    """Run analysis on sample dataset"""

    print(f"🤖 EDA Automation Tool - Sample Dataset Analysis")
    print("=" * 55)

    # Load sample dataset
    datasets = load_sample_datasets()

    if dataset_name not in datasets:
        print(f"❌ Sample dataset '{dataset_name}' not found")
        print(f"Available datasets: {list(datasets.keys())}")
        return

    df = datasets[dataset_name]
    print(f"✅ Loaded sample dataset '{dataset_name}': {len(df):,} rows × {len(df.columns)} columns")

    # Run analysis
    eda_tool = EDAAutomationTool()
    results = eda_tool.analyze_dataframe(df, dataset_name, generate_report=True, output_dir=output_dir)

    # Display results
    print("\n📊 Analysis Results:")
    print("-" * 20)

    quality = results['profile']['data_quality']
    print(f"Overall Quality Score: {quality['overall_quality_score']*100".1f"}%")

    print("\n💡 Smart Recommendations:")
    for rec in results['recommendations']:
        print(f"  • {rec}")

    print(f"\n📁 Output Directory: {output_dir}")
    if results.get('report_file'):
        print(f"📋 Report: {results['report_file']}")
    print("📊 Visualizations: Generated in output directory"

    print("
✅ Sample analysis complete!"    print(f"💾 Results saved to: {output_dir}/")


def launch_streamlit():
    """Launch Streamlit web interface"""

    try:
        import streamlit as st
        print("🚀 Launching Streamlit web interface...")
        print("📱 Open your browser and navigate to: http://localhost:8501")
        print("🛑 Press Ctrl+C to stop the server")

        # Import and run the Streamlit app
        from streamlit_app.app import main
        main()

    except ImportError:
        print("❌ Streamlit not installed.")
        print("Install with: pip install streamlit")
        print("Or: pip install -e \".[streamlit]\"")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n🛑 Streamlit server stopped.")
    except Exception as e:
        print(f"❌ Error launching Streamlit: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
