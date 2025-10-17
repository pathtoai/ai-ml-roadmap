"""
EDA Automation Tool Package
"""

from .eda_automator import (
    EDAAutomationTool,
    AnalysisConfig,
    DataProfiler,
    SmartAnalyzer,
    VisualizationGenerator,
    EDAReportGenerator,
    load_sample_datasets
)

__version__ = "1.0.0"
__author__ = "AI Roadmap Team"

__all__ = [
    "EDAAutomationTool",
    "AnalysisConfig",
    "DataProfiler",
    "SmartAnalyzer",
    "VisualizationGenerator",
    "EDAReportGenerator",
    "load_sample_datasets"
]
