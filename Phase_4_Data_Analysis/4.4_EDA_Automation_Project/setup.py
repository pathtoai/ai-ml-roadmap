"""
Setup configuration for EDA Automation Tool package
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="eda-automation-tool",
    version="1.0.0",
    author="AI Roadmap Team",
    author_email="ai.roadmap@example.com",
    description="Smart Exploratory Data Analysis automation tool with intelligent insights",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ai-roadmap/eda-automation-tool",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "flake8",
            "mypy",
        ],
        "streamlit": [
            "streamlit>=1.20.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "eda-tool=eda_tool.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "eda_tool": ["config/*.yaml", "templates/*.md"],
    },
    keywords=[
        "data-analysis",
        "exploratory-data-analysis",
        "eda",
        "data-science",
        "machine-learning",
        "pandas",
        "numpy",
        "visualization",
        "data-quality",
        "feature-engineering",
    ],
)
