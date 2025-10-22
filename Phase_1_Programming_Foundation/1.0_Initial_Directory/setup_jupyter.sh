#!/bin/bash

# Jupyter Notebooks Setup Script for AI/ML Roadmap - Phase 1.5
# This script sets up the Jupyter environment for the notebook demonstrations

echo "🚀 Setting up Jupyter Notebooks for AI/ML Roadmap - Phase 1.5"
echo "=========================================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.9+ first."
    exit 1
fi

echo "✅ Python found: $(python3 --version)"

# Install pip if not available
if ! command -v pip3 &> /dev/null; then
    echo "Installing pip..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | python3
fi

echo "✅ Installing Jupyter and dependencies..."

# Install core Jupyter
pip3 install jupyter jupyterlab

# Install data science packages
pip3 install numpy pandas matplotlib seaborn ipywidgets plotly scikit-learn statsmodels

# Install additional useful packages for notebooks
pip3 install jupyterlab-git jupyterlab-code-formatter

echo ""
echo "🎉 Setup complete! Starting Jupyter Lab..."
echo ""

# Start Jupyter Lab
jupyter lab
