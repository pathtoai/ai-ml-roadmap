# Jupyter Notebooks for Data Science & AI - Phase 1.5

## 🎯 Learning Objectives

This section introduces you to **Jupyter Notebooks** - an essential tool for interactive data analysis, experimentation, and reproducible research in data science and AI.

### What You'll Learn:
- **Jupyter Basics**: Master cells, magic commands, and notebook navigation
- **Interactive Visualizations**: Create dynamic plots with matplotlib, seaborn, and widgets
- **Data Analysis Workflows**: Build complete data exploration pipelines
- **Reproducible Research**: Structure notebooks for sharing and publication
- **Export Options**: Convert notebooks to HTML, PDF, slides, and scripts

## 📋 Prerequisites

- Python 3.9+
- Basic Python knowledge (covered in sections 1.1-1.4)

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Navigate to this directory
cd Phase_1_Programming_Foundation/1.5_Jupyter_Notebooks/

# Run the setup script
./setup_jupyter.sh
```

This will:
- ✅ Install Jupyter Lab and all dependencies
- ✅ Set up the data science environment
- ✅ Launch Jupyter Lab automatically

### Option 2: Manual Installation

```bash
# Install Jupyter and core packages
pip install jupyter jupyterlab

# Install data science dependencies
pip install -r requirements.txt

# Launch Jupyter Lab
jupyter lab
```

## 📖 Notebook Contents

### 1. Jupyter Basics
- Understanding cells (code vs markdown)
- Keyboard shortcuts for efficient navigation
- Variable persistence between cells
- Markdown formatting and LaTeX equations

### 2. Magic Commands
- Line magic (`%time`, `%whos`, `%pwd`)
- Cell magic (`%%time`, `%%writefile`)
- Loading external files with `%load`
- System commands with `!`

### 3. Interactive Visualizations
- Static plots with matplotlib
- Statistical visualizations with seaborn
- Interactive widgets for dynamic exploration
- Customizable plotting parameters

### 4. Data Analysis Example
- Complete workflow with synthetic dataset
- Statistical analysis and correlation studies
- Multiple visualization types (histograms, scatter plots, box plots)
- Group analysis and statistical summaries

### 5. Export Options
- Converting to HTML, PDF, and slides
- Extracting Python scripts from notebooks
- Sharing and publishing notebooks

## 🎮 Interactive Features

The demo notebook includes interactive elements:
- **Sine Wave Explorer**: Adjust frequency, amplitude, and phase in real-time
- **Data Filtering**: Explore different data subsets dynamically
- **Parameter Tuning**: See how parameters affect visualizations instantly

## 🔧 Useful Extensions

After setup, consider installing these Jupyter Lab extensions:

```bash
# Git integration
jupyter labextension install @jupyterlab/git

# Code formatting
jupyter labextension install @jupyterlab/code-formatter

# Table of contents
jupyter labextension install @jupyterlab/toc

# Plotly integration for interactive plots
jupyter labextension install jupyterlab-plotly
```

## 🎯 Key Takeaways

1. **Interactivity**: Jupyter enables rapid experimentation and visualization
2. **Reproducibility**: Notebooks capture both code and results
3. **Collaboration**: Easy to share and publish research
4. **Integration**: Works seamlessly with Python's data science ecosystem

## 📚 Next Steps

After completing this section, you'll be ready to:
- Create your own data analysis notebooks
- Build interactive dashboards
- Share findings with stakeholders
- Move to Phase 2: Mathematical Foundations

## 🆘 Troubleshooting

**Common Issues:**

1. **Widget not displaying**: Install `ipywidgets` and enable with `jupyter nbextension enable --py widgetsnbextension`

2. **Plot not showing**: Make sure `%matplotlib inline` is set in the notebook

3. **Package not found**: Ensure you're in the correct virtual environment

4. **Jupyter not launching**: Try `jupyter lab --no-browser` and open manually

## 📞 Support

If you encounter issues:
1. Check the [Jupyter documentation](https://jupyter.readthedocs.io/)
2. Review the [troubleshooting guide](https://jupyterlab.readthedocs.io/en/stable/user/troubleshooting.html)
3. Ask questions in the project repository

---

**Happy Learning!** 🎓

*This notebook demonstrates why Jupyter is the preferred tool for data scientists worldwide - combining code, visualizations, and narrative in one interactive document.*
