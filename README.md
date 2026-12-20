# Diabetes Risk Analysis

This repository contains two Jupyter notebooks for exploring and modeling diabetes data, plus a Streamlit app for analyzing your own CSV or Excel files.

## 1. Download the project

You can download the repository as a ZIP from GitHub using **Code → Download ZIP**, then extract it. Or clone it from a terminal:

```bash
git clone https://github.com/0xrinful/data-mining-project.git
cd data-mining-project
```

The dataset files (`diabetes.csv`, `after_cleaning.csv`, and `after_processing.csv`) are included in the repository.

## 2. Set up Python

Python 3.10 or newer is recommended. From the project folder, create and activate a virtual environment:

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the packages used by the notebooks and web app:

```bash
python -m pip install --upgrade pip
python -m pip install jupyterlab streamlit numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib openpyxl
```

## 3. Run a Jupyter notebook

Start JupyterLab from the project folder:

```bash
jupyter lab
```

In the browser tab that opens, select `project.ipynb` or `project-alt.ipynb`, then choose **Run → Run All Cells** (or run cells one at a time from the top). Both notebooks use files in the project folder, so keep JupyterLab's working directory at the repository root.

The notebooks clean and encode the dataset, explore it, and train classification models. They save intermediate data such as `after_cleaning.csv` and `after_processing.csv` in the project folder.

## 4. Run the Streamlit web app

In a terminal opened at the project folder, with the virtual environment activated, run:

```bash
streamlit run webapp/app.py
```

Streamlit opens the app in your browser. Upload a CSV or Excel file from the sidebar to get started. To stop the app, press **Ctrl+C** in the terminal.

## Troubleshooting

- If a command such as `jupyter` or `streamlit` is not found, activate the virtual environment and confirm the packages installed successfully.
- If notebook data files cannot be found, restart JupyterLab from the repository root.
