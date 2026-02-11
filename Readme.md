
# Machine Learning Examples & Tutorials

Overview
- Collection of self-contained machine learning notebooks, small demo apps, and datasets covering classical ML, hyperparameter tuning, ensemble methods, clustering, NLP, and basic deep learning.
- Each folder is a focused lesson with notebooks, datasets, and a `requirements.txt` where applicable.

Repository structure (top-level)
- `1_Basic` — Intro notebooks and datasets (e.g., `1_Basic/heart.ipynb`, `1_Basic/heart.csv`)
- `2_Linear regression`
- `3_Logistic regression`
- `4_KNN`
- `5_Naive Bayes`
- `6_Decision Tree`
- `7_SVM`
- `8_SupervisedLearning_finalproject` — small app: `8_SupervisedLearning_finalproject/app.py`
- `9_Cross Validation`
- `10_HyperParameterTuning - Grid Search CV`
- `11_HyperParameterTuning - Random Search CV`
- `12_EnsembleLearning - Stacking`
- `13_EnsembleLearning - Bagging`
- `14_EnsembleLearning - Boosting`
- `15_K means Clustering`
- `16_DBSCAN`
- `17_PCA`
- `18_NLP` — includes `app.py` and text datasets (`18_NLP/app.py`)
- `19_Deep Learning - 1`
- `20_CNN DL - 2`
- `21_RNN DL - 3`
- `22_LSTM and GRU` — includes `app.py` and `lstm_model.h5`

Quick start (Windows)
- Install Python 3.8+.
- Create and activate a virtual environment:
  - `python -m venv venv`
  - `venv\Scripts\activate`
- Install dependencies for a folder (example):
  - `pip install -r 1_Basic/requirements.txt`
- Run Jupyter:
  - `pip install jupyterlab` (if needed)
  - `jupyter lab` or `jupyter notebook`
- Open the notebook you want to run (e.g., `1_Basic/heart.ipynb`).

Notes on requirements
- Each lesson folder usually contains its own `requirements.txt`. Install per-folder to avoid dependency conflicts.
- To run everything in a single environment, you can merge the per-folder `requirements.txt` files into one consolidated file (optional).

Running demos
- Small demo apps: run `python <folder>/app.py` (for example `python 18_NLP/app.py`). Check the folder `requirements.txt` first.

Recommended workflow
- Start with `1_Basic` to get familiar, then progress to tuning, ensembles, clustering, and deep learning folders.
- Inspect CSV datasets included in many folders before running notebooks.

Contributing
- Add a new folder with a short README, dataset(s), notebooks, and a `requirements.txt`.
- Keep notebooks runnable and include explanatory comments for key steps.


