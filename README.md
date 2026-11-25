# ⚡ TNSPARK DataFlow

A full-featured visual data mining, machine learning, and dataflow suite built on modern web standards and Python Scikit-Learn.

---

## ✨ Features & Capabilities

### 1. Interactive Node-Graph Visual Workflow Canvas
- **Intuitive Visual Canvas**: Dot-grid background, smooth pan and zoom, node dragging and positioning.
- **Dynamic Bezier Links**: Smart color-coded wires (Blue for Data tables, Orange for Model Learners, Purple for Evaluation results).
- **Socket Snapping & Validation**: Drag from output socket and connect directly to input sockets with live cursor tracking.
- **Topological Reactive Execution**: Upstream parameter modifications trigger instant downstream re-execution.
- **Save & Load Workflows**: Export and import complete workflow graphs (`.json` format).

### 2. Comprehensive Widget Palette
- **Data**:
  - `File`: Select from benchmark datasets (Iris, Titanic, Wine, California Housing, Breast Cancer, Diabetes) or **Upload custom CSV**.
  - `Data Table`: High-performance spreadsheet data grid with row numbering, pagination, and sorting.
  - `Select Columns`: Choose features ($X$) and target classes ($y$).
  - `Preprocess`: Missing value imputation (Mean, Median, Mode, Drop) and feature scaling (StandardScaler, MinMaxScaler, RobustScaler).
  - `Data Sampler`: Split data into training and validation sets.
  - `Feature Statistics`: Mean, standard deviation, quartiles, missing percentages, and column types.
- **Visualize**:
  - `Scatter Plot`: Interactive 2D scatter plots powered by Plotly with custom X/Y axes and categorical color legends.
  - `Distributions`: Feature frequency histograms.
  - `Correlation`: Pearson correlation matrix heatmap.
- **Model (Supervised Learning)**:
  - `Decision Tree`: Configurable max depth, Gini / Entropy split criterion, feature importance visualization.
  - `Random Forest`: Ensemble bagging classifier with adjustable tree count and depth.
  - `Logistic Regression`: L1/L2 penalty and regularization strength ($C$).
  - `k-Nearest Neighbors (k-NN)`: Configurable $k$ neighbors and Euclidean / Manhattan metrics.
  - `Support Vector Machine (SVM)`: RBF, Linear, and Polynomial kernels with probability estimation.
  - `Linear Regression`: Ordinary Least Squares, Ridge, and Lasso regularization.
  - `Naive Bayes`: Gaussian Naive Bayes classifier.
- **Unsupervised Learning**:
  - `PCA`: Dimensionality reduction with explained variance ratio breakdown and 2D/3D component coordinates.
  - `k-Means`: Unsupervised clustering with adjustable cluster count ($k$) and inertia metrics.
- **Evaluate**:
  - `Test & Score`: Multi-model side-by-side comparison table using **$k$-Fold Cross Validation** or Train/Test splits. Evaluates Accuracy, F1-Score, Precision, Recall, MSE, RMSE, and $R^2$.
  - `Confusion Matrix`: Interactive multi-class confusion matrix with correct/error cell color coding.
  - `Predictions`: Sample-by-sample model inference table with confidence probabilities.

### 3. Built-in Example Workflows
1. **Iris Classification & 5-Fold CV**: File $\to$ Decision Tree, Logistic Regression, Random Forest $\to$ Test & Score $\to$ Confusion Matrix.
2. **Titanic Survival Prediction**: File $\to$ Preprocess (Median Impute + Standardize) $\to$ Tree, Logistic Reg, k-NN $\to$ Test & Score.
3. **Wine PCA & k-Means Clustering**: File $\to$ Preprocess $\to$ PCA $\to$ Scatter Plot & k-Means $\to$ Clustered Table.
4. **Housing Price Regression**: File $\to$ Preprocess $\to$ Linear Regression, Ridge, Tree Regressor $\to$ Test & Score.

---

## 🚀 Quick Start

### 1. Launch the Server
In PowerShell or terminal:
```powershell
python run.py --open
```
*(Or double-click **`start.bat`**)*

### 2. Open in Browser
Navigate to:
```
http://localhost:8000
```
*(Or `http://localhost:8050` if port 8000 is occupied)*
