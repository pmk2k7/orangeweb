import os
import json
import math
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split, cross_validate
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix
)

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")

def sanitize_json(val: Any) -> Any:
    """Recursively clean floats (NaN, inf) and numpy types for JSON serialization."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    if isinstance(val, np.ndarray):
        return [sanitize_json(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [sanitize_json(x) for x in val]
    if isinstance(val, dict):
        return {str(k): sanitize_json(v) for k, v in val.items()}
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if isinstance(val, (str, int, float, bool)):
        return val
    return str(val)

def df_to_payload(df: pd.DataFrame, max_rows: int = 1000) -> Dict[str, Any]:
    """Convert pandas DataFrame to clean JSON payload with metadata."""
    sub_df = df.head(max_rows)
    columns_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        is_num = bool(pd.api.types.is_numeric_dtype(df[col]))
        n_unique = int(df[col].nunique())
        n_missing = int(df[col].isna().sum())
        columns_info.append({
            "name": col,
            "type": "numeric" if is_num else "categorical",
            "dtype": dtype,
            "unique": n_unique,
            "missing": n_missing
        })
    
    # Clean records
    raw_records = sub_df.to_dict(orient="records")
    clean_records = sanitize_json(raw_records)
    
    return {
        "columns": [c["name"] for c in columns_info],
        "columns_info": columns_info,
        "rows": clean_records,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "shape": [int(len(df)), int(len(df.columns))]
    }

def get_xy_from_df(df: pd.DataFrame, target_col: Optional[str] = None):
    """Separate features and target, automatically one-hot encoding or imputing categoricals."""
    if target_col and target_col in df.columns:
        y = df[target_col].copy()
        X = df.drop(columns=[target_col]).copy()
    else:
        # Check for typical target column names
        candidates = ["target", "class", "survived", "price", "label"]
        found = None
        for cand in candidates:
            if cand in df.columns:
                found = cand
                break
        target_col = found if found else df.columns[-1]
        y = df[target_col].copy()
        X = df.drop(columns=[target_col]).copy()
        
    is_classification = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10
    
    # Prepare X: convert categoricals to dummy variables
    X_num = pd.get_dummies(X, drop_first=True)
    # Simple median imputation for X
    X_imputed = X_num.fillna(X_num.median(numeric_only=True)).fillna(0)
    
    # Prepare y
    if is_classification:
        y_clean = y.astype(str)
    else:
        y_clean = pd.to_numeric(y, errors='coerce').fillna(y.mean())
        
    return X_imputed, y_clean, is_classification, target_col

class NodeExecutor:
    """Executes single nodes based on node type and incoming signals."""

    @staticmethod
    def execute_file(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        dataset_name = params.get("dataset", "iris")
        file_path = os.path.join(DATASETS_DIR, f"{dataset_name}.csv")
        
        if not os.path.exists(file_path):
            # Check if user provided direct path or fallback to iris
            file_path = os.path.join(DATASETS_DIR, "iris.csv")
            
        df = pd.read_csv(file_path)
        payload = df_to_payload(df)
        
        # Determine recommended target
        target_rec = "target" if "target" in df.columns else ("survived" if "survived" in df.columns else ("price" if "price" in df.columns else df.columns[-1]))
        
        return {
            "outputs": {
                "data": df
            },
            "ui_data": {
                "dataset_name": dataset_name,
                "recommended_target": target_rec,
                **payload
            },
            "status": "success",
            "message": f"Loaded {dataset_name} ({len(df)} rows, {len(df.columns)} columns)"
        }

    @staticmethod
    def execute_data_table(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        payload = df_to_payload(df, max_rows=1000)
        return {
            "outputs": {
                "data": df
            },
            "ui_data": payload,
            "status": "success",
            "message": f"{len(df)} rows displayed"
        }

    @staticmethod
    def execute_select_columns(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        features = params.get("features", [])
        target = params.get("target")
        
        if not features and not target:
            # Default: use all
            cols = list(df.columns)
            features = cols[:-1]
            target = cols[-1]
            
        selected_cols = []
        if features:
            for f in features:
                if f in df.columns and f not in selected_cols:
                    selected_cols.append(f)
        if target and target in df.columns and target not in selected_cols:
            selected_cols.append(target)
            
        if not selected_cols:
            res_df = df.copy()
        else:
            res_df = df[selected_cols].copy()
            
        payload = df_to_payload(res_df)
        return {
            "outputs": {
                "data": res_df
            },
            "ui_data": {
                **payload,
                "selected_features": features,
                "selected_target": target
            },
            "status": "success",
            "message": f"Selected {len(features)} features, Target: {target or 'None'}"
        }

    @staticmethod
    def execute_preprocess(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        impute_strategy = params.get("impute", "mean") # "none", "mean", "median", "most_frequent", "drop"
        scale_method = params.get("scale", "standard") # "none", "standard", "minmax", "robust"
        
        res = df.copy()
        
        # 1. Imputation
        if impute_strategy == "drop":
            res = res.dropna()
        elif impute_strategy in ["mean", "median", "most_frequent"]:
            num_cols = res.select_dtypes(include=[np.number]).columns
            cat_cols = res.select_dtypes(exclude=[np.number]).columns
            
            if len(num_cols) > 0:
                imp = SimpleImputer(strategy=impute_strategy if impute_strategy != "most_frequent" else "most_frequent")
                res[num_cols] = imp.fit_transform(res[num_cols])
            if len(cat_cols) > 0:
                imp_cat = SimpleImputer(strategy="most_frequent")
                res[cat_cols] = imp_cat.fit_transform(res[cat_cols])
                
        # 2. Scaling
        num_cols = res.select_dtypes(include=[np.number]).columns
        if scale_method != "none" and len(num_cols) > 0:
            if scale_method == "standard":
                scaler = StandardScaler()
            elif scale_method == "minmax":
                scaler = MinMaxScaler()
            elif scale_method == "robust":
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()
            res[num_cols] = scaler.fit_transform(res[num_cols])
            
        payload = df_to_payload(res)
        return {
            "outputs": {
                "data": res
            },
            "ui_data": {
                **payload,
                "impute": impute_strategy,
                "scale": scale_method
            },
            "status": "success",
            "message": f"Preprocessed: Impute={impute_strategy}, Scale={scale_method}"
        }

    @staticmethod
    def execute_data_sampler(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        sample_size = float(params.get("sample_size", 0.7)) # 70% sample
        random_state = int(params.get("random_state", 42))
        
        train_df, test_df = train_test_split(df, train_size=sample_size, random_state=random_state)
        
        return {
            "outputs": {
                "data": train_df,
                "remaining_data": test_df
            },
            "ui_data": {
                "train_rows": len(train_df),
                "test_rows": len(test_df),
                "sample_size": sample_size,
                "train_preview": df_to_payload(train_df, max_rows=100),
                "test_preview": df_to_payload(test_df, max_rows=100)
            },
            "status": "success",
            "message": f"Sample: {len(train_df)} rows ({int(sample_size*100)}%), Remaining: {len(test_df)} rows"
        }

    @staticmethod
    def execute_feature_statistics(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        stats = []
        for col in df.columns:
            s = df[col]
            is_num = bool(pd.api.types.is_numeric_dtype(s))
            stat = {
                "name": col,
                "type": "numeric" if is_num else "categorical",
                "missing": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean() * 100), 2),
                "unique": int(s.nunique()),
            }
            if is_num:
                s_valid = s.dropna()
                if len(s_valid) > 0:
                    stat.update({
                        "mean": round(float(s_valid.mean()), 3),
                        "std": round(float(s_valid.std()), 3),
                        "min": round(float(s_valid.min()), 3),
                        "max": round(float(s_valid.max()), 3),
                        "median": round(float(s_valid.median()), 3)
                    })
                    # Histogram bin values
                    counts, bin_edges = np.histogram(s_valid, bins=10)
                    stat["bins"] = [round(float(b), 2) for b in bin_edges]
                    stat["counts"] = [int(c) for c in counts]
            else:
                top_counts = s.value_counts().head(5)
                stat["top_values"] = [{"label": str(k), "count": int(v)} for k, v in top_counts.items()]
            stats.append(stat)
            
        return {
            "outputs": {"data": df},
            "ui_data": {"stats": sanitize_json(stats), "total_rows": len(df)},
            "status": "success",
            "message": f"Calculated stats for {len(stats)} features"
        }

    @staticmethod
    def execute_scatter_plot(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        all_cols = list(df.columns)
        
        x_col = params.get("x_col", num_cols[0] if len(num_cols) > 0 else all_cols[0])
        y_col = params.get("y_col", num_cols[1] if len(num_cols) > 1 else (num_cols[0] if len(num_cols) > 0 else all_cols[0]))
        color_col = params.get("color_col", "target" if "target" in all_cols else (all_cols[-1] if len(all_cols) > 2 else None))
        
        # Build plot points
        points = []
        for i, row in df.head(1000).iterrows():
            x_val = row.get(x_col)
            y_val = row.get(y_col)
            c_val = str(row.get(color_col)) if color_col else "default"
            if pd.notna(x_val) and pd.notna(y_val):
                points.append({
                    "id": int(i),
                    "x": float(x_val) if isinstance(x_val, (int, float, np.number)) else str(x_val),
                    "y": float(y_val) if isinstance(y_val, (int, float, np.number)) else str(y_val),
                    "color": c_val
                })
                
        return {
            "outputs": {"data": df},
            "ui_data": {
                "points": sanitize_json(points),
                "x_col": x_col,
                "y_col": y_col,
                "color_col": color_col,
                "all_columns": all_cols,
                "num_columns": num_cols
            },
            "status": "success",
            "message": f"Scatter Plot: {x_col} vs {y_col}"
        }

    @staticmethod
    def execute_distributions(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        all_cols = list(df.columns)
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        feature = params.get("feature", num_cols[0] if num_cols else all_cols[0])
        split_by = params.get("split_by", "target" if "target" in all_cols else None)
        
        s = df[feature].dropna()
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        
        hist_data = []
        if is_num:
            counts, bin_edges = np.histogram(s, bins=15)
            for j in range(len(counts)):
                hist_data.append({
                    "bin": f"{round(float(bin_edges[j]), 2)} - {round(float(bin_edges[j+1]), 2)}",
                    "count": int(counts[j])
                })
        else:
            vc = s.value_counts().head(15)
            for k, v in vc.items():
                hist_data.append({"bin": str(k), "count": int(v)})
                
        return {
            "outputs": {"data": df},
            "ui_data": {
                "feature": feature,
                "split_by": split_by,
                "all_columns": all_cols,
                "histogram": hist_data
            },
            "status": "success",
            "message": f"Distribution for {feature}"
        }

    @staticmethod
    def execute_correlation(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        num_df = df.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            return {"status": "error", "message": "Need at least 2 numeric features for correlation."}
            
        corr = num_df.corr().round(3)
        cols = list(corr.columns)
        matrix = []
        for i, row_col in enumerate(cols):
            row_vals = []
            for j, c_col in enumerate(cols):
                row_vals.append(float(corr.loc[row_col, c_col]))
            matrix.append({"col": row_col, "values": row_vals})
            
        return {
            "outputs": {"data": df},
            "ui_data": {
                "columns": cols,
                "matrix": matrix
            },
            "status": "success",
            "message": f"Correlation matrix ({len(cols)}x{len(cols)})"
        }

    # Model Learners
    @staticmethod
    def execute_logistic_regression(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        C = float(params.get("C", 1.0))
        penalty = params.get("penalty", "l2")
        max_iter = int(params.get("max_iter", 200))
        
        learner = {
            "type": "logistic_regression",
            "name": "Logistic Regression",
            "model_type": "classifier",
            "factory": lambda: LogisticRegression(C=C, penalty=penalty, max_iter=max_iter),
            "params": {"C": C, "penalty": penalty, "max_iter": max_iter}
        }
        
        data = inputs.get("data")
        trained_model = None
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            clf = learner["factory"]()
            clf.fit(X, y)
            trained_model = {
                "model": clf,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(clf.classes_) if hasattr(clf, "classes_") else [],
                "name": "Logistic Regression"
            }
            
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "trained": trained_model is not None
            },
            "status": "success",
            "message": "Learner: Logistic Regression (C=" + str(C) + ")"
        }

    @staticmethod
    def execute_tree(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        max_depth = params.get("max_depth", 5)
        if max_depth == "None" or max_depth is None:
            max_depth = None
        else:
            max_depth = int(max_depth)
        criterion = params.get("criterion", "gini")
        
        learner = {
            "type": "tree",
            "name": "Tree",
            "model_type": "classifier",
            "factory": lambda: DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42),
            "reg_factory": lambda: DecisionTreeRegressor(max_depth=max_depth, random_state=42),
            "params": {"max_depth": max_depth, "criterion": criterion}
        }
        
        data = inputs.get("data")
        trained_model = None
        feature_importances = []
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            model_inst = learner["factory"]() if is_clf else learner["reg_factory"]()
            model_inst.fit(X, y)
            trained_model = {
                "model": model_inst,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(model_inst.classes_) if hasattr(model_inst, "classes_") else [],
                "name": "Decision Tree"
            }
            for feat, imp in zip(X.columns, model_inst.feature_importances_):
                feature_importances.append({"feature": feat, "importance": round(float(imp), 4)})
            feature_importances.sort(key=lambda x: x["importance"], reverse=True)
            
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "feature_importances": feature_importances,
                "trained": trained_model is not None
            },
            "status": "success",
            "message": f"Tree (depth={max_depth or 'Unlimited'}, criterion={criterion})"
        }

    @staticmethod
    def execute_random_forest(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        n_estimators = int(params.get("n_estimators", 50))
        max_depth = params.get("max_depth", 5)
        max_depth = int(max_depth) if max_depth and max_depth != "None" else None
        
        learner = {
            "type": "random_forest",
            "name": "Random Forest",
            "model_type": "classifier",
            "factory": lambda: RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42),
            "reg_factory": lambda: RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42),
            "params": {"n_estimators": n_estimators, "max_depth": max_depth}
        }
        
        data = inputs.get("data")
        trained_model = None
        feature_importances = []
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            rf = learner["factory"]() if is_clf else learner["reg_factory"]()
            rf.fit(X, y)
            trained_model = {
                "model": rf,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(rf.classes_) if hasattr(rf, "classes_") else [],
                "name": "Random Forest"
            }
            for feat, imp in zip(X.columns, rf.feature_importances_):
                feature_importances.append({"feature": feat, "importance": round(float(imp), 4)})
            feature_importances.sort(key=lambda x: x["importance"], reverse=True)
            
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "feature_importances": feature_importances[:10],
                "trained": trained_model is not None
            },
            "status": "success",
            "message": f"Random Forest ({n_estimators} trees)"
        }

    @staticmethod
    def execute_knn(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        n_neighbors = int(params.get("n_neighbors", 5))
        metric = params.get("metric", "euclidean")
        weights = params.get("weights", "uniform")
        
        learner = {
            "type": "knn",
            "name": "k-NN",
            "model_type": "classifier",
            "factory": lambda: KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric, weights=weights),
            "reg_factory": lambda: KNeighborsRegressor(n_neighbors=n_neighbors, metric=metric, weights=weights),
            "params": {"n_neighbors": n_neighbors, "metric": metric, "weights": weights}
        }
        
        data = inputs.get("data")
        trained_model = None
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            knn_inst = learner["factory"]() if is_clf else learner["reg_factory"]()
            knn_inst.fit(X, y)
            trained_model = {
                "model": knn_inst,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(knn_inst.classes_) if hasattr(knn_inst, "classes_") else [],
                "name": "k-NN"
            }
            
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "trained": trained_model is not None
            },
            "status": "success",
            "message": f"k-NN (k={n_neighbors}, {metric})"
        }

    @staticmethod
    def execute_svm(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        C = float(params.get("C", 1.0))
        kernel = params.get("kernel", "rbf")
        
        learner = {
            "type": "svm",
            "name": "SVM",
            "model_type": "classifier",
            "factory": lambda: SVC(C=C, kernel=kernel, probability=True, random_state=42),
            "reg_factory": lambda: SVR(C=C, kernel=kernel),
            "params": {"C": C, "kernel": kernel}
        }
        
        data = inputs.get("data")
        trained_model = None
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            svm_inst = learner["factory"]() if is_clf else learner["reg_factory"]()
            svm_inst.fit(X, y)
            trained_model = {
                "model": svm_inst,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(svm_inst.classes_) if hasattr(svm_inst, "classes_") else [],
                "name": "SVM"
            }
            
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "trained": trained_model is not None
            },
            "status": "success",
            "message": f"SVM (kernel={kernel}, C={C})"
        }

    @staticmethod
    def execute_linear_regression(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        reg_type = params.get("regularization", "none") # "none", "ridge", "lasso"
        alpha = float(params.get("alpha", 1.0))
        
        if reg_type == "ridge":
            fac = lambda: Ridge(alpha=alpha)
        elif reg_type == "lasso":
            fac = lambda: Lasso(alpha=alpha)
        else:
            fac = lambda: LinearRegression()
            
        learner = {
            "type": "linear_regression",
            "name": f"Linear Regression ({reg_type})",
            "model_type": "regressor",
            "factory": fac,
            "reg_factory": fac,
            "params": {"regularization": reg_type, "alpha": alpha}
        }
        
        data = inputs.get("data")
        trained_model = None
        coefficients = []
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            lr = fac()
            y_num = pd.to_numeric(y, errors="coerce").fillna(0)
            lr.fit(X, y_num)
            trained_model = {
                "model": lr,
                "features": list(X.columns),
                "target": target_col,
                "name": "Linear Regression"
            }
            for col, coef in zip(X.columns, lr.coef_):
                coefficients.append({"feature": col, "coef": round(float(coef), 4)})
                
        return {
            "outputs": {
                "learner": learner,
                "model": trained_model
            },
            "ui_data": {
                "params": learner["params"],
                "coefficients": coefficients,
                "trained": trained_model is not None
            },
            "status": "success",
            "message": f"Linear Regression ({reg_type})"
        }

    @staticmethod
    def execute_naive_bayes(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        learner = {
            "type": "naive_bayes",
            "name": "Naive Bayes",
            "model_type": "classifier",
            "factory": lambda: GaussianNB(),
            "params": {}
        }
        data = inputs.get("data")
        trained_model = None
        if data is not None:
            X, y, is_clf, target_col = get_xy_from_df(data)
            nb = GaussianNB()
            nb.fit(X, y)
            trained_model = {
                "model": nb,
                "features": list(X.columns),
                "target": target_col,
                "classes": list(nb.classes_),
                "name": "Naive Bayes"
            }
        return {
            "outputs": {"learner": learner, "model": trained_model},
            "ui_data": {"trained": trained_model is not None},
            "status": "success",
            "message": "Naive Bayes"
        }

    # Unsupervised
    @staticmethod
    def execute_pca(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        n_components = int(params.get("n_components", 2))
        num_df = df.select_dtypes(include=[np.number]).dropna()
        if num_df.shape[1] < 2:
            return {"status": "error", "message": "PCA requires at least 2 numeric features."}
            
        n_comp = min(n_components, num_df.shape[1], num_df.shape[0])
        pca = PCA(n_components=n_comp)
        
        # Scale first
        X_scaled = StandardScaler().fit_transform(num_df)
        transformed = pca.fit_transform(X_scaled)
        
        # Build result dataframe
        res_df = df.loc[num_df.index].copy()
        for i in range(n_comp):
            res_df[f"PC_{i+1}"] = transformed[:, i]
            
        explained_variance = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]
        
        payload = df_to_payload(res_df)
        return {
            "outputs": {"data": res_df},
            "ui_data": {
                **payload,
                "explained_variance": explained_variance,
                "total_variance_explained": round(float(sum(explained_variance)), 2),
                "n_components": n_comp
            },
            "status": "success",
            "message": f"PCA ({n_comp} components, {round(float(sum(explained_variance)), 1)}% variance)"
        }

    @staticmethod
    def execute_kmeans(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        k = int(params.get("k", 3))
        num_df = df.select_dtypes(include=[np.number]).dropna()
        if num_df.shape[1] < 1:
            return {"status": "error", "message": "K-Means requires numeric columns."}
            
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(num_df)
        
        res_df = df.loc[num_df.index].copy()
        res_df["Cluster"] = [f"Cluster_{c}" for c in clusters]
        
        payload = df_to_payload(res_df)
        return {
            "outputs": {"data": res_df},
            "ui_data": {
                **payload,
                "k": k,
                "inertia": round(float(kmeans.inertia_), 2),
                "cluster_counts": {f"Cluster_{i}": int(np.sum(clusters == i)) for i in range(k)}
            },
            "status": "success",
            "message": f"k-Means (k={k}, inertia={round(float(kmeans.inertia_), 1)})"
        }

    # Evaluate
    @staticmethod
    def execute_test_and_score(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        df = inputs.get("data")
        if df is None:
            return {"status": "error", "message": "No data input connected."}
        
        learners = inputs.get("learners", [])
        if not learners:
            # Check if a single learner was passed
            single_learner = inputs.get("learner")
            if single_learner:
                learners = [single_learner]
                
        if not learners:
            return {"status": "error", "message": "No learners connected to Test & Score."}
            
        target_col = params.get("target")
        X, y, is_clf, actual_target = get_xy_from_df(df, target_col)
        
        eval_method = params.get("eval_method", "k_fold") # "k_fold" or "train_test"
        k_folds = int(params.get("k_folds", 5))
        test_size = float(params.get("test_size", 0.3))
        
        results = []
        confusion_matrices = {}
        predictions_by_model = {}
        
        if eval_method == "k_fold":
            kf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42) if is_clf else KFold(n_splits=k_folds, shuffle=True, random_state=42)
            
            for l_idx, learner in enumerate(learners):
                m_name = learner.get("name", f"Model {l_idx+1}")
                factory = learner.get("factory") if is_clf else learner.get("reg_factory", learner.get("factory"))
                
                fold_accs, fold_f1s, fold_precs, fold_recs = [], [], [], []
                fold_mses, fold_r2s = [], []
                
                all_y_true, all_y_pred = [], []
                
                for train_idx, val_idx in kf.split(X, y):
                    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    model = factory()
                    model.fit(X_train, y_train)
                    preds = model.predict(X_val)
                    
                    all_y_true.extend(y_val)
                    all_y_pred.extend(preds)
                    
                    if is_clf:
                        fold_accs.append(accuracy_score(y_val, preds))
                        fold_f1s.append(f1_score(y_val, preds, average="weighted", zero_division=0))
                        fold_precs.append(precision_score(y_val, preds, average="weighted", zero_division=0))
                        fold_recs.append(recall_score(y_val, preds, average="weighted", zero_division=0))
                    else:
                        fold_mses.append(mean_squared_error(y_val, preds))
                        fold_r2s.append(r2_score(y_val, preds))
                        
                if is_clf:
                    labels = sorted(list(set(all_y_true)))
                    cm = confusion_matrix(all_y_true, all_y_pred, labels=labels)
                    confusion_matrices[m_name] = {
                        "matrix": sanitize_json(cm.tolist()),
                        "labels": labels
                    }
                    results.append({
                        "model": m_name,
                        "type": "Classification",
                        "Accuracy": round(float(np.mean(fold_accs)), 4),
                        "F1": round(float(np.mean(fold_f1s)), 4),
                        "Precision": round(float(np.mean(fold_precs)), 4),
                        "Recall": round(float(np.mean(fold_recs)), 4),
                    })
                else:
                    results.append({
                        "model": m_name,
                        "type": "Regression",
                        "MSE": round(float(np.mean(fold_mses)), 4),
                        "RMSE": round(float(np.sqrt(np.mean(fold_mses))), 4),
                        "R2": round(float(np.mean(fold_r2s)), 4)
                    })
        else:
            # Train / Test split
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42)
            for l_idx, learner in enumerate(learners):
                m_name = learner.get("name", f"Model {l_idx+1}")
                factory = learner.get("factory") if is_clf else learner.get("reg_factory", learner.get("factory"))
                model = factory()
                model.fit(X_train, y_train)
                preds = model.predict(X_val)
                
                if is_clf:
                    labels = sorted(list(set(y_val)))
                    cm = confusion_matrix(y_val, preds, labels=labels)
                    confusion_matrices[m_name] = {
                        "matrix": sanitize_json(cm.tolist()),
                        "labels": labels
                    }
                    results.append({
                        "model": m_name,
                        "type": "Classification",
                        "Accuracy": round(float(accuracy_score(y_val, preds)), 4),
                        "F1": round(float(f1_score(y_val, preds, average="weighted", zero_division=0)), 4),
                        "Precision": round(float(precision_score(y_val, preds, average="weighted", zero_division=0)), 4),
                        "Recall": round(float(recall_score(y_val, preds, average="weighted", zero_division=0)), 4)
                    })
                else:
                    mse = mean_squared_error(y_val, preds)
                    results.append({
                        "model": m_name,
                        "type": "Regression",
                        "MSE": round(float(mse), 4),
                        "RMSE": round(float(np.sqrt(mse)), 4),
                        "R2": round(float(r2_score(y_val, preds)), 4)
                    })
                    
        eval_payload = {
            "results": results,
            "confusion_matrices": confusion_matrices,
            "task_type": "Classification" if is_clf else "Regression",
            "eval_method": f"{k_folds}-fold CV" if eval_method == "k_fold" else f"Train/Test ({int((1-test_size)*100)}/{int(test_size*100)})",
            "target": actual_target,
            "sample_count": len(df)
        }
        
        return {
            "outputs": {
                "evaluation": eval_payload
            },
            "ui_data": eval_payload,
            "status": "success",
            "message": f"Evaluated {len(results)} model(s) on {actual_target}"
        }

    @staticmethod
    def execute_confusion_matrix(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        evaluation = inputs.get("evaluation")
        if not evaluation:
            return {"status": "error", "message": "No evaluation input connected from Test & Score."}
            
        cms = evaluation.get("confusion_matrices", {})
        if not cms:
            return {"status": "error", "message": "No classification confusion matrix in evaluation input."}
            
        model_names = list(cms.keys())
        selected_model = params.get("model", model_names[0])
        cm_data = cms.get(selected_model, cms[model_names[0]])
        
        return {
            "outputs": {},
            "ui_data": {
                "models": model_names,
                "selected_model": selected_model,
                "matrix": cm_data["matrix"],
                "labels": cm_data["labels"]
            },
            "status": "success",
            "message": f"Confusion matrix for {selected_model}"
        }

    @staticmethod
    def execute_predictions(node_id: str, params: Dict[str, Any], inputs: Dict[str, Any]) -> Dict[str, Any]:
        model_obj = inputs.get("model")
        data = inputs.get("data")
        
        if not model_obj:
            return {"status": "error", "message": "No trained model connected."}
        if data is None:
            return {"status": "error", "message": "No dataset connected for predictions."}
            
        clf = model_obj["model"]
        features = model_obj["features"]
        
        # Prepare X from data
        X = data.copy()
        if model_obj.get("target") in X.columns:
            actual = X[model_obj["target"]]
        else:
            actual = None
            
        X_num = pd.get_dummies(X, drop_first=True)
        # Ensure all features exist
        for f in features:
            if f not in X_num.columns:
                X_num[f] = 0
        X_aligned = X_num[features].fillna(0)
        
        preds = clf.predict(X_aligned)
        
        res_df = data.copy()
        res_df["Predicted"] = preds
        
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_aligned)
            classes = model_obj.get("classes", [])
            for c_idx, c_name in enumerate(classes):
                res_df[f"Prob_{c_name}"] = probs[:, c_idx].round(3)
                
        payload = df_to_payload(res_df, max_rows=500)
        return {
            "outputs": {"data": res_df},
            "ui_data": {
                **payload,
                "model_name": model_obj.get("name", "Model"),
                "has_ground_truth": actual is not None
            },
            "status": "success",
            "message": f"Generated predictions for {len(res_df)} rows"
        }

NODE_DISPATCHER = {
    "file": NodeExecutor.execute_file,
    "data_table": NodeExecutor.execute_data_table,
    "select_columns": NodeExecutor.execute_select_columns,
    "preprocess": NodeExecutor.execute_preprocess,
    "data_sampler": NodeExecutor.execute_data_sampler,
    "feature_statistics": NodeExecutor.execute_feature_statistics,
    "scatter_plot": NodeExecutor.execute_scatter_plot,
    "distributions": NodeExecutor.execute_distributions,
    "correlation": NodeExecutor.execute_correlation,
    "logistic_regression": NodeExecutor.execute_logistic_regression,
    "tree": NodeExecutor.execute_tree,
    "random_forest": NodeExecutor.execute_random_forest,
    "knn": NodeExecutor.execute_knn,
    "svm": NodeExecutor.execute_svm,
    "linear_regression": NodeExecutor.execute_linear_regression,
    "naive_bayes": NodeExecutor.execute_naive_bayes,
    "pca": NodeExecutor.execute_pca,
    "kmeans": NodeExecutor.execute_kmeans,
    "test_and_score": NodeExecutor.execute_test_and_score,
    "confusion_matrix": NodeExecutor.execute_confusion_matrix,
    "predictions": NodeExecutor.execute_predictions
}

def execute_pipeline(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Topologically sort nodes and execute workflow graph."""
    node_map = {n["id"]: n for n in nodes}
    
    # Build adjacency and in-degree
    adj = {n["id"]: [] for n in nodes}
    in_degree = {n["id"]: 0 for n in nodes}
    incoming_edges = {n["id"]: [] for n in nodes}
    
    for edge in edges:
        src = edge["source"]
        tgt = edge["target"]
        if src in node_map and tgt in node_map:
            adj[src].append(edge)
            in_degree[tgt] += 1
            incoming_edges[tgt].append(edge)
            
    # Kahn's algorithm for topological sort
    queue = [n["id"] for n in nodes if in_degree[n["id"]] == 0]
    exec_order = []
    while queue:
        curr = queue.pop(0)
        exec_order.append(curr)
        for e in adj[curr]:
            tgt = e["target"]
            in_degree[tgt] -= 1
            if in_degree[tgt] == 0:
                queue.append(tgt)
                
    # If cycle or unvisited, append remaining
    for n_id in nodes:
        if n_id["id"] not in exec_order:
            exec_order.append(n_id["id"])
            
    node_outputs: Dict[str, Dict[str, Any]] = {}
    node_results: Dict[str, Any] = {}
    
    for nid in exec_order:
        node = node_map[nid]
        ntype = node.get("type", "file")
        params = node.get("params", {})
        
        # Collect inputs from incoming edges
        node_inputs: Dict[str, Any] = {}
        learners_list = []
        
        for e in incoming_edges[nid]:
            src_id = e["source"]
            src_out = node_outputs.get(src_id, {})
            channel = e.get("sourceHandle") or "data"
            target_channel = e.get("targetHandle") or channel
            
            # If source has output for this channel
            val = src_out.get(channel)
            if val is not None:
                if channel == "learner":
                    learners_list.append(val)
                else:
                    node_inputs[target_channel] = val
                    
        if learners_list:
            node_inputs["learners"] = learners_list
            if "learner" not in node_inputs:
                node_inputs["learner"] = learners_list[0]
                
        executor = NODE_DISPATCHER.get(ntype)
        if executor:
            try:
                res = executor(nid, params, node_inputs)
                node_outputs[nid] = res.get("outputs", {})
                node_results[nid] = {
                    "id": nid,
                    "type": ntype,
                    "status": res.get("status", "success"),
                    "message": res.get("message", "Completed"),
                    "ui_data": res.get("ui_data", {})
                }
            except Exception as ex:
                import traceback
                node_results[nid] = {
                    "id": nid,
                    "type": ntype,
                    "status": "error",
                    "message": f"Error: {str(ex)}",
                    "traceback": traceback.format_exc(),
                    "ui_data": {}
                }
        else:
            node_results[nid] = {
                "id": nid,
                "type": ntype,
                "status": "warning",
                "message": f"Unsupported node type: {ntype}",
                "ui_data": {}
            }
            
    return {
        "success": True,
        "results": node_results,
        "execution_order": exec_order
    }
