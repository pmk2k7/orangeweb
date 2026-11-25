import os
import shutil
import io
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd

from .engine import execute_pipeline, DATASETS_DIR, df_to_payload

app = FastAPI(title="TNSPARK DataFlow", description="Visual Data Mining & Machine Learning Suite")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class WorkflowPayload(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]

# Pre-defined Template Workflows
PRESET_WORKFLOWS = {
    "iris_classification": {
        "id": "iris_classification",
        "name": "Iris Flower Classification & Model Evaluation",
        "description": "Compares Decision Tree, Logistic Regression and Random Forest using 5-Fold Cross Validation on Fisher's Iris dataset.",
        "nodes": [
            {"id": "n_file", "type": "file", "title": "File (Iris)", "x": 80, "y": 140, "params": {"dataset": "iris"}},
            {"id": "n_table", "type": "data_table", "title": "Data Table", "x": 300, "y": 40, "params": {}},
            {"id": "n_tree", "type": "tree", "title": "Decision Tree", "x": 300, "y": 160, "params": {"max_depth": 3, "criterion": "gini"}},
            {"id": "n_logreg", "type": "logistic_regression", "title": "Logistic Regression", "x": 300, "y": 260, "params": {"C": 1.0}},
            {"id": "n_rf", "type": "random_forest", "title": "Random Forest", "x": 300, "y": 360, "params": {"n_estimators": 20, "max_depth": 4}},
            {"id": "n_eval", "type": "test_and_score", "title": "Test & Score", "x": 560, "y": 240, "params": {"eval_method": "k_fold", "k_folds": 5}},
            {"id": "n_cm", "type": "confusion_matrix", "title": "Confusion Matrix", "x": 780, "y": 240, "params": {}},
            {"id": "n_scatter", "type": "scatter_plot", "title": "Scatter Plot", "x": 300, "y": 460, "params": {"x_col": "sepal length (cm)", "y_col": "sepal width (cm)", "color_col": "target"}}
        ],
        "edges": [
            {"id": "e1", "source": "n_file", "target": "n_table", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e2", "source": "n_file", "target": "n_scatter", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e3", "source": "n_file", "target": "n_eval", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e4", "source": "n_tree", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e5", "source": "n_logreg", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e6", "source": "n_rf", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e7", "source": "n_eval", "target": "n_cm", "sourceHandle": "evaluation", "targetHandle": "evaluation"}
        ]
    },
    "titanic_survival": {
        "id": "titanic_survival",
        "name": "Titanic Survival Prediction & Preprocessing",
        "description": "Preprocesses missing values and evaluates Tree, Logistic Regression and k-NN classifiers on Titanic disaster records.",
        "nodes": [
            {"id": "n_file", "type": "file", "title": "File (Titanic)", "x": 80, "y": 180, "params": {"dataset": "titanic"}},
            {"id": "n_prep", "type": "preprocess", "title": "Preprocess", "x": 300, "y": 180, "params": {"impute": "median", "scale": "standard"}},
            {"id": "n_tree", "type": "tree", "title": "Tree", "x": 520, "y": 80, "params": {"max_depth": 4}},
            {"id": "n_logreg", "type": "logistic_regression", "title": "Logistic Regression", "x": 520, "y": 180, "params": {"C": 1.0}},
            {"id": "n_knn", "type": "knn", "title": "k-NN", "x": 520, "y": 280, "params": {"n_neighbors": 5}},
            {"id": "n_eval", "type": "test_and_score", "title": "Test & Score", "x": 740, "y": 180, "params": {"eval_method": "k_fold", "k_folds": 5}},
            {"id": "n_cm", "type": "confusion_matrix", "title": "Confusion Matrix", "x": 960, "y": 180, "params": {}}
        ],
        "edges": [
            {"id": "e1", "source": "n_file", "target": "n_prep", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e2", "source": "n_prep", "target": "n_eval", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e3", "source": "n_tree", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e4", "source": "n_logreg", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e5", "source": "n_knn", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e6", "source": "n_eval", "target": "n_cm", "sourceHandle": "evaluation", "targetHandle": "evaluation"}
        ]
    },
    "pca_clustering": {
        "id": "pca_clustering",
        "name": "Wine Dimensionality Reduction & Clustering",
        "description": "Standardizes chemical features, projects down with PCA and clusters samples using k-Means.",
        "nodes": [
            {"id": "n_file", "type": "file", "title": "File (Wine)", "x": 80, "y": 180, "params": {"dataset": "wine"}},
            {"id": "n_prep", "type": "preprocess", "title": "Preprocess", "x": 300, "y": 180, "params": {"impute": "mean", "scale": "standard"}},
            {"id": "n_pca", "type": "pca", "title": "PCA", "x": 520, "y": 120, "params": {"n_components": 2}},
            {"id": "n_kmeans", "type": "kmeans", "title": "k-Means", "x": 520, "y": 260, "params": {"k": 3}},
            {"id": "n_scatter", "type": "scatter_plot", "title": "Scatter Plot (PCA)", "x": 740, "y": 120, "params": {"x_col": "PC_1", "y_col": "PC_2", "color_col": "target"}},
            {"id": "n_table", "type": "data_table", "title": "Clustered Data Table", "x": 740, "y": 260, "params": {}}
        ],
        "edges": [
            {"id": "e1", "source": "n_file", "target": "n_prep", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e2", "source": "n_prep", "target": "n_pca", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e3", "source": "n_prep", "target": "n_kmeans", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e4", "source": "n_pca", "target": "n_scatter", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e5", "source": "n_kmeans", "target": "n_table", "sourceHandle": "data", "targetHandle": "data"}
        ]
    },
    "housing_regression": {
        "id": "housing_regression",
        "name": "Housing Price Regression & Evaluation",
        "description": "Trains Linear Regression, Ridge, and Decision Tree Regressor to forecast real estate prices.",
        "nodes": [
            {"id": "n_file", "type": "file", "title": "File (Housing)", "x": 80, "y": 180, "params": {"dataset": "housing"}},
            {"id": "n_prep", "type": "preprocess", "title": "Preprocess", "x": 300, "y": 180, "params": {"impute": "median", "scale": "standard"}},
            {"id": "n_lr", "type": "linear_regression", "title": "Linear Regression", "x": 520, "y": 100, "params": {"regularization": "none"}},
            {"id": "n_ridge", "type": "linear_regression", "title": "Ridge Regression", "x": 520, "y": 200, "params": {"regularization": "ridge", "alpha": 1.0}},
            {"id": "n_tree", "type": "tree", "title": "Decision Tree Regressor", "x": 520, "y": 300, "params": {"max_depth": 5}},
            {"id": "n_eval", "type": "test_and_score", "title": "Test & Score", "x": 750, "y": 200, "params": {"eval_method": "k_fold", "k_folds": 5}}
        ],
        "edges": [
            {"id": "e1", "source": "n_file", "target": "n_prep", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e2", "source": "n_prep", "target": "n_eval", "sourceHandle": "data", "targetHandle": "data"},
            {"id": "e3", "source": "n_lr", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e4", "source": "n_ridge", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"},
            {"id": "e5", "source": "n_tree", "target": "n_eval", "sourceHandle": "learner", "targetHandle": "learner"}
        ]
    }
}

@app.get("/api/datasets")
async def list_datasets():
    datasets = []
    if os.path.exists(DATASETS_DIR):
        for fname in os.listdir(DATASETS_DIR):
            if fname.endswith(".csv"):
                base_name = fname[:-4]
                fpath = os.path.join(DATASETS_DIR, fname)
                try:
                    df = pd.read_csv(fpath)
                    datasets.append({
                        "id": base_name,
                        "name": base_name.replace("_", " ").title(),
                        "rows": len(df),
                        "columns": len(df.columns),
                        "column_names": list(df.columns)
                    })
                except Exception:
                    pass
    return {"datasets": datasets}

@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    clean_name = os.path.splitext(file.filename)[0].lower().replace(" ", "_")
    target_path = os.path.join(DATASETS_DIR, f"{clean_name}.csv")
    
    contents = await file.read()
    with open(target_path, "wb") as f:
        f.write(contents)
        
    df = pd.read_csv(target_path)
    return {
        "success": True,
        "id": clean_name,
        "name": clean_name.replace("_", " ").title(),
        "rows": len(df),
        "columns": len(df.columns),
        "columns_info": list(df.columns)
    }

@app.post("/api/execute")
async def run_workflow(payload: WorkflowPayload):
    try:
        result = execute_pipeline(payload.nodes, payload.edges)
        return result
    except Exception as ex:
        import traceback
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(ex), "traceback": traceback.format_exc()}
        )

@app.get("/api/templates")
async def get_templates():
    return {"templates": list(PRESET_WORKFLOWS.values())}

@app.get("/api/template/{template_id}")
async def get_template(template_id: str):
    if template_id in PRESET_WORKFLOWS:
        return PRESET_WORKFLOWS[template_id]
    raise HTTPException(status_code=404, detail="Template not found")

# Serve frontend directory
frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(frontend_dir, "index.html"))

    @app.get("/help")
    async def serve_help():
        return FileResponse(os.path.join(frontend_dir, "help_tamil.html"))
