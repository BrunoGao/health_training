# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Core Commands

### Quick Demo (Recommended for testing)
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install minimal dependencies
pip install pandas numpy scikit-learn matplotlib seaborn joblib tqdm fastapi uvicorn pydantic requests

# Run complete demo with synthetic data (no Kaggle API needed)
python3 demo.py

# Test API server
python3 simple_api.py &  # Start server
python3 test_api.py      # Test endpoints
```

### Full Training Pipeline
```bash
# Full dependency installation (requires Kaggle API setup)
pip install -r requirements.txt

# Complete end-to-end training
python main.py

# Step-by-step execution
python main.py --steps 1 2 3  # Data acquisition, preprocessing, feature engineering
python main.py --steps 4 5 6  # Training, evaluation, summary

# With configuration
python main.py --config config.json --data-dir ./data --models-dir ./models
```

### API Deployment
```bash
# Start API server (requires trained models in ./models/)
python src/api_server.py --host 0.0.0.0 --port 8000
# or
uvicorn src.api_server:app --host 0.0.0.0 --port 8000 --reload

# API documentation available at http://localhost:8000/docs
```

### Module Testing
```bash
# Test individual modules
python src/data_acquisition.py --list  # List available datasets
python src/data_preprocessing.py --input-dir ./data --output-dir ./processed
python src/feature_engineering.py --input-file data.csv --target-col health_level
```

## Architecture Overview

### Data Flow Pipeline
```
Raw Data → Preprocessing → Feature Engineering → Model Training → Evaluation → API Deployment
```

The system implements a 6-step training pipeline managed by `HealthAssistantTrainer` class:

1. **Data Acquisition** (`data_acquisition.py`): Downloads health datasets from Kaggle
2. **Data Preprocessing** (`data_preprocessing.py`): Cleans, standardizes, and validates health data
3. **Feature Engineering** (`feature_engineering.py`): Creates medical-specific features and risk scores
4. **Model Training** (`model_training.py`): Trains multiple ML models with hyperparameter tuning
5. **Model Evaluation** (`model_evaluation.py`): Comprehensive performance analysis with visualizations
6. **API Deployment** (`api_server.py`): FastAPI service for real-time health risk prediction

### Key Classes and Their Responsibilities

- **`KaggleDataDownloader`**: Manages dataset downloads and validation from Kaggle
- **`HealthDataPreprocessor`**: Handles data cleaning, outlier detection, and standardization with medical knowledge (vital sign ranges)
- **`MedicalFeatureEngineer`**: Creates domain-specific features like BMI categories, blood pressure stages, cardiovascular risk scores
- **`HealthModelTrainer`**: Orchestrates training of multiple algorithms (RF, XGBoost, Neural Networks) with cross-validation
- **`ModelEvaluator`**: Provides medical-specific evaluation metrics and SHAP-based model interpretation
- **`HealthAssistantTrainer`**: Main orchestrator class that manages the complete pipeline with error handling and progress tracking

### Medical Domain Knowledge Integration

The system incorporates medical expertise through:
- **Vital Sign Ranges**: Normal ranges for heart rate (40-200 bpm), blood pressure (70-250/40-150 mmHg), etc.
- **Medical Formulas**: BMI calculation, mean arterial pressure, pulse pressure, ideal weight (Devine formula)
- **Risk Scoring**: Age-stratified risk assessment, hypertension staging, glucose categories
- **Feature Derivation**: Creates 29 features from 11 basic measurements, including medical classifications

### Model Architecture

**Traditional ML Models**:
- Random Forest, XGBoost, LightGBM (ensemble methods)
- Logistic Regression, SVM (linear methods)
- Automated hyperparameter tuning with RandomizedSearchCV

**Deep Learning Models**:
- `HealthClassificationNet` and `HealthRegressionNet` (PyTorch)
- Configurable hidden layers with dropout and batch normalization
- Early stopping and learning rate scheduling

**Model Selection**: Cross-validation based selection with task-specific metrics (ROC-AUC for binary classification, F1-weighted for multi-class)

### Data Structure and Flow

**Input Data**: Health measurements (age, vital signs, lab values)
**Intermediate**: Engineered features with medical classifications
**Output**: Risk predictions with confidence scores and personalized recommendations

The system handles missing values intelligently using medical knowledge (median for vital signs, mode for categories) and performs feature scaling appropriate for medical data ranges.

### Configuration System

The main pipeline accepts JSON configuration for:
- Data directories and model output paths
- Dataset selection (can specify subset of 6 available health datasets)
- Training parameters (test_size, random_state, task_type)
- Feature engineering options (target_column specification)

Example config.json:
```json
{
  "data_dir": "./data",
  "models_dir": "./models", 
  "download_data": true,
  "target_column": "health_level",
  "task_type": "classification",
  "random_state": 42
}
```

## Important Implementation Details

### Kaggle API Setup Required
For full functionality, requires `~/.kaggle/kaggle.json` with proper permissions (600). Use `demo.py` for testing without Kaggle API.

### Model Persistence
Trained models are saved as:
- `models/best_model.pkl` (scikit-learn models)
- `models/best_model.pth` + `models/model_info.pkl` (PyTorch models)
- `models/feature_scaler.pkl` (StandardScaler for inference)
- `models/feature_names.pkl` (column order for consistency)

### Medical Safety Considerations
The system includes conservative prediction strategies and always recommends medical consultation for high-risk cases. It's designed for screening/monitoring, not diagnosis.