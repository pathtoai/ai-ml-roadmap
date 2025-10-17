"""
ML Infrastructure: Experiment Tracking, Model Registry, and Containerization
Comprehensive MLOps infrastructure for managing ML experiments and models
"""

import os
import json
import pickle
import hashlib
import shutil
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. EXPERIMENT TRACKING SYSTEM

class ExperimentTracker:
    """MLflow-style experiment tracking system"""

    def __init__(self, tracking_dir: str = "mlruns"):
        self.tracking_dir = tracking_dir
        self.experiments = {}
        self.current_experiment_id = None

        # Create tracking directory structure
        os.makedirs(f"{tracking_dir}/experiments", exist_ok=True)
        os.makedirs(f"{tracking_dir}/artifacts", exist_ok=True)

        # Load existing experiments
        self._load_experiments()

    def _load_experiments(self):
        """Load existing experiments from disk"""
        experiments_file = f"{self.tracking_dir}/experiments.json"

        if os.path.exists(experiments_file):
            with open(experiments_file, 'r') as f:
                self.experiments = json.load(f)

    def _save_experiments(self):
        """Save experiments to disk"""
        experiments_file = f"{self.tracking_dir}/experiments.json"

        with open(experiments_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)

    def create_experiment(self, name: str, description: str = "") -> str:
        """Create a new experiment"""

        print(f"\\n🧪 Creating experiment: {name}")
        print("-" * 30)

        experiment_id = str(len(self.experiments) + 1)

        experiment = {
            'experiment_id': experiment_id,
            'name': name,
            'description': description,
            'creation_time': datetime.now().isoformat(),
            'runs': []
        }

        self.experiments[experiment_id] = experiment
        self.current_experiment_id = experiment_id

        # Save to disk
        self._save_experiments()

        print(f"✅ Experiment created with ID: {experiment_id}")
        return experiment_id

    def start_run(self, run_name: str = None, experiment_id: str = None) -> str:
        """Start a new run"""

        if experiment_id is None:
            experiment_id = self.current_experiment_id

        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")

        run_id = f"{experiment_id}_{len(self.experiments[experiment_id]['runs']) + 1}"

        run = {
            'run_id': run_id,
            'run_name': run_name or f"run_{len(self.experiments[experiment_id]['runs']) + 1}",
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'status': 'RUNNING',
            'metrics': {},
            'parameters': {},
            'artifacts': [],
            'tags': {}
        }

        self.experiments[experiment_id]['runs'].append(run)

        print(f"🚀 Started run: {run_id}")
        return run_id

    def log_parameter(self, run_id: str, key: str, value: Any):
        """Log a parameter for a run"""

        exp_id, run_idx = run_id.rsplit('_', 1)
        run = self.experiments[exp_id]['runs'][int(run_idx) - 1]

        run['parameters'][key] = value

        print(f"📝 Logged parameter: {key} = {value}")

    def log_metric(self, run_id: str, key: str, value: float, step: int = None):
        """Log a metric for a run"""

        exp_id, run_idx = run_id.rsplit('_', 1)
        run = self.experiments[exp_id]['runs'][int(run_idx) - 1]

        if key not in run['metrics']:
            run['metrics'][key] = []

        run['metrics'][key].append({
            'value': value,
            'step': step or len(run['metrics'][key]),
            'timestamp': datetime.now().isoformat()
        })

        print(f"📊 Logged metric: {key} = {value}")

    def log_artifact(self, run_id: str, local_path: str, artifact_path: str = None):
        """Log an artifact for a run"""

        exp_id, run_idx = run_id.rsplit('_', 1)
        run = self.experiments[exp_id]['runs'][int(run_idx) - 1]

        artifact_path = artifact_path or os.path.basename(local_path)

        # Copy file to artifacts directory
        artifact_dir = f"{self.tracking_dir}/artifacts/{run_id}"
        os.makedirs(artifact_dir, exist_ok=True)

        shutil.copy2(local_path, f"{artifact_dir}/{artifact_path}")

        run['artifacts'].append({
            'path': artifact_path,
            'local_path': local_path,
            'timestamp': datetime.now().isoformat()
        })

        print(f"📁 Logged artifact: {artifact_path}")

    def end_run(self, run_id: str, status: str = "FINISHED"):
        """End a run"""

        exp_id, run_idx = run_id.rsplit('_', 1)
        run = self.experiments[exp_id]['runs'][int(run_idx) - 1]

        run['end_time'] = datetime.now().isoformat()
        run['status'] = status

        print(f"🏁 Ended run: {run_id} with status: {status}")

    def get_experiment_runs(self, experiment_id: str) -> pd.DataFrame:
        """Get all runs for an experiment"""

        if experiment_id not in self.experiments:
            return pd.DataFrame()

        runs = self.experiments[experiment_id]['runs']

        # Convert to DataFrame
        runs_data = []
        for run in runs:
            run_data = {
                'run_id': run['run_id'],
                'run_name': run['run_name'],
                'status': run['status'],
                'start_time': run['start_time'],
                'end_time': run['end_time']
            }

            # Add latest metrics
            for metric_name, values in run['metrics'].items():
                if values:
                    run_data[f'metric_{metric_name}'] = values[-1]['value']

            # Add parameters
            for param_name, value in run['parameters'].items():
                run_data[f'param_{param_name}'] = value

            runs_data.append(run_data)

        return pd.DataFrame(runs_data)

    def compare_runs(self, experiment_id: str, metric: str = 'accuracy') -> pd.DataFrame:
        """Compare runs based on a metric"""

        runs_df = self.get_experiment_runs(experiment_id)

        if runs_df.empty:
            return pd.DataFrame()

        # Filter to runs with the specified metric
        metric_col = f'metric_{metric}'
        if metric_col not in runs_df.columns:
            print(f"❌ Metric '{metric}' not found in experiment runs")
            return pd.DataFrame()

        # Sort by metric
        comparison_df = runs_df[['run_id', 'run_name', metric_col]].sort_values(metric_col, ascending=False)

        print(f"\\n🏆 Top runs by {metric}:")
        for _, row in comparison_df.head().iterrows():
            print(f"  {row['run_name']}: {row[metric_col]".4f"}")

        return comparison_df


# 2. MODEL REGISTRY SYSTEM

class ModelRegistry:
    """MLflow-style model registry system"""

    def __init__(self, registry_dir: str = "model_registry"):
        self.registry_dir = registry_dir

        # Create registry directory structure
        os.makedirs(f"{registry_dir}/models", exist_ok=True)
        os.makedirs(f"{registry_dir}/versions", exist_ok=True)

        # Load existing models
        self.registered_models = {}
        self._load_registry()

    def _load_registry(self):
        """Load existing model registry"""
        registry_file = f"{self.registry_dir}/registry.json"

        if os.path.exists(registry_file):
            with open(registry_file, 'r') as f:
                self.registered_models = json.load(f)

    def _save_registry(self):
        """Save model registry to disk"""
        registry_file = f"{self.registry_dir}/registry.json"

        with open(registry_file, 'w') as f:
            json.dump(self.registered_models, f, indent=2)

    def register_model(self, name: str, model: Any, description: str = "",
                      framework: str = "sklearn", metadata: Dict = None) -> str:
        """Register a new model"""

        print(f"\\n📋 Registering model: {name}")
        print("-" * 25)

        model_id = hashlib.md5(f"{name}_{datetime.now().isoformat()}".encode()).hexdigest()[:8]

        # Create model entry
        model_entry = {
            'model_id': model_id,
            'name': name,
            'description': description,
            'framework': framework,
            'creation_time': datetime.now().isoformat(),
            'versions': [],
            'metadata': metadata or {}
        }

        self.registered_models[model_id] = model_entry

        # Save model to disk
        self._save_model(model_id, model, "1.0.0", "Initial version")

        print(f"✅ Model registered with ID: {model_id}")
        return model_id

    def _save_model(self, model_id: str, model: Any, version: str, description: str):
        """Save model to disk"""

        # Create version directory
        version_dir = f"{self.registry_dir}/models/{model_id}/{version}"
        os.makedirs(version_dir, exist_ok=True)

        # Save model file
        model_file = f"{version_dir}/model.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)

        # Save model metadata
        metadata = {
            'version': version,
            'description': description,
            'creation_time': datetime.now().isoformat(),
            'model_file': model_file
        }

        metadata_file = f"{version_dir}/metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        # Update model entry
        if model_id in self.registered_models:
            self.registered_models[model_id]['versions'].append(metadata)
            self.registered_models[model_id]['latest_version'] = version

        self._save_registry()

    def create_model_version(self, model_id: str, model: Any,
                           version: str, description: str = "") -> str:
        """Create a new version of an existing model"""

        if model_id not in self.registered_models:
            raise ValueError(f"Model {model_id} not found")

        print(f"\\n🔄 Creating version {version} for model {model_id}")
        print("-" * 45)

        self._save_model(model_id, model, version, description)

        print(f"✅ Created model version: {version}")
        return version

    def load_model(self, model_id: str, version: str = None) -> Any:
        """Load a model from registry"""

        if model_id not in self.registered_models:
            raise ValueError(f"Model {model_id} not found")

        model_entry = self.registered_models[model_id]

        if version is None:
            version = model_entry.get('latest_version', '1.0.0')

        # Find version metadata
        version_info = None
        for v in model_entry['versions']:
            if v['version'] == version:
                version_info = v
                break

        if version_info is None:
            raise ValueError(f"Version {version} not found for model {model_id}")

        # Load model
        model_file = version_info['model_file']
        with open(model_file, 'rb') as f:
            model = pickle.load(f)

        print(f"📥 Loaded model {model_id} version {version}")
        return model

    def list_models(self) -> pd.DataFrame:
        """List all registered models"""

        models_data = []
        for model_id, model_entry in self.registered_models.items():
            models_data.append({
                'model_id': model_id,
                'name': model_entry['name'],
                'description': model_entry['description'],
                'framework': model_entry['framework'],
                'latest_version': model_entry.get('latest_version', 'N/A'),
                'creation_time': model_entry['creation_time'],
                'versions_count': len(model_entry['versions'])
            })

        return pd.DataFrame(models_data)

    def promote_model(self, model_id: str, version: str, stage: str = "Production"):
        """Promote a model to a specific stage"""

        if model_id not in self.registered_models:
            raise ValueError(f"Model {model_id} not found")

        model_entry = self.registered_models[model_id]

        # Update stage for this version
        for v in model_entry['versions']:
            if v['version'] == version:
                v['stage'] = stage
                v['promotion_time'] = datetime.now().isoformat()
                break

        self._save_registry()
        print(f"🚀 Promoted model {model_id} version {version} to {stage}")


# 3. DOCKER CONTAINERIZATION FOR ML

class MLDockerManager:
    """Docker containerization for ML applications"""

    def __init__(self, project_dir: str = "ml_project"):
        self.project_dir = project_dir

        # Create project structure
        os.makedirs(f"{project_dir}/src", exist_ok=True)
        os.makedirs(f"{project_dir}/models", exist_ok=True)
        os.makedirs(f"{project_dir}/data", exist_ok=True)
        os.makedirs(f"{project_dir}/tests", exist_ok=True)

    def create_dockerfile(self, python_version: str = "3.9", requirements: List[str] = None) -> str:
        """Create Dockerfile for ML application"""

        print("\\n🐳 Creating Dockerfile for ML application")
        print("-" * 40)

        requirements = requirements or [
            'scikit-learn>=1.0.0',
            'pandas>=1.5.0',
            'numpy>=1.21.0',
            'fastapi>=0.100.0',
            'uvicorn>=0.20.0',
            'pydantic>=2.0.0',
            'joblib>=1.3.0',
            'mlflow>=2.0.0',
            'pytest>=7.0.0',
            'gunicorn>=21.0.0'
        ]

        dockerfile_content = f'''FROM python:{python_version}-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ ./src/
COPY models/ ./models/

# Create non-root user
RUN useradd --create-home --shell /bin/bash app \\
    && chown -R app:app /app
USER app

# Expose port for API
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
'''

        requirements_content = '\\n'.join(requirements)

        # Write files
        with open(f"{self.project_dir}/Dockerfile", 'w') as f:
            f.write(dockerfile_content)

        with open(f"{self.project_dir}/requirements.txt", 'w') as f:
            f.write(requirements_content)

        print("✅ Created Dockerfile and requirements.txt")
        return dockerfile_content

    def create_docker_compose(self, services: Dict[str, Dict] = None) -> str:
        """Create docker-compose.yml for ML services"""

        print("\\n🔗 Creating docker-compose.yml")
        print("-" * 30)

        services = services or {
            'ml-api': {
                'build': '.',
                'ports': ['8000:8000'],
                'volumes': ['./models:/app/models'],
                'environment': ['MODEL_PATH=/app/models/latest_model.pkl'],
                'depends_on': ['mlflow']
            },
            'mlflow': {
                'image': 'ghcr.io/mlflow/mlflow:latest',
                'ports': ['5000:5000'],
                'volumes': ['./mlruns:/mlruns'],
                'environment': [
                    'MLFLOW_TRACKING_URI=http://localhost:5000',
                    'MLFLOW_ARTIFACT_ROOT=/mlruns'
                ]
            },
            'postgres': {
                'image': 'postgres:13',
                'ports': ['5432:5432'],
                'environment': [
                    'POSTGRES_DB=mlflow',
                    'POSTGRES_USER=mlflow',
                    'POSTGRES_PASSWORD=password'
                ],
                'volumes': ['./postgres_data:/var/lib/postgresql/data']
            }
        }

        compose_content = '''version: '3.8'

services:
'''

        for service_name, service_config in services.items():
            compose_content += f'''  {service_name}:
    {self._format_service_config(service_config)}
'''

        # Write file
        with open(f"{self.project_dir}/docker-compose.yml", 'w') as f:
            f.write(compose_content)

        print("✅ Created docker-compose.yml")
        return compose_content

    def _format_service_config(self, config: Dict) -> str:
        """Format service configuration for docker-compose"""
        lines = []

        for key, value in config.items():
            if isinstance(value, list):
                lines.append(f'    {key}:')
                for item in value:
                    lines.append(f'      - {item}')
            else:
                lines.append(f'    {key}: {value}')

        return '\\n'.join(lines)

    def create_fastapi_app(self, model_path: str = "/app/models/latest_model.pkl") -> str:
        """Create FastAPI application for model serving"""

        print("\\n🚀 Creating FastAPI application")
        print("-" * 30)

        app_content = f'''from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
from typing import List

app = FastAPI(
    title="ML Model API",
    description="Production ML model serving API",
    version="1.0.0"
)

# Load model
MODEL_PATH = os.getenv("MODEL_PATH", "{model_path}")
try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded from {{MODEL_PATH}}")
except Exception as e:
    print(f"❌ Error loading model: {{e}}")
    model = None

# Request/Response models
class PredictionRequest(BaseModel):
    features: List[List[float]]

class PredictionResponse(BaseModel):
    predictions: List[float]
    model_version: str = "1.0.0"

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        timestamp=str(pd.Timestamp.now())
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert to numpy array
        features = np.array(request.features)

        # Make predictions
        predictions = model.predict(features).tolist()

        return PredictionResponse(
            predictions=predictions,
            model_version="1.0.0"
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {{str(e)}}")

@app.get("/")
async def root():
    """Root endpoint"""
    return {{"message": "ML Model API is running!"}}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''

        # Write file
        with open(f"{self.project_dir}/src/main.py", 'w') as f:
            f.write(app_content)

        print("✅ Created FastAPI application")
        return app_content

    def create_deployment_script(self) -> str:
        """Create deployment script"""

        print("\\n📜 Creating deployment script")
        print("-" * 30)

        script_content = '''#!/bin/bash

# ML Model Deployment Script

echo "🚀 Starting ML Model Deployment"
echo "================================"

# Set variables
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${PROJECT_DIR}/models/latest_model.pkl"
DOCKER_IMAGE="ml-model-api:latest"

echo "📁 Project directory: $PROJECT_DIR"
echo "🤖 Model path: $MODEL_PATH"

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Model file not found at $MODEL_PATH"
    echo "   Please train and save a model first"
    exit 1
fi

# Build Docker image
echo "🐳 Building Docker image..."
docker build -t $DOCKER_IMAGE $PROJECT_DIR

if [ $? -ne 0 ]; then
    echo "❌ Docker build failed"
    exit 1
fi

# Stop existing containers
echo "🛑 Stopping existing containers..."
docker-compose down

# Start services
echo "🚀 Starting ML services..."
docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to start..."
sleep 10

# Health check
echo "🏥 Performing health check..."
HEALTH_STATUS=$(curl -s http://localhost:8000/health | jq -r '.status' 2>/dev/null || echo "error")

if [ "$HEALTH_STATUS" = "healthy" ]; then
    echo "✅ Deployment successful!"
    echo ""
    echo "🌐 API available at: http://localhost:8000"
    echo "📊 MLflow UI at: http://localhost:5000"
    echo "🗄️  Database at: localhost:5432"
    echo ""
    echo "📋 Available endpoints:"
    echo "   GET  /health     - Health check"
    echo "   POST /predict    - Make predictions"
    echo "   GET  /           - API info"
else
    echo "❌ Health check failed"
    echo "   Check container logs: docker-compose logs"
    exit 1
fi
'''

        # Write file
        with open(f"{self.project_dir}/deploy.sh", 'w') as f:
            f.write(script_content)

        # Make executable
        os.chmod(f"{self.project_dir}/deploy.sh", 0o755)

        print("✅ Created deployment script")
        return script_content


# 4. COMPREHENSIVE ML INFRASTRUCTURE DEMONSTRATION

class MLInfrastructureDemonstrator:
    """Comprehensive ML infrastructure demonstration"""

    def __init__(self):
        self.tracking_dir = "demo_mlruns"
        self.registry_dir = "demo_model_registry"
        self.project_dir = "demo_ml_project"

        # Initialize systems
        self.experiment_tracker = ExperimentTracker(self.tracking_dir)
        self.model_registry = ModelRegistry(self.registry_dir)
        self.docker_manager = MLDockerManager(self.project_dir)

    def demonstrate_experiment_tracking(self) -> Dict[str, Any]:
        """Demonstrate experiment tracking"""

        print("\\n🧪 EXPERIMENT TRACKING DEMONSTRATION")
        print("=" * 40)

        # Create experiment
        exp_id = self.experiment_tracker.create_experiment(
            "Model Comparison Study",
            "Comparing different ML algorithms for classification"
        )

        # Run multiple experiments
        run_results = {}

        algorithms = ['Random Forest', 'SVM', 'Logistic Regression']
        parameters = [
            {'n_estimators': 100, 'max_depth': 10},
            {'C': 1.0, 'kernel': 'rbf'},
            {'C': 1.0, 'max_iter': 1000}
        ]

        for algo, params in zip(algorithms, parameters):
            print(f"\\n🔬 Running experiment: {algo}")

            # Start run
            run_id = self.experiment_tracker.start_run(f"{algo.lower().replace(' ', '_')}_run", exp_id)

            # Log parameters
            for param_name, param_value in params.items():
                self.experiment_tracker.log_parameter(run_id, param_name, param_value)

            # Simulate training (generate sample data and train model)
            from sklearn.datasets import make_classification
            X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # Train model based on algorithm
            if algo == 'Random Forest':
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(**params, random_state=42)
            elif algo == 'SVM':
                from sklearn.svm import SVC
                model = SVC(**params, probability=True, random_state=42)
            elif algo == 'Logistic Regression':
                from sklearn.linear_model import LogisticRegression
                model = LogisticRegression(**params, random_state=42)

            model.fit(X_train, y_train)

            # Evaluate model
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')

            # Log metrics
            self.experiment_tracker.log_metric(run_id, 'accuracy', accuracy)
            self.experiment_tracker.log_metric(run_id, 'f1_score', f1)

            # Log model artifact (save model)
            model_file = f"{self.tracking_dir}/artifacts/{run_id}/model.pkl"
            os.makedirs(os.path.dirname(model_file), exist_ok=True)
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)

            self.experiment_tracker.log_artifact(run_id, model_file, 'model.pkl')

            # End run
            self.experiment_tracker.end_run(run_id)

            run_results[algo] = {
                'accuracy': accuracy,
                'f1_score': f1,
                'run_id': run_id
            }

        # Compare experiments
        comparison_df = self.experiment_tracker.compare_runs(exp_id, 'accuracy')

        return {
            'experiment_id': exp_id,
            'run_results': run_results,
            'comparison': comparison_df
        }

    def demonstrate_model_registry(self) -> Dict[str, Any]:
        """Demonstrate model registry"""

        print("\\n📋 MODEL REGISTRY DEMONSTRATION")
        print("=" * 35)

        # Train a model to register
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Register model
        model_id = self.model_registry.register_model(
            "Customer Churn Classifier",
            model,
            "Random Forest model for customer churn prediction",
            "sklearn",
            {"algorithm": "RandomForest", "features": 20, "accuracy": 0.85}
        )

        # Create new version
        model_v2 = RandomForestClassifier(n_estimators=200, random_state=42)
        model_v2.fit(X_train, y_train)

        version = self.model_registry.create_model_version(
            model_id, model_v2, "2.0.0", "Improved version with more trees"
        )

        # Promote to production
        self.model_registry.promote_model(model_id, version, "Production")

        # Load model for inference
        loaded_model = self.model_registry.load_model(model_id, version)
        test_predictions = loaded_model.predict(X_test[:5])

        # List all models
        models_df = self.model_registry.list_models()

        return {
            'model_id': model_id,
            'version': version,
            'loaded_model': loaded_model,
            'test_predictions': test_predictions,
            'models_list': models_df
        }

    def demonstrate_docker_containerization(self) -> Dict[str, Any]:
        """Demonstrate Docker containerization"""

        print("\\n🐳 DOCKER CONTAINERIZATION DEMONSTRATION")
        print("=" * 45)

        # Create Dockerfile
        dockerfile = self.docker_manager.create_dockerfile()

        # Create docker-compose
        compose = self.docker_manager.create_docker_compose()

        # Create FastAPI app
        fastapi_app = self.docker_manager.create_fastapi_app()

        # Create deployment script
        deploy_script = self.docker_manager.create_deployment_script()

        # Generate sample model for container
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Save model for container
        model_file = f"{self.project_dir}/models/latest_model.pkl"
        os.makedirs(os.path.dirname(model_file), exist_ok=True)
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)

        print(f"✅ Created sample model for container: {model_file}")

        return {
            'dockerfile': dockerfile,
            'docker_compose': compose,
            'fastapi_app': fastapi_app,
            'deploy_script': deploy_script,
            'project_structure': os.listdir(self.project_dir)
        }

    def run_comprehensive_infrastructure_demo(self) -> Dict[str, Any]:
        """Run comprehensive ML infrastructure demonstration"""

        print("\\n🏗️  COMPREHENSIVE ML INFRASTRUCTURE DEMONSTRATION")
        print("=" * 55)

        results = {}

        # Experiment Tracking
        print("\\n1. EXPERIMENT TRACKING:")
        tracking_results = self.demonstrate_experiment_tracking()
        results['experiment_tracking'] = tracking_results

        # Model Registry
        print("\\n2. MODEL REGISTRY:")
        registry_results = self.demonstrate_model_registry()
        results['model_registry'] = registry_results

        # Docker Containerization
        print("\\n3. DOCKER CONTAINERIZATION:")
        docker_results = self.demonstrate_docker_containerization()
        results['docker'] = docker_results

        # Summary
        print("\\n📊 ML INFRASTRUCTURE SUMMARY")
        print("-" * 30)

        print("\\nComponent\\t\\tStatus\\t\\tKey Features")
        print("-" * 50)

        infrastructure_components = [
            ("Experiment Tracking", "✅ Active", "Parameter/metric logging, artifact storage"),
            ("Model Registry", "✅ Active", "Version control, model promotion, metadata"),
            ("Docker Setup", "✅ Ready", "Containerization, API serving, orchestration")
        ]

        for component, status, features in infrastructure_components:
            print(f"{component"20"}\\t{status"10"}\\t{features}")

        print("\\n🚀 ML INFRASTRUCTURE READY FOR PRODUCTION!")

        return results


# 5. MAIN DEMONSTRATION

def main():
    """Run complete ML infrastructure demonstration"""

    print("🏗️  ML INFRASTRUCTURE: EXPERIMENT TRACKING, MODEL REGISTRY & DOCKER")
    print("=" * 70)

    # Initialize demonstrator
    demonstrator = MLInfrastructureDemonstrator()

    # Run comprehensive demonstration
    results = demonstrator.run_comprehensive_infrastructure_demo()

    print("\\n✅ ML Infrastructure demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Built comprehensive experiment tracking system")
    print("• Implemented model registry with versioning")
    print("• Created Docker containerization for ML applications")
    print("• Developed production-ready ML infrastructure")
    print("• Understood MLOps best practices")

    print("\\n🚀 Infrastructure Capabilities Demonstrated:")
    print("• Experiment Tracking: Systematic ML experiment management")
    print("• Model Registry: Centralized model storage and versioning")
    print("• Containerization: Scalable ML application deployment")
    print("• API Serving: Production model inference endpoints")
    print("• Orchestration: Multi-service ML platform setup")

    print("\\n🎯 Production-Ready Features:")
    print("• Automated experiment logging and comparison")
    print("• Model lifecycle management and promotion")
    print("• Containerized ML applications with health checks")
    print("• Scalable deployment with docker-compose")
    print("• Production-grade API with FastAPI")

    print("\\n📚 Next Steps in MLOps Journey:")
    print("• Deployment patterns and model serving")
    print("• Batch vs real-time inference strategies")
    print("• Cloud deployment (AWS/GCP)")
    print("• Production monitoring and drift detection")
    print("• CI/CD pipelines for ML systems")


if __name__ == "__main__":
    main()
