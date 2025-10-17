"""
Deployment Patterns: Model Serving, Inference Strategies, and Cloud Deployment
Comprehensive deployment patterns for production ML systems
"""

import os
import json
import time
import asyncio
import threading
from typing import Dict, List, Any, Optional, Callable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


# 1. MODEL SERVING FRAMEWORK

class ModelServer:
    """Base model serving framework"""

    def __init__(self, model: Any, model_name: str = "model", version: str = "1.0.0"):
        self.model = model
        self.model_name = model_name
        self.version = version
        self.request_count = 0
        self.response_times = []
        self.errors = []

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Make predictions with monitoring"""

        start_time = time.time()

        try:
            # Make prediction
            predictions = self.model.predict(features)

            # Record metrics
            response_time = time.time() - start_time
            self.request_count += 1
            self.response_times.append(response_time)

            print(f"✅ Prediction {self.request_count}: {response_time".4f"}s")
            return predictions

        except Exception as e:
            error_time = time.time() - start_time
            self.errors.append({
                'error': str(e),
                'timestamp': time.time(),
                'response_time': error_time
            })

            print(f"❌ Prediction error: {e}")
            raise e

    def get_metrics(self) -> Dict[str, Any]:
        """Get server performance metrics"""

        if not self.response_times:
            return {'request_count': 0, 'avg_response_time': 0, 'error_rate': 0}

        return {
            'request_count': self.request_count,
            'avg_response_time': np.mean(self.response_times),
            'median_response_time': np.median(self.response_times),
            'p95_response_time': np.percentile(self.response_times, 95),
            'error_rate': len(self.errors) / max(self.request_count, 1),
            'error_count': len(self.errors)
        }


class BatchInferenceServer(ModelServer):
    """Server for batch inference workloads"""

    def __init__(self, model: Any, batch_size: int = 1000, model_name: str = "batch_model"):
        super().__init__(model, model_name)
        self.batch_size = batch_size
        self.batch_processing_times = []

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Process data in batches"""

        print(f"\\n📦 Processing batch inference ({len(features)} samples)")
        print("-" * 50)

        all_predictions = []
        total_start_time = time.time()

        # Process in batches
        for i in range(0, len(features), self.batch_size):
            batch_start = i
            batch_end = min(i + self.batch_size, len(features))
            batch_features = features[batch_start:batch_end]

            print(f"Processing batch {i//self.batch_size + 1}: {len(batch_features)} samples")

            batch_predictions = self.predict(batch_features)
            all_predictions.extend(batch_predictions)

            # Small delay to simulate real-world conditions
            time.sleep(0.01)

        total_time = time.time() - total_start_time
        self.batch_processing_times.append(total_time)

        throughput = len(features) / total_time
        print(f"✅ Batch processing complete: {throughput".1f"} samples/second")

        return np.array(all_predictions)

    def optimize_batch_size(self, test_features: np.ndarray, target_latency: float = 1.0) -> int:
        """Find optimal batch size for target latency"""

        print(f"\\n⚡ Optimizing batch size for {target_latency}s target latency")
        print("-" * 60)

        batch_sizes = [100, 500, 1000, 2000, 5000]
        results = {}

        for batch_size in batch_sizes:
            self.batch_size = batch_size

            # Measure processing time for this batch size
            start_time = time.time()
            _ = self.predict_batch(test_features[:min(1000, len(test_features))])
            processing_time = time.time() - start_time

            avg_latency = processing_time / min(1000, len(test_features)) * batch_size
            throughput = batch_size / processing_time

            results[batch_size] = {
                'avg_latency': avg_latency,
                'throughput': throughput,
                'processing_time': processing_time
            }

            print(f"Batch size {batch_size"4"}: {avg_latency".4f"}s latency, {throughput".1f"} samples/s")

        # Find optimal batch size
        optimal_batch = min(results.keys(),
                          key=lambda x: abs(results[x]['avg_latency'] - target_latency))

        print(f"\\n🎯 Optimal batch size: {optimal_batch}")
        self.batch_size = optimal_batch

        return optimal_batch


class RealTimeInferenceServer(ModelServer):
    """Server for real-time inference workloads"""

    def __init__(self, model: Any, max_concurrent_requests: int = 10, model_name: str = "realtime_model"):
        super().__init__(model, model_name)
        self.max_concurrent_requests = max_concurrent_requests
        self.active_requests = 0
        self.request_queue = []
        self.queue_lock = threading.Lock()

    def predict_async(self, features: np.ndarray, request_id: str = None) -> Dict[str, Any]:
        """Make asynchronous prediction"""

        with self.queue_lock:
            if self.active_requests >= self.max_concurrent_requests:
                # Queue the request
                future_result = {
                    'status': 'queued',
                    'request_id': request_id or f"req_{self.request_count}",
                    'queue_position': len(self.request_queue)
                }
                self.request_queue.append((features, future_result))
                print(f"📋 Queued request: {future_result['request_id']}")
                return future_result

            # Process immediately
            self.active_requests += 1

        try:
            # Make prediction
            predictions = self.predict(features)

            return {
                'status': 'completed',
                'predictions': predictions.tolist(),
                'response_time': self.response_times[-1] if self.response_times else 0,
                'request_id': request_id or f"req_{self.request_count}"
            }

        finally:
            with self.queue_lock:
                self.active_requests -= 1
                # Process queued requests
                if self.request_queue:
                    queued_features, queued_result = self.request_queue.pop(0)
                    self._process_queued_request(queued_features, queued_result)

    def _process_queued_request(self, features: np.ndarray, result_dict: Dict):
        """Process a queued request"""

        try:
            predictions = self.predict(features)
            result_dict.update({
                'status': 'completed',
                'predictions': predictions.tolist(),
                'response_time': self.response_times[-1] if self.response_times else 0
            })
            print(f"✅ Processed queued request: {result_dict['request_id']}")
        except Exception as e:
            result_dict.update({
                'status': 'error',
                'error': str(e)
            })
            print(f"❌ Queued request error: {e}")


# 2. FASTAPI MODEL SERVING

class FastAPIModelServer:
    """FastAPI-based model serving implementation"""

    def __init__(self, model: Any, model_name: str = "ml_model"):
        self.model = model
        self.model_name = model_name
        self.app = self._create_fastapi_app()

    def _create_fastapi_app(self):
        """Create FastAPI application"""

        try:
            from fastapi import FastAPI, HTTPException
            from pydantic import BaseModel
            import uvicorn

            app = FastAPI(
                title=f"{self.model_name} API",
                description="Production ML model serving API",
                version="1.0.0"
            )

            # Request/Response models
            class PredictionRequest(BaseModel):
                features: List[List[float]]
                request_id: Optional[str] = None

            class PredictionResponse(BaseModel):
                predictions: List[float]
                model_version: str = "1.0.0"
                request_id: Optional[str] = None
                processing_time: float

            class HealthResponse(BaseModel):
                status: str
                model_loaded: bool
                timestamp: str
                metrics: Dict[str, Any]

            # Global server instance for metrics
            server = ModelServer(self.model, self.model_name)

            @app.get("/health", response_model=HealthResponse)
            async def health_check():
                """Health check endpoint"""
                return HealthResponse(
                    status="healthy",
                    model_loaded=self.model is not None,
                    timestamp=str(pd.Timestamp.now()),
                    metrics=server.get_metrics()
                )

            @app.post("/predict", response_model=PredictionResponse)
            async def predict(request: PredictionRequest):
                """Make predictions"""
                if self.model is None:
                    raise HTTPException(status_code=503, detail="Model not loaded")

                try:
                    import time
                    start_time = time.time()

                    # Convert to numpy array
                    features = np.array(request.features)

                    # Make predictions
                    predictions = server.predict(features)

                    processing_time = time.time() - start_time

                    return PredictionResponse(
                        predictions=predictions.tolist(),
                        model_version="1.0.0",
                        request_id=request.request_id,
                        processing_time=processing_time
                    )

                except Exception as e:
                    raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

            @app.get("/metrics")
            async def get_metrics():
                """Get server metrics"""
                return server.get_metrics()

            @app.get("/")
            async def root():
                """Root endpoint"""
                return {"message": f"{self.model_name} API is running!"}

            return app

        except ImportError:
            print("❌ FastAPI not installed. Install with: pip install fastapi uvicorn")
            return None

    def run_server(self, host: str = "127.0.0.1", port: int = 8000):
        """Run the FastAPI server"""

        if self.app is None:
            print("❌ Cannot run server - FastAPI not available")
            return

        print(f"\\n🚀 Starting {self.model_name} API server")
        print(f"📡 Host: {host}")
        print(f"🔌 Port: {port}")
        print(f"🔗 API docs: http://{host}:{port}/docs")
        print("-" * 50)

        # Run server (this would normally be done with uvicorn)
        print("✅ Server ready! (In production, run with: uvicorn main:app --host 0.0.0.0 --port 8000)")

        # For demo, just show the endpoints
        print("\\n📋 Available endpoints:")
        print("  GET  /           - API information")
        print("  GET  /health     - Health check with metrics")
        print("  POST /predict    - Make predictions")
        print("  GET  /metrics    - Server performance metrics")
        print("  GET  /docs       - Interactive API documentation")


# 3. CLOUD DEPLOYMENT FRAMEWORK

class CloudDeploymentManager:
    """Framework for cloud deployment (AWS/GCP simulation)"""

    def __init__(self, cloud_provider: str = "aws"):
        self.cloud_provider = cloud_provider.lower()
        self.deployment_configs = {}

    def create_aws_deployment_config(self, service_name: str, model_path: str) -> Dict[str, Any]:
        """Create AWS deployment configuration"""

        print(f"\\n☁️  Creating AWS deployment config for {service_name}")
        print("-" * 50)

        config = {
            'service_name': service_name,
            'cloud_provider': 'aws',
            'region': 'us-east-1',
            'deployment_type': 'serverless',  # Lambda or ECS

            # Lambda configuration
            'lambda_config': {
                'runtime': 'python3.9',
                'memory': 1024,
                'timeout': 300,
                'environment_variables': {
                    'MODEL_PATH': model_path,
                    'LOG_LEVEL': 'INFO'
                }
            },

            # API Gateway configuration
            'api_gateway': {
                'name': f'{service_name}-api',
                'description': f'API for {service_name} ML model',
                'stage_name': 'prod'
            },

            # CloudWatch monitoring
            'monitoring': {
                'log_group': f'/aws/lambda/{service_name}',
                'alarm_name': f'{service_name}-error-rate',
                'alarm_threshold': 5  # 5% error rate
            }
        }

        self.deployment_configs[service_name] = config

        print("✅ AWS deployment configuration created")
        print(f"   Lambda function: {config['lambda_config']['memory']}MB memory")
        print(f"   Timeout: {config['lambda_config']['timeout']}s")
        print(f"   API Gateway stage: {config['api_gateway']['stage_name']}")

        return config

    def create_gcp_deployment_config(self, service_name: str, model_path: str) -> Dict[str, Any]:
        """Create GCP deployment configuration"""

        print(f"\\n☁️  Creating GCP deployment config for {service_name}")
        print("-" * 50)

        config = {
            'service_name': service_name,
            'cloud_provider': 'gcp',
            'region': 'us-central1',
            'deployment_type': 'cloud_run',  # Cloud Run or AI Platform

            # Cloud Run configuration
            'cloud_run': {
                'memory': '1Gi',
                'cpu': '1',
                'timeout': '300s',
                'concurrency': 80,
                'environment_variables': {
                    'MODEL_PATH': model_path,
                    'LOG_LEVEL': 'INFO'
                }
            },

            # Cloud Endpoints configuration
            'api_config': {
                'name': f'{service_name}-api.endpoints.{service_name}.cloud.goog',
                'title': f'{service_name} API',
                'description': f'API for {service_name} ML model'
            },

            # Stackdriver monitoring
            'monitoring': {
                'log_name': f'{service_name}-logs',
                'metric_name': f'{service_name}-latency',
                'alert_policy': f'{service_name}-high-latency'
            }
        }

        self.deployment_configs[service_name] = config

        print("✅ GCP deployment configuration created")
        print(f"   Cloud Run: {config['cloud_run']['memory']} memory")
        print(f"   Concurrency: {config['cloud_run']['concurrency']}")
        print(f"   API: {config['api_config']['name']}")

        return config

    def create_deployment_script(self, service_name: str) -> str:
        """Create cloud deployment script"""

        print(f"\\n📜 Creating {self.cloud_provider.upper()} deployment script")
        print("-" * 60)

        if self.cloud_provider == 'aws':
            script_content = self._create_aws_deployment_script(service_name)
        elif self.cloud_provider == 'gcp':
            script_content = self._create_gcp_deployment_script(service_name)
        else:
            script_content = "# Unsupported cloud provider"

        # Write deployment script
        script_file = f"deploy_{self.cloud_provider}_{service_name}.sh"
        with open(script_file, 'w') as f:
            f.write(script_content)

        os.chmod(script_file, 0o755)
        print(f"✅ Created deployment script: {script_file}")

        return script_content

    def _create_aws_deployment_script(self, service_name: str) -> str:
        """Create AWS deployment script"""

        return f'''#!/bin/bash

# AWS ML Model Deployment Script

SERVICE_NAME="{service_name}"
REGION="us-east-1"
MODEL_PATH="models/latest_model.pkl"

echo "🚀 Deploying {service_name} to AWS"
echo "=================================="

# Check AWS CLI
if ! command -v aws &> /dev/null; then
    echo "❌ AWS CLI not installed"
    exit 1
fi

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Model file not found: $MODEL_PATH"
    exit 1
fi

echo "📦 Packaging model and code..."
# Create deployment package
zip -r deployment.zip src/ models/ requirements.txt

echo "☁️  Creating IAM role..."
# Create IAM role for Lambda
aws iam create-role \\
    --role-name {service_name}-lambda-role \\
    --assume-role-policy-document '{{"Version": "2012-10-17", "Statement": [{{"Effect": "Allow", "Principal": {{"Service": "lambda.amazonaws.com"}}, "Action": "sts:AssumeRole"}}]}}' \\
    --region $REGION

echo "🔧 Creating Lambda function..."
# Create Lambda function
aws lambda create-function \\
    --function-name {service_name} \\
    --runtime python3.9 \\
    --role arn:aws:iam::{service_name}-lambda-role \\
    --handler src.main.predict \\
    --zip-file fileb://deployment.zip \\
    --environment Variables="{{MODEL_PATH=$MODEL_PATH}}" \\
    --memory-size 1024 \\
    --timeout 300 \\
    --region $REGION

echo "🌐 Creating API Gateway..."
# Create API Gateway
aws apigateway create-rest-api \\
    --name {service_name}-api \\
    --description "API for {service_name} ML model" \\
    --region $REGION

echo "✅ AWS deployment complete!"
echo ""
echo "🔗 API endpoints will be available at:"
echo "   https://{{api-id}}.execute-api.$REGION.amazonaws.com/prod/predict"
'''

    def _create_gcp_deployment_script(self, service_name: str) -> str:
        """Create GCP deployment script"""

        return f'''#!/bin/bash

# GCP ML Model Deployment Script

SERVICE_NAME="{service_name}"
REGION="us-central1"
MODEL_PATH="models/latest_model.pkl"

echo "🚀 Deploying {service_name} to GCP"
echo "=================================="

# Check GCP CLI
if ! command -v gcloud &> /dev/null; then
    echo "❌ Google Cloud CLI not installed"
    exit 1
fi

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Model file not found: $MODEL_PATH"
    exit 1
fi

echo "🔐 Authenticating with GCP..."
# Authenticate (assumes gcloud auth login already done)
gcloud auth list

echo "🐳 Building container image..."
# Build container image
gcloud builds submit \\
    --tag gcr.io/$GOOGLE_CLOUD_PROJECT/{service_name}:latest \\
    --project=$GOOGLE_CLOUD_PROJECT

echo "🚢 Deploying to Cloud Run..."
# Deploy to Cloud Run
gcloud run deploy {service_name} \\
    --image gcr.io/$GOOGLE_CLOUD_PROJECT/{service_name}:latest \\
    --platform managed \\
    --region $REGION \\
    --memory 1Gi \\
    --cpu 1 \\
    --timeout 300 \\
    --concurrency 80 \\
    --set-env-vars MODEL_PATH=$MODEL_PATH \\
    --allow-unauthenticated

echo "✅ GCP deployment complete!"
echo ""
echo "🔗 Service URL will be available at:"
echo "   https://{service_name}-{{hash}}-$REGION.a.run.app"
'''


# 4. INFERENCE STRATEGY COMPARISON

class InferenceStrategyComparator:
    """Compare batch vs real-time inference strategies"""

    def __init__(self, model: Any):
        self.model = model
        self.batch_server = BatchInferenceServer(model)
        self.realtime_server = RealTimeInferenceServer(model)

    def simulate_workload(self, n_requests: int = 1000, batch_size: int = 100) -> Dict[str, Any]:
        """Simulate different workload patterns"""

        print(f"\\n⚡ Simulating inference workload ({n_requests} requests)")
        print("-" * 60)

        # Generate test data
        X_test = np.random.randn(n_requests, 20)

        results = {
            'batch_inference': {},
            'realtime_inference': {},
            'comparison': {}
        }

        # Test batch inference
        print("\\n📦 Testing Batch Inference:")
        start_time = time.time()
        batch_predictions = self.batch_server.predict_batch(X_test)
        batch_time = time.time() - start_time

        results['batch_inference'] = {
            'total_time': batch_time,
            'throughput': n_requests / batch_time,
            'avg_latency': batch_time / n_requests,
            'predictions': len(batch_predictions)
        }

        print(f"  Total time: {batch_time".2f"}s")
        print(f"  Throughput: {results['batch_inference']['throughput']".1f"} req/s")
        print(f"  Avg latency: {results['batch_inference']['avg_latency']".4f"}s")

        # Test real-time inference (simulated concurrent requests)
        print("\\n⚡ Testing Real-Time Inference:")
        start_time = time.time()

        # Simulate concurrent requests
        concurrent_requests = 10
        request_batch_size = n_requests // concurrent_requests

        def process_requests(start_idx: int, end_idx: int):
            for i in range(start_idx, min(end_idx, n_requests)):
                _ = self.realtime_server.predict(X_test[i:i+1])

        # Start concurrent processing
        threads = []
        for i in range(concurrent_requests):
            start_idx = i * request_batch_size
            end_idx = (i + 1) * request_batch_size
            thread = threading.Thread(target=process_requests, args=(start_idx, end_idx))
            threads.append(thread)
            thread.start()

        # Wait for completion
        for thread in threads:
            thread.join()

        realtime_time = time.time() - start_time

        results['realtime_inference'] = {
            'total_time': realtime_time,
            'throughput': n_requests / realtime_time,
            'avg_latency': np.mean(self.realtime_server.response_times),
            'max_concurrent': self.realtime_server.max_concurrent_requests
        }

        print(f"  Total time: {realtime_time".2f"}s")
        print(f"  Throughput: {results['realtime_inference']['throughput']".1f"} req/s")
        print(f"  Avg latency: {results['realtime_inference']['avg_latency']".4f"}s")

        # Comparison analysis
        results['comparison'] = self._compare_strategies(results)

        return results

    def _compare_strategies(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare batch vs real-time strategies"""

        batch = results['batch_inference']
        realtime = results['realtime_inference']

        comparison = {
            'throughput_ratio': realtime['throughput'] / batch['throughput'],
            'latency_ratio': realtime['avg_latency'] / batch['avg_latency'],
            'recommended_strategy': 'batch' if batch['throughput'] > realtime['throughput'] else 'realtime'
        }

        print("\\n⚖️  STRATEGY COMPARISON")
        print("-" * 25)

        print(f"Batch throughput: {batch['throughput']".1f"} req/s")
        print(f"Real-time throughput: {realtime['throughput']".1f"} req/s")
        print(f"Throughput ratio (RT/Batch): {comparison['throughput_ratio']".2f"}")

        print(f"\\nBatch avg latency: {batch['avg_latency']".4f"}s")
        print(f"Real-time avg latency: {realtime['avg_latency']".4f"}s")
        print(f"Latency ratio (RT/Batch): {comparison['latency_ratio']".2f"}")

        print(f"\\n🎯 Recommended strategy: {comparison['recommended_strategy'].upper()}")

        return comparison


# 5. COMPREHENSIVE DEPLOYMENT DEMONSTRATION

class DeploymentDemonstrator:
    """Comprehensive deployment patterns demonstration"""

    def __init__(self):
        # Train a sample model for demonstration
        self.model = self._create_sample_model()

    def _create_sample_model(self) -> Any:
        """Create and train a sample model"""

        print("\\n🤖 Creating sample model for deployment demo")
        print("-" * 45)

        # Generate sample data
        X, y = make_classification(n_samples=2000, n_features=20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"✅ Model trained with accuracy: {accuracy".4f"}")

        return model

    def demonstrate_model_serving(self) -> Dict[str, Any]:
        """Demonstrate model serving patterns"""

        print("\\n🚀 MODEL SERVING DEMONSTRATION")
        print("=" * 35)

        results = {}

        # Batch inference server
        print("\\n📦 Batch Inference Server:")
        batch_server = BatchInferenceServer(self.model, batch_size=500)

        # Test data for batch processing
        test_data = np.random.randn(1000, 20)
        batch_predictions = batch_server.predict_batch(test_data)

        results['batch_server'] = {
            'predictions': len(batch_predictions),
            'metrics': batch_server.get_metrics()
        }

        # Real-time inference server
        print("\\n⚡ Real-Time Inference Server:")
        realtime_server = RealTimeInferenceServer(self.model, max_concurrent_requests=5)

        # Simulate real-time requests
        for i in range(10):
            request_data = np.random.randn(1, 20)
            result = realtime_server.predict_async(request_data, f"req_{i}")
            print(f"Request {i}: {result['status']}")

        results['realtime_server'] = {
            'metrics': realtime_server.get_metrics(),
            'active_requests': realtime_server.active_requests
        }

        return results

    def demonstrate_fastapi_serving(self) -> Dict[str, Any]:
        """Demonstrate FastAPI model serving"""

        print("\\n🌐 FASTAPI MODEL SERVING DEMONSTRATION")
        print("=" * 45)

        # Create FastAPI server
        api_server = FastAPIModelServer(self.model, "Demo ML Model")

        # Run server (demo mode)
        api_server.run_server()

        return {
            'api_server': api_server,
            'endpoints': [
                'GET / - API information',
                'GET /health - Health check with metrics',
                'POST /predict - Make predictions',
                'GET /metrics - Server performance metrics'
            ]
        }

    def demonstrate_cloud_deployment(self) -> Dict[str, Any]:
        """Demonstrate cloud deployment"""

        print("\\n☁️  CLOUD DEPLOYMENT DEMONSTRATION")
        print("=" * 40)

        results = {}

        # AWS deployment
        print("\\n🏗️  AWS Deployment Setup:")
        aws_manager = CloudDeploymentManager("aws")
        aws_config = aws_manager.create_aws_deployment_config("ml-model-service", "/app/models/model.pkl")
        aws_script = aws_manager.create_deployment_script("ml-model-service")

        results['aws'] = {
            'config': aws_config,
            'script': aws_script,
            'service_name': aws_config['service_name']
        }

        # GCP deployment
        print("\\n🏗️  GCP Deployment Setup:")
        gcp_manager = CloudDeploymentManager("gcp")
        gcp_config = gcp_manager.create_gcp_deployment_config("ml-model-service", "/app/models/model.pkl")
        gcp_script = gcp_manager.create_deployment_script("ml-model-service")

        results['gcp'] = {
            'config': gcp_config,
            'script': gcp_script,
            'service_name': gcp_config['service_name']
        }

        # Deployment comparison
        print("\\n⚖️  DEPLOYMENT PROVIDER COMPARISON")
        print("-" * 40)

        print("Provider\\tService Type\\t\\tScaling\\t\\tCost Model")
        print("-" * 60)

        providers = [
            ("AWS Lambda", "Serverless", "Auto-scaling", "Pay per request"),
            ("GCP Cloud Run", "Container", "Auto-scaling", "Pay per use"),
            ("AWS ECS", "Container", "Manual scaling", "Pay per instance"),
            ("GCP AI Platform", "ML-specific", "Auto-scaling", "Pay per prediction")
        ]

        for provider, service_type, scaling, cost in providers:
            print(f"{provider"15"}\\t{service_type"12"}\\t{scaling"15"}\\t{cost}")

        return results

    def demonstrate_inference_strategies(self) -> Dict[str, Any]:
        """Demonstrate inference strategy comparison"""

        print("\\n⚡ INFERENCE STRATEGY COMPARISON")
        print("=" * 35)

        # Initialize comparator
        comparator = InferenceStrategyComparator(self.model)

        # Simulate workload
        workload_results = comparator.simulate_workload(n_requests=1000)

        # Optimize batch size
        test_features = np.random.randn(100, 20)
        optimal_batch_size = comparator.batch_server.optimize_batch_size(test_features, target_latency=0.1)

        return {
            'workload_comparison': workload_results,
            'optimal_batch_size': optimal_batch_size,
            'recommendations': workload_results['comparison']
        }

    def run_comprehensive_deployment_demo(self) -> Dict[str, Any]:
        """Run comprehensive deployment demonstration"""

        print("\\n🚀 COMPREHENSIVE DEPLOYMENT PATTERNS DEMONSTRATION")
        print("=" * 55)

        results = {}

        # Model Serving
        print("\\n1. MODEL SERVING PATTERNS:")
        serving_results = self.demonstrate_model_serving()
        results['serving'] = serving_results

        # FastAPI Serving
        print("\\n2. FASTAPI MODEL SERVING:")
        api_results = self.demonstrate_fastapi_serving()
        results['api'] = api_results

        # Cloud Deployment
        print("\\n3. CLOUD DEPLOYMENT:")
        cloud_results = self.demonstrate_cloud_deployment()
        results['cloud'] = cloud_results

        # Inference Strategies
        print("\\n4. INFERENCE STRATEGIES:")
        inference_results = self.demonstrate_inference_strategies()
        results['inference'] = inference_results

        # Summary
        print("\\n📊 DEPLOYMENT PATTERNS SUMMARY")
        print("-" * 35)

        print("\\nPattern\\t\\tBest For\\t\\tComplexity\\t\\tScalability")
        print("-" * 65)

        patterns = [
            ("Batch Inference", "Large datasets", "Low", "High throughput"),
            ("Real-time Inference", "Interactive apps", "Medium", "Low latency"),
            ("Serverless (Lambda)", "Variable load", "Medium", "Auto-scaling"),
            ("Container (Cloud Run)", "Consistent load", "High", "Flexible scaling")
        ]

        for pattern, best_for, complexity, scalability in patterns:
            print(f"{pattern"20"}\\t{best_for"15"}\\t{complexity"10"}\\t{scalability}")

        return results


# 6. MAIN DEMONSTRATION

def main():
    """Run complete deployment patterns demonstration"""

    print("🚀 DEPLOYMENT PATTERNS: MODEL SERVING, INFERENCE & CLOUD")
    print("=" * 60)

    # Initialize demonstrator
    demonstrator = DeploymentDemonstrator()

    # Run comprehensive demonstration
    results = demonstrator.run_comprehensive_deployment_demo()

    print("\\n✅ Deployment patterns demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered model serving patterns (batch vs real-time)")
    print("• Implemented FastAPI for production ML APIs")
    print("• Created cloud deployment configurations (AWS/GCP)")
    print("• Compared inference strategies and performance")
    print("• Understood production deployment best practices")

    print("\\n🚀 Deployment Capabilities Demonstrated:")
    print("• Batch Inference: High-throughput processing")
    print("• Real-time Inference: Low-latency predictions")
    print("• API Serving: RESTful model endpoints")
    print("• Cloud Deployment: Infrastructure as code")
    print("• Performance Optimization: Strategy selection")

    print("\\n🎯 Production-Ready Features:")
    print("• Comprehensive server metrics and monitoring")
    print("• Concurrent request handling and queuing")
    print("• Health checks and error handling")
    print("• Scalable deployment configurations")
    print("• Performance benchmarking and optimization")

    print("\\n📚 Next Steps in MLOps Journey:")
    print("• Production monitoring and drift detection")
    print("• CI/CD pipelines for ML systems")
    print("• Advanced model serving patterns")
    print("• Multi-model serving and A/B testing")
    print("• Edge deployment and mobile ML")


if __name__ == "__main__":
    main()
