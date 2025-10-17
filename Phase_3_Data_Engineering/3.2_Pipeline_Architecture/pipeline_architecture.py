"""
Pipeline Architecture: ETL vs ELT, Apache Airflow, and Docker
Comprehensive guide to data pipeline architecture and orchestration
"""

import os
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import numpy as np


# 1. ETL vs ELT FRAMEWORK

class ETLFramework:
    """ETL vs ELT implementation and comparison"""

    def __init__(self, data_dir: str = "pipeline_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.logger = self._setup_logging()

    def _setup_logging(self):
        """Set up logging for pipeline operations"""
        logger = logging.getLogger("ETL_Framework")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def generate_sample_data(self):
        """Generate sample data for ETL/ELT demonstration"""

        # Customer data
        customers_data = {
            'customer_id': range(1, 1001),
            'name': [f'Customer_{i}' for i in range(1, 1001)],
            'email': [f'customer{i}@example.com' for i in range(1, 1001)],
            'registration_date': pd.date_range('2022-01-01', periods=1000, freq='D'),
            'country': np.random.choice(['USA', 'Canada', 'UK', 'Germany', 'France'], 1000),
            'age': np.random.normal(35, 10, 1000).astype(int),
            'subscription_tier': np.random.choice(['Basic', 'Premium', 'VIP'], 1000, p=[0.6, 0.3, 0.1])
        }

        # Transaction data
        transactions_data = {
            'transaction_id': range(1, 5001),
            'customer_id': np.random.choice(range(1, 1001), 5000),
            'transaction_date': pd.date_range('2023-01-01', periods=5000, freq='H'),
            'amount': np.random.exponential(50, 5000),
            'category': np.random.choice(['Food', 'Transport', 'Entertainment', 'Shopping', 'Bills'], 5000),
            'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'Bank Transfer', 'Digital Wallet'], 5000)
        }

        # Product catalog
        products_data = {
            'product_id': range(1, 101),
            'product_name': [f'Product_{i}' for i in range(1, 101)],
            'category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports', 'Books'], 100),
            'price': np.random.uniform(10, 1000, 100),
            'stock_quantity': np.random.randint(0, 500, 100),
            'supplier': np.random.choice(['Supplier_A', 'Supplier_B', 'Supplier_C'], 100)
        }

        # Save raw data
        pd.DataFrame(customers_data).to_csv(self.data_dir / 'raw_customers.csv', index=False)
        pd.DataFrame(transactions_data).to_csv(self.data_dir / 'raw_transactions.csv', index=False)
        pd.DataFrame(products_data).to_csv(self.data_dir / 'raw_products.csv', index=False)

        self.logger.info(f"Generated sample data in {self.data_dir}")

        return {
            'customers': customers_data,
            'transactions': transactions_data,
            'products': products_data
        }

    def etl_process(self) -> Dict[str, Any]:
        """Demonstrate traditional ETL (Extract, Transform, Load)"""

        self.logger.info("🚀 Starting ETL Process")
        start_time = time.time()

        # Extract
        self.logger.info("📥 Extract Phase")
        customers_df = pd.read_csv(self.data_dir / 'raw_customers.csv')
        transactions_df = pd.read_csv(self.data_dir / 'raw_transactions.csv')
        products_df = pd.read_csv(self.data_dir / 'raw_products.csv')

        # Transform
        self.logger.info("🔄 Transform Phase")

        # Clean customers data
        customers_clean = customers_df.copy()
        customers_clean['age'] = customers_clean['age'].clip(18, 80)
        customers_clean['email'] = customers_clean['email'].str.lower()

        # Clean transactions data
        transactions_clean = transactions_df.copy()
        transactions_clean['amount'] = transactions_clean['amount'].round(2)
        transactions_clean = transactions_clean[transactions_clean['amount'] > 0]

        # Clean products data
        products_clean = products_df.copy()
        products_clean['price'] = products_clean['price'].round(2)
        products_clean['stock_quantity'] = products_clean['stock_quantity'].clip(0, None)

        # Create aggregated views
        customer_summary = transactions_clean.groupby('customer_id').agg({
            'transaction_id': 'count',
            'amount': ['sum', 'mean', 'std']
        }).round(2)

        customer_summary.columns = ['transaction_count', 'total_spent', 'avg_transaction', 'std_transaction']
        customer_summary = customer_summary.reset_index()

        # Load
        self.logger.info("📤 Load Phase")

        # Save transformed data
        customers_clean.to_csv(self.data_dir / 'customers_transformed.csv', index=False)
        transactions_clean.to_csv(self.data_dir / 'transactions_transformed.csv', index=False)
        products_clean.to_csv(self.data_dir / 'products_transformed.csv', index=False)
        customer_summary.to_csv(self.data_dir / 'customer_summary.csv', index=False)

        # Create final analytical table
        final_analytics = customers_clean.merge(
            customer_summary, on='customer_id', how='left'
        ).fillna({'transaction_count': 0, 'total_spent': 0})

        final_analytics.to_csv(self.data_dir / 'final_analytics.csv', index=False)

        etl_time = time.time() - start_time
        self.logger.info(f"✅ ETL Process completed in {etl_time:.".2f"")

        return {
            'etl_time': etl_time,
            'customers_processed': len(customers_clean),
            'transactions_processed': len(transactions_clean),
            'products_processed': len(products_clean),
            'final_records': len(final_analytics)
        }

    def elt_process(self) -> Dict[str, Any]:
        """Demonstrate modern ELT (Extract, Load, Transform)"""

        self.logger.info("🚀 Starting ELT Process")
        start_time = time.time()

        # Extract
        self.logger.info("📥 Extract Phase")
        customers_df = pd.read_csv(self.data_dir / 'raw_customers.csv')
        transactions_df = pd.read_csv(self.data_dir / 'raw_transactions.csv')
        products_df = pd.read_csv(self.data_dir / 'raw_products.csv')

        # Load (raw data to data lake/warehouse)
        self.logger.info("📤 Load Phase (Raw Data)")

        # In a real scenario, this would load to a data lake (S3, Azure, etc.)
        # For demo, we'll save raw data with metadata
        raw_metadata = {
            'load_timestamp': datetime.now().isoformat(),
            'source_system': 'ecommerce_platform',
            'data_quality_score': 0.95
        }

        with open(self.data_dir / 'raw_metadata.json', 'w') as f:
            json.dump(raw_metadata, f, indent=2)

        # Transform (in the warehouse using SQL/views)
        self.logger.info("🔄 Transform Phase (In-Warehouse)")

        # Simulate warehouse transformations
        # In reality, this would be SQL queries in Snowflake, BigQuery, etc.

        # Customer segmentation using SQL-like operations
        customer_metrics = transactions_df.groupby('customer_id').agg({
            'transaction_id': 'count',
            'amount': ['sum', 'mean']
        }).round(2)

        customer_metrics.columns = ['order_count', 'total_spent', 'avg_order_value']

        # Merge with customer data
        enriched_customers = customers_df.merge(
            customer_metrics, left_on='customer_id', right_index=True, how='left'
        ).fillna({'order_count': 0, 'total_spent': 0, 'avg_order_value': 0})

        # Create customer segments
        enriched_customers['customer_segment'] = pd.cut(
            enriched_customers['total_spent'],
            bins=[-1, 100, 500, 1000, float('inf')],
            labels=['Bronze', 'Silver', 'Gold', 'Platinum']
        )

        # Save enriched data (transformed in warehouse)
        enriched_customers.to_csv(self.data_dir / 'enriched_customers.csv', index=False)

        elt_time = time.time() - start_time
        self.logger.info(f"✅ ELT Process completed in {elt_time:.".2f"")

        return {
            'elt_time': elt_time,
            'raw_records_loaded': len(customers_df) + len(transactions_df) + len(products_df),
            'enriched_records': len(enriched_customers),
            'segments_created': enriched_customers['customer_segment'].nunique()
        }

    def compare_etl_vs_elt(self):
        """Compare ETL vs ELT approaches"""

        print("\\n⚖️  ETL vs ELT Comparison")
        print("-" * 30)

        # Run both processes
        etl_results = self.etl_process()
        elt_results = self.elt_process()

        print("\\n📊 Performance Comparison:")
        print(f"ETL Time: {etl_results['etl_time']".2f"}s")
        print(f"ELT Time: {elt_results['elt_time']".2f"}s")
        print(f"Time Difference: {abs(etl_results['etl_time'] - elt_results['elt_time'])".2f"}s")

        print("\\n🏗️  Architecture Comparison:")
        print("ETL (Traditional):")
        print("  • Transform before loading")
        print("  • Better for small datasets")
        print("  • More control over data quality")
        print("  • Slower for large datasets")

        print("\\nELT (Modern):")
        print("  • Load raw data first")
        print("  • Transform in warehouse")
        print("  • Better for big data")
        print("  • Leverages cloud computing power")

        return etl_results, elt_results


# 2. APACHE AIRFLOW DAG SIMULATION

class AirflowDAG:
    """Apache Airflow DAG simulation and concepts"""

    def __init__(self):
        self.dag_id = "data_pipeline_dag"
        self.tasks = []
        self.logger = logging.getLogger("AirflowDAG")

    def create_sample_dag(self):
        """Create a sample Airflow DAG structure"""

        dag_structure = {
            'dag_id': self.dag_id,
            'description': 'ETL Pipeline for E-commerce Data',
            'schedule_interval': '0 2 * * *',  # Daily at 2 AM
            'start_date': datetime(2023, 1, 1),
            'catchup': False,
            'tags': ['etl', 'ecommerce', 'daily'],
            'tasks': [
                {
                    'task_id': 'extract_customer_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'extract_customers',
                    'execution_timeout': timedelta(minutes=30)
                },
                {
                    'task_id': 'extract_transaction_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'extract_transactions',
                    'execution_timeout': timedelta(minutes=45)
                },
                {
                    'task_id': 'data_quality_check',
                    'operator': 'PythonOperator',
                    'python_callable': 'validate_data_quality'
                },
                {
                    'task_id': 'transform_customer_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'transform_customers'
                },
                {
                    'task_id': 'load_to_warehouse',
                    'operator': 'PythonOperator',
                    'python_callable': 'load_to_snowflake'
                },
                {
                    'task_id': 'generate_reports',
                    'operator': 'PythonOperator',
                    'python_callable': 'create_daily_reports'
                },
                {
                    'task_id': 'send_notifications',
                    'operator': 'EmailOperator',
                    'to': 'data-team@company.com',
                    'subject': 'Daily ETL Pipeline Complete'
                }
            ],
            'dependencies': [
                ('extract_customer_data', 'data_quality_check'),
                ('extract_transaction_data', 'data_quality_check'),
                ('data_quality_check', 'transform_customer_data'),
                ('transform_customer_data', 'load_to_warehouse'),
                ('load_to_warehouse', 'generate_reports'),
                ('generate_reports', 'send_notifications')
            ]
        }

        return dag_structure

    def simulate_dag_execution(self):
        """Simulate DAG execution"""

        print("\\n🔄 Apache Airflow DAG Simulation")
        print("-" * 35)

        dag = self.create_sample_dag()

        print(f"DAG ID: {dag['dag_id']}")
        print(f"Description: {dag['description']}")
        print(f"Schedule: {dag['schedule_interval']}")

        print("\\n📋 Tasks:")
        for task in dag['tasks']:
            print(f"  {task['task_id']} ({task['operator']})")

        print("\\n🔗 Dependencies:")
        for dep in dag['dependencies']:
            print(f"  {dep[0]} → {dep[1]}")

        # Simulate execution
        print("\\n▶️  Simulating DAG Execution:")
        execution_times = {}

        for task in dag['tasks']:
            start_time = time.time()

            # Simulate task execution time
            if 'extract' in task['task_id']:
                time.sleep(0.1)  # Extract takes longer
            else:
                time.sleep(0.05)  # Other tasks are faster

            execution_time = time.time() - start_time
            execution_times[task['task_id']] = execution_time

            print(f"  ✅ {task['task_id']}: {execution_time".3f"}s")

        total_time = sum(execution_times.values())
        print(f"\\n⏱️  Total DAG execution time: {total_time".3f"}s")

        return dag, execution_times

    def demonstrate_operators(self):
        """Demonstrate different Airflow operators"""

        print("\\n🔧 Airflow Operators")
        print("-" * 20)

        operators = {
            'BashOperator': {
                'description': 'Execute bash commands',
                'example': """
                    run_data_extraction = BashOperator(
                        task_id='run_extraction_script',
                        bash_command='python /opt/scripts/extract_data.py'
                    )
                """
            },
            'PythonOperator': {
                'description': 'Execute Python functions',
                'example': """
                    def validate_data():
                        # Data validation logic
                        pass

                    validate_task = PythonOperator(
                        task_id='data_validation',
                        python_callable=validate_data
                    )
                """
            },
            'PostgresOperator': {
                'description': 'Execute SQL queries on PostgreSQL',
                'example': """
                    create_summary_table = PostgresOperator(
                        task_id='create_summary',
                        postgres_conn_id='warehouse_conn',
                        sql='CREATE TABLE daily_summary AS SELECT ...'
                    )
                """
            },
            'EmailOperator': {
                'description': 'Send email notifications',
                'example': """
                    send_alert = EmailOperator(
                        task_id='send_pipeline_alert',
                        to='team@company.com',
                        subject='Pipeline Failed',
                        html_content='<h1>Pipeline execution failed</h1>'
                    )
                """
            },
            'SensorOperator': {
                'description': 'Wait for external conditions',
                'example': """
                    wait_for_file = FileSensor(
                        task_id='wait_for_data_file',
                        filepath='/data/input/sales_data.csv',
                        timeout=3600
                    )
                """
            }
        }

        for operator, details in operators.items():
            print(f"\\n{operator}:")
            print(f"  Description: {details['description']}")
            print(f"  Example: {details['example']}")


# 3. DOCKER FOR DATA PIPELINES

class DockerPipeline:
    """Docker implementation for data pipelines"""

    def create_dockerfile(self):
        """Create Dockerfile for data pipeline"""

        dockerfile_content = """# Multi-stage Docker build for data pipeline
FROM python:3.9-slim as base

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    postgresql-client \\
    && rm -rf /var/lib/apt/lists/*

# Create app user
RUN useradd --create-home --shell /bin/bash app

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p /app/data/input /app/data/output /app/logs

# Set ownership
RUN chown -R app:app /app

# Switch to non-root user
USER app

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD python -c "import sys; sys.exit(0)" || exit 1

# Default command
CMD ["python", "pipeline.py"]

# Production stage
FROM base as production

# Expose port for monitoring
EXPOSE 8080

# Add health check endpoint
COPY health_check.py .

# Development stage
FROM base as development

# Install development dependencies
RUN pip install --no-cache-dir \\
    pytest \\
    black \\
    flake8 \\
    jupyter

# Mount volume for development
VOLUME ["/app"]

# Override command for development
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser"]
"""

        return dockerfile_content

    def create_requirements_txt(self):
        """Create requirements.txt for pipeline"""

        requirements = """# Core data processing
pandas==1.5.3
numpy==1.6.2
sqlalchemy==1.4.46
psycopg2-binary==2.9.5

# Pipeline orchestration
apache-airflow==2.7.3
apache-airflow-providers-postgres==5.7.1

# Data quality and monitoring
great-expectations==0.15.50
pandera==0.13.4

# Logging and monitoring
structlog==22.3.0
sentry-sdk==1.14.0

# Cloud storage (optional)
boto3==1.26.84
azure-storage-blob==12.15.0

# Development dependencies
pytest==7.2.1
black==22.12.0
flake8==6.0.0
"""

        return requirements

    def create_docker_compose(self):
        """Create docker-compose.yml for complete pipeline stack"""

        docker_compose = """version: '3.8'

services:
  # PostgreSQL database for data warehouse
  postgres:
    image: postgres:15-alpine
    container_name: data_warehouse
    environment:
      POSTGRES_DB: ecommerce_dw
      POSTGRES_USER: pipeline_user
      POSTGRES_PASSWORD: pipeline_pass
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./sql/init.sql:/docker-entrypoint-initdb.d/init.sql
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U pipeline_user -d ecommerce_dw"]
      interval: 30s
      timeout: 10s
      retries: 3

  # Apache Airflow for pipeline orchestration
  airflow:
    image: apache/airflow:2.7.3-python3.9
    container_name: airflow_server
    environment:
      AIRFLOW__CORE__EXECUTOR: LocalExecutor
      AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://pipeline_user:pipeline_pass@postgres/ecommerce_dw
      AIRFLOW__CORE__LOAD_EXAMPLES: "False"
    ports:
      - "8080:8080"
    volumes:
      - ./dags:/opt/airflow/dags
      - ./scripts:/opt/airflow/scripts
      - airflow_logs:/opt/airflow/logs
    depends_on:
      postgres:
        condition: service_healthy
    command: webserver

  # Data pipeline worker
  pipeline:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: data_pipeline
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
    depends_on:
      postgres:
        condition: service_healthy
    environment:
      DATABASE_URL: postgresql://pipeline_user:pipeline_pass@postgres/ecommerce_dw
      LOG_LEVEL: INFO

  # Monitoring and logging
  monitoring:
    image: grafana/grafana:latest
    container_name: grafana
    ports:
      - "3000:3000"
    volumes:
      - grafana_data:/var/lib/grafana
    environment:
      GF_SECURITY_ADMIN_PASSWORD: admin

volumes:
  postgres_data:
  airflow_logs:
  grafana_data:

networks:
  default:
    name: data_pipeline_network
"""

        return docker_compose

    def create_pipeline_structure(self):
        """Create complete pipeline project structure"""

        print("\\n🐳 Docker Pipeline Structure")
        print("-" * 30)

        structure = {
            'Dockerfile': self.create_dockerfile(),
            'requirements.txt': self.create_requirements_txt(),
            'docker-compose.yml': self.create_docker_compose(),
            'dags/': {
                'etl_pipeline.py': self._create_sample_dag_file(),
                'data_quality_dag.py': self._create_quality_dag()
            },
            'scripts/': {
                'extract_data.py': self._create_extract_script(),
                'transform_data.py': self._create_transform_script(),
                'load_data.py': self._create_load_script()
            },
            'sql/': {
                'init.sql': self._create_init_sql(),
                'transformations.sql': self._create_transformation_sql()
            },
            'config/': {
                'pipeline_config.yaml': self._create_config_yaml(),
                'logging_config.yaml': self._create_logging_config()
            }
        }

        return structure

    def _create_sample_dag_file(self):
        """Create sample Airflow DAG file"""

        dag_content = '''from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.postgres import PostgresOperator

def extract_customer_data():
    """Extract customer data from source systems"""
    import pandas as pd
    # Implementation here
    print("Extracting customer data...")

def validate_data_quality():
    """Validate data quality before processing"""
    print("Validating data quality...")

def load_to_warehouse():
    """Load data to data warehouse"""
    print("Loading data to warehouse...")

default_args = {
    'owner': 'data-team',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}

dag = DAG(
    'ecommerce_etl_pipeline',
    default_args=default_args,
    description='ETL pipeline for e-commerce data',
    schedule_interval='0 2 * * *',  # Daily at 2 AM
    catchup=False,
    tags=['etl', 'ecommerce', 'daily']
)

extract_task = PythonOperator(
    task_id='extract_customer_data',
    python_callable=extract_customer_data,
    dag=dag
)

validate_task = PythonOperator(
    task_id='validate_data_quality',
    python_callable=validate_data_quality,
    dag=dag
)

load_task = PostgresOperator(
    task_id='load_to_warehouse',
    postgres_conn_id='warehouse_conn',
    sql="SELECT 1",  # Placeholder
    dag=dag
)

extract_task >> validate_task >> load_task
'''

        return dag_content

    def _create_quality_dag(self):
        """Create data quality DAG"""

        quality_dag = '''from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.external_task import ExternalTaskSensor

def check_data_completeness():
    """Check if all expected data is present"""
    print("Checking data completeness...")

def check_data_quality():
    """Check data quality metrics"""
    print("Checking data quality...")

def generate_quality_report():
    """Generate data quality report"""
    print("Generating quality report...")

dag = DAG(
    'data_quality_monitoring',
    description='Data quality monitoring pipeline',
    schedule_interval='0 */6 * * *',  # Every 6 hours
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=['quality', 'monitoring']
)

# Wait for ETL pipeline to complete
wait_for_etl = ExternalTaskSensor(
    task_id='wait_for_etl_completion',
    external_dag_id='ecommerce_etl_pipeline',
    external_task_id='load_to_warehouse',
    timeout=3600,
    dag=dag
)

check_completeness = PythonOperator(
    task_id='check_data_completeness',
    python_callable=check_data_completeness,
    dag=dag
)

check_quality = PythonOperator(
    task_id='check_data_quality',
    python_callable=check_data_quality,
    dag=dag
)

generate_report = PythonOperator(
    task_id='generate_quality_report',
    python_callable=generate_quality_report,
    dag=dag
)

wait_for_etl >> check_completeness >> check_quality >> generate_report
'''

        return quality_dag

    def _create_extract_script(self):
        """Create data extraction script"""

        script = '''#!/usr/bin/env python3
"""
Data extraction script for e-commerce pipeline
"""

import pandas as pd
import requests
import logging
from datetime import datetime, timedelta
import os

def extract_customer_data():
    """Extract customer data from various sources"""

    # Simulate API extraction
    print("Extracting customer data from CRM API...")

    # In real implementation:
    # response = requests.get("https://api.crm.com/customers")
    # customers_df = pd.DataFrame(response.json())

    # For demo, generate sample data
    customers_data = {
        'customer_id': range(1, 101),
        'name': [f'Customer_{i}' for i in range(1, 101)],
        'email': [f'customer{i}@example.com' for i in range(1, 101)],
        'extracted_at': datetime.now()
    }

    df = pd.DataFrame(customers_data)

    # Save to staging area
    output_path = "/app/data/input/customers_raw.csv"
    df.to_csv(output_path, index=False)

    print(f"Extracted {len(df)} customer records to {output_path}")
    return output_path

def extract_transaction_data():
    """Extract transaction data"""

    print("Extracting transaction data from payment system...")

    # Generate sample transaction data
    transactions_data = {
        'transaction_id': range(1, 1001),
        'customer_id': [i % 100 + 1 for i in range(1000)],
        'amount': [round(abs(np.random.normal(50, 20)), 2) for _ in range(1000)],
        'extracted_at': datetime.now()
    }

    df = pd.DataFrame(transactions_data)

    # Save to staging area
    output_path = "/app/data/input/transactions_raw.csv"
    df.to_csv(output_path, index=False)

    print(f"Extracted {len(df)} transaction records to {output_path}")
    return output_path

if __name__ == "__main__":
    import numpy as np

    # Set up logging
    logging.basicConfig(level=logging.INFO)

    try:
        customers_file = extract_customer_data()
        transactions_file = extract_transaction_data()

        print("✅ Data extraction completed successfully")

    except Exception as e:
        logging.error(f"❌ Data extraction failed: {e}")
        raise
'''

        return script

    def _create_transform_script(self):
        """Create data transformation script"""

        script = '''#!/usr/bin/env python3
"""
Data transformation script for e-commerce pipeline
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
import os

def transform_customer_data():
    """Transform and clean customer data"""

    print("Transforming customer data...")

    # Read raw data
    input_path = "/app/data/input/customers_raw.csv"
    df = pd.read_csv(input_path)

    # Data cleaning and transformation
    df['email'] = df['email'].str.lower().str.strip()

    # Add derived columns
    df['domain'] = df['email'].str.split('@').str[1]
    df['is_premium_domain'] = df['domain'].isin(['gmail.com', 'yahoo.com'])

    # Data quality checks
    df = df[df['email'].str.contains('@')]  # Valid emails only
    df = df.drop_duplicates(subset=['email'])

    # Save transformed data
    output_path = "/app/data/output/customers_transformed.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Transformed {len(df)} customer records to {output_path}")
    return output_path

def transform_transaction_data():
    """Transform and clean transaction data"""

    print("Transforming transaction data...")

    # Read raw data
    input_path = "/app/data/input/transactions_raw.csv"
    df = pd.read_csv(input_path)

    # Data cleaning
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    df = df.dropna(subset=['amount'])
    df['amount'] = df['amount'].round(2)

    # Remove negative amounts
    df = df[df['amount'] > 0]

    # Add derived columns
    df['transaction_date'] = pd.to_datetime(df.get('extracted_at', datetime.now()))
    df['amount_category'] = pd.cut(df['amount'],
                                  bins=[0, 25, 100, 500, float('inf')],
                                  labels=['Small', 'Medium', 'Large', 'Very Large'])

    # Save transformed data
    output_path = "/app/data/output/transactions_transformed.csv"
    df.to_csv(output_path, index=False)

    print(f"Transformed {len(df)} transaction records to {output_path}")
    return output_path

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)

    try:
        customers_file = transform_customer_data()
        transactions_file = transform_transaction_data()

        print("✅ Data transformation completed successfully")

    except Exception as e:
        logging.error(f"❌ Data transformation failed: {e}")
        raise
'''

        return script

    def _create_load_script(self):
        """Create data loading script"""

        script = '''#!/usr/bin/env python3
"""
Data loading script for e-commerce pipeline
"""

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import create_engine, text
import logging
import os

def load_to_warehouse():
    """Load transformed data to data warehouse"""

    print("Loading data to warehouse...")

    # Database connection
    db_url = os.getenv('DATABASE_URL', 'postgresql://user:pass@localhost/ecommerce_dw')
    engine = create_engine(db_url)

    try:
        # Load customers data
        customers_df = pd.read_csv("/app/data/output/customers_transformed.csv")

        # Append to warehouse (upsert logic)
        with engine.begin() as conn:
            # In real implementation, use proper upsert/merge logic
            customers_df.to_sql('customers', conn, if_exists='append', index=False)

        # Load transactions data
        transactions_df = pd.read_csv("/app/data/output/transactions_transformed.csv")

        with engine.begin() as conn:
            transactions_df.to_sql('transactions', conn, if_exists='append', index=False)

        # Create/update summary tables
        with engine.begin() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS customer_summary AS
                SELECT
                    customer_id,
                    COUNT(*) as total_transactions,
                    SUM(amount) as total_spent,
                    AVG(amount) as avg_transaction_amount
                FROM transactions
                GROUP BY customer_id
            """))

        print(f"✅ Loaded {len(customers_df)} customers and {len(transactions_df)} transactions")

    except Exception as e:
        logging.error(f"❌ Data loading failed: {e}")
        raise

    finally:
        engine.dispose()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    try:
        load_to_warehouse()
        print("✅ Data loading completed successfully")

    except Exception as e:
        logging.error(f"❌ Data loading failed: {e}")
        raise
'''

        return script

    def _create_init_sql(self):
        """Create database initialization SQL"""

        sql = """-- Database initialization for e-commerce data warehouse

-- Create schemas
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS transformed;
CREATE SCHEMA IF NOT EXISTS analytics;

-- Create customers table
CREATE TABLE IF NOT EXISTS transformed.customers (
    customer_id INTEGER PRIMARY KEY,
    name VARCHAR(255),
    email VARCHAR(255),
    registration_date TIMESTAMP,
    country VARCHAR(100),
    age INTEGER,
    subscription_tier VARCHAR(50),
    domain VARCHAR(255),
    is_premium_domain BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create transactions table
CREATE TABLE IF NOT EXISTS transformed.transactions (
    transaction_id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES transformed.customers(customer_id),
    transaction_date TIMESTAMP,
    amount DECIMAL(10,2),
    category VARCHAR(100),
    payment_method VARCHAR(100),
    amount_category VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_customers_email ON transformed.customers(email);
CREATE INDEX IF NOT EXISTS idx_customers_country ON transformed.customers(country);
CREATE INDEX IF NOT EXISTS idx_transactions_customer ON transformed.transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_transactions_date ON transformed.transactions(transaction_date);
CREATE INDEX IF NOT EXISTS idx_transactions_amount ON transformed.transactions(amount);

-- Create customer summary view
CREATE OR REPLACE VIEW analytics.customer_summary AS
SELECT
    c.customer_id,
    c.name,
    c.country,
    c.subscription_tier,
    COUNT(t.transaction_id) as total_transactions,
    SUM(t.amount) as total_spent,
    AVG(t.amount) as avg_transaction_amount,
    MAX(t.transaction_date) as last_transaction_date
FROM transformed.customers c
LEFT JOIN transformed.transactions t ON c.customer_id = t.customer_id
GROUP BY c.customer_id, c.name, c.country, c.subscription_tier;
"""

        return sql

    def _create_transformation_sql(self):
        """Create transformation SQL scripts"""

        sql = """-- SQL transformations for data warehouse

-- Customer segmentation based on spending
CREATE OR REPLACE VIEW analytics.customer_segments AS
WITH customer_spending AS (
    SELECT
        customer_id,
        SUM(amount) as total_spent,
        COUNT(*) as transaction_count,
        AVG(amount) as avg_transaction
    FROM transformed.transactions
    GROUP BY customer_id
)
SELECT
    c.*,
    cs.total_spent,
    cs.transaction_count,
    cs.avg_transaction,
    CASE
        WHEN cs.total_spent > 1000 THEN 'High Value'
        WHEN cs.total_spent > 500 THEN 'Medium Value'
        WHEN cs.transaction_count > 10 THEN 'Frequent Buyer'
        ELSE 'Standard'
    END as customer_segment
FROM transformed.customers c
LEFT JOIN customer_spending cs ON c.customer_id = cs.customer_id;

-- Monthly revenue analysis
CREATE OR REPLACE VIEW analytics.monthly_revenue AS
SELECT
    DATE_TRUNC('month', transaction_date) as month,
    COUNT(*) as total_transactions,
    SUM(amount) as total_revenue,
    AVG(amount) as avg_transaction_amount,
    COUNT(DISTINCT customer_id) as unique_customers
FROM transformed.transactions
GROUP BY DATE_TRUNC('month', transaction_date)
ORDER BY month;

-- Product category performance
CREATE OR REPLACE VIEW analytics.category_performance AS
SELECT
    category,
    COUNT(*) as total_transactions,
    SUM(amount) as total_revenue,
    AVG(amount) as avg_transaction,
    COUNT(DISTINCT customer_id) as unique_customers
FROM transformed.transactions t
JOIN transformed.customers c ON t.customer_id = c.customer_id
GROUP BY category
ORDER BY total_revenue DESC;
"""

        return sql

    def _create_config_yaml(self):
        """Create pipeline configuration"""

        config = """# Pipeline configuration
database:
  url: "postgresql://pipeline_user:pipeline_pass@postgres/ecommerce_dw"
  pool_size: 10
  max_overflow: 20

data_sources:
  customers:
    api_endpoint: "https://api.crm.com/customers"
    extract_method: "incremental"
    primary_key: "customer_id"

  transactions:
    api_endpoint: "https://api.payments.com/transactions"
    extract_method: "full_refresh"
    primary_key: "transaction_id"

pipeline:
  batch_size: 1000
  retry_attempts: 3
  retry_delay: 30  # seconds
  parallel_processing: true
  max_workers: 4

quality_checks:
  - name: "completeness_check"
    table: "customers"
    rule: "email IS NOT NULL"
    threshold: 0.95

  - name: "range_check"
    table: "transactions"
    rule: "amount > 0 AND amount < 10000"
    threshold: 0.99

monitoring:
  metrics_enabled: true
  alert_thresholds:
    error_rate: 0.05
    processing_time: 300  # seconds

logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file_path: "/app/logs/pipeline.log"
"""

        return config

    def _create_logging_config(self):
        """Create logging configuration"""

        config = """# Logging configuration
version: 1

formatters:
  detailed:
    format: "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
  simple:
    format: "%(asctime)s - %(levelname)s - %(message)s"

handlers:
  console:
    class: logging.StreamHandler
    formatter: simple
    level: INFO

  file:
    class: logging.FileHandler
    filename: /app/logs/pipeline.log
    formatter: detailed
    level: DEBUG

  error_file:
    class: logging.FileHandler
    filename: /app/logs/errors.log
    formatter: detailed
    level: ERROR

loggers:
  pipeline:
    level: DEBUG
    handlers: [console, file, error_file]
    propagate: false

  airflow:
    level: INFO
    handlers: [console, file]
    propagate: false

root:
  level: WARNING
  handlers: [console]
"""

        return config

    def demonstrate_docker_pipeline(self):
        """Demonstrate complete Docker pipeline setup"""

        print("\\n🐳 Complete Docker Pipeline Setup")
        print("-" * 35)

        structure = self.create_pipeline_structure()

        print("📁 Project Structure Created:")
        for item, content in structure.items():
            if isinstance(content, dict):
                print(f"  {item}/")
                for subitem in content.keys():
                    print(f"    └── {subitem}")
            else:
                print(f"  {item}")

        print("\\n🚀 Deployment Instructions:")
        print("1. Build the pipeline image:")
        print("   docker build -t data-pipeline .")
        print("\\n2. Start the complete stack:")
        print("   docker-compose up -d")
        print("\\n3. Access services:")
        print("   • Airflow: http://localhost:8080")
        print("   • Grafana: http://localhost:3000")
        print("   • PostgreSQL: localhost:5432")
        print("\\n4. Run pipeline:")
        print("   docker-compose run --rm pipeline python pipeline.py")

        return structure


# 4. MAIN DEMONSTRATION

def main():
    """Run complete pipeline architecture demonstration"""

    print("🚀 PIPELINE ARCHITECTURE DEMONSTRATION")
    print("=" * 50)

    # 1. ETL vs ELT Framework
    print("\\n1. ETL vs ELT FRAMEWORK")
    print("-" * 25)

    etl_framework = ETLFramework()
    sample_data = etl_framework.generate_sample_data()

    print(f"Generated datasets:")
    print(f"  Customers: {len(sample_data['customers']['customer_id'])} records")
    print(f"  Transactions: {len(sample_data['transactions']['transaction_id'])} records")
    print(f"  Products: {len(sample_data['products']['product_id'])} records")

    etl_results, elt_results = etl_framework.compare_etl_vs_elt()

    # 2. Apache Airflow DAGs
    print("\\n2. APACHE AIRFLOW ORCHESTRATION")
    print("-" * 35)

    airflow_dag = AirflowDAG()
    dag_structure, execution_times = airflow_dag.simulate_dag_execution()
    airflow_dag.demonstrate_operators()

    # 3. Docker Pipeline
    print("\\n3. DOCKER PIPELINE DEPLOYMENT")
    print("-" * 25)

    docker_pipeline = DockerPipeline()
    pipeline_structure = docker_pipeline.demonstrate_docker_pipeline()

    print("\\n✅ Pipeline Architecture demonstration complete!")

    print("\\n🎓 Key Learning Outcomes:")
    print("• Understood ETL vs ELT architectural patterns")
    print("• Mastered Apache Airflow DAG creation and scheduling")
    print("• Learned Docker containerization for data pipelines")
    print("• Explored complete pipeline orchestration workflows")
    print("• Understood data quality and monitoring integration")


if __name__ == "__main__":
    main()
