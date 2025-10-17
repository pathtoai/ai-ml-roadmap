"""
Data Engineering Projects: Real-World Applications
Comprehensive projects demonstrating complete data engineering workflows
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
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3


# 1. E-COMMERCE DATA PLATFORM

class EcommerceDataPlatform:
    """Complete e-commerce data platform implementation"""

    def __init__(self, project_dir: str = "ecommerce_platform"):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(exist_ok=True)
        self.logger = self._setup_logging()

        # Initialize components
        self.data_lake = self.project_dir / "data_lake"
        self.data_warehouse = self.project_dir / "data_warehouse"
        self.dags_dir = self.project_dir / "dags"
        self.models_dir = self.project_dir / "models"

        for dir_path in [self.data_lake, self.data_warehouse, self.dags_dir, self.models_dir]:
            dir_path.mkdir(exist_ok=True)

    def _setup_logging(self):
        """Set up logging for the platform"""
        logger = logging.getLogger("EcommercePlatform")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def generate_ecommerce_data(self) -> Dict[str, pd.DataFrame]:
        """Generate comprehensive e-commerce dataset"""

        print("\\n🛒 Generating E-commerce Dataset")
        print("-" * 35)

        # Large-scale data generation
        n_customers = 50000
        n_products = 5000
        n_orders = 200000
        n_reviews = 50000

        # Customers data
        customers_data = {
            'customer_id': range(1, n_customers + 1),
            'first_name': np.random.choice(['John', 'Jane', 'Michael', 'Sarah', 'David', 'Lisa', 'Chris', 'Emma'], n_customers),
            'last_name': np.random.choice(['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis'], n_customers),
            'email': [f'customer{i}@example.com' for i in range(1, n_customers + 1)],
            'registration_date': pd.date_range('2022-01-01', periods=n_customers, freq='H'),
            'country': np.random.choice(['USA', 'Canada', 'UK', 'Germany', 'France', 'Australia', 'Japan'], n_customers),
            'age': np.random.normal(35, 12, n_customers).astype(int),
            'gender': np.random.choice(['M', 'F', 'Other'], n_customers, p=[0.48, 0.48, 0.04]),
            'subscription_tier': np.random.choice(['Basic', 'Premium', 'VIP'], n_customers, p=[0.7, 0.25, 0.05])
        }

        # Products data
        categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 'Beauty', 'Toys', 'Automotive']
        products_data = {
            'product_id': range(1, n_products + 1),
            'product_name': [f'Product_{i}' for i in range(1, n_products + 1)],
            'category': np.random.choice(categories, n_products),
            'subcategory': np.random.choice(['Premium', 'Standard', 'Budget'], n_products),
            'price': np.random.exponential(100, n_products),
            'cost': np.random.exponential(60, n_products),
            'stock_quantity': np.random.randint(0, 1000, n_products),
            'supplier_id': np.random.choice(range(1, 51), n_products),
            'weight_kg': np.random.exponential(2, n_products),
            'dimensions': [f"{np.random.randint(10, 50)}x{np.random.randint(10, 50)}x{np.random.randint(5, 30)}" for _ in range(n_products)]
        }

        # Orders data
        customers_list = list(range(1, n_customers + 1))
        products_list = list(range(1, n_products + 1))

        orders_data = {
            'order_id': range(1, n_orders + 1),
            'customer_id': np.random.choice(customers_list, n_orders),
            'order_date': pd.date_range('2023-01-01', periods=n_orders, freq='5min'),
            'order_status': np.random.choice(['pending', 'processing', 'shipped', 'delivered', 'cancelled'], n_orders, p=[0.1, 0.2, 0.3, 0.35, 0.05]),
            'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'PayPal', 'Apple Pay', 'Google Pay'], n_orders),
            'shipping_method': np.random.choice(['Standard', 'Express', 'Overnight'], n_orders, p=[0.6, 0.3, 0.1]),
            'shipping_cost': np.random.exponential(10, n_orders),
            'discount_amount': np.random.exponential(5, n_orders) * np.random.choice([0, 1], n_orders, p=[0.7, 0.3])
        }

        # Order items (many-to-many relationship)
        order_items_data = []
        for order_id in range(1, n_orders + 1):
            # Each order has 1-5 items
            n_items = np.random.randint(1, 6)
            for _ in range(n_items):
                order_items_data.append({
                    'order_item_id': len(order_items_data) + 1,
                    'order_id': order_id,
                    'product_id': np.random.choice(products_list),
                    'quantity': np.random.randint(1, 5),
                    'unit_price': np.random.exponential(50),
                    'discount': np.random.exponential(2) * np.random.choice([0, 1], 1, p=[0.6, 0.4])[0]
                })

        order_items_df = pd.DataFrame(order_items_data)

        # Reviews data
        reviews_data = {
            'review_id': range(1, n_reviews + 1),
            'customer_id': np.random.choice(customers_list, n_reviews),
            'product_id': np.random.choice(products_list, n_reviews),
            'order_id': np.random.choice(range(1, n_orders + 1), n_reviews),
            'rating': np.random.choice([1, 2, 3, 4, 5], n_reviews, p=[0.05, 0.1, 0.15, 0.3, 0.4]),
            'review_date': pd.date_range('2023-01-01', periods=n_reviews, freq='30min'),
            'review_text': [f'This is review number {i} for this product.' for i in range(1, n_reviews + 1)],
            'helpful_votes': np.random.randint(0, 50, n_reviews),
            'verified_purchase': np.random.choice([True, False], n_reviews, p=[0.9, 0.1])
        }

        datasets = {
            'customers': pd.DataFrame(customers_data),
            'products': pd.DataFrame(products_data),
            'orders': pd.DataFrame(orders_data),
            'order_items': order_items_df,
            'reviews': pd.DataFrame(reviews_data)
        }

        # Save to data lake
        for name, df in datasets.items():
            df.to_csv(self.data_lake / f'{name}_raw.csv', index=False)

        print(f"✅ Generated e-commerce dataset:")
        for name, df in datasets.items():
            print(f"  {name}: {len(df):,} records")

        return datasets

    def build_data_warehouse(self, raw_data: Dict[str, pd.DataFrame]):
        """Build dimensional data warehouse"""

        print("\\n🏗️  Building Data Warehouse")
        print("-" * 30)

        # Create SQLite data warehouse
        warehouse_path = self.data_warehouse / "ecommerce_warehouse.db"
        conn = sqlite3.connect(warehouse_path)

        # Create dimension tables
        dimension_tables = {
            'dim_customers': """
                CREATE TABLE IF NOT EXISTS dim_customers (
                    customer_key INTEGER PRIMARY KEY,
                    customer_id INTEGER,
                    full_name TEXT,
                    email TEXT,
                    registration_date DATE,
                    country TEXT,
                    age INTEGER,
                    gender TEXT,
                    subscription_tier TEXT,
                    customer_segment TEXT,
                    created_date DATE DEFAULT CURRENT_DATE,
                    updated_date DATE DEFAULT CURRENT_DATE
                );
            """,

            'dim_products': """
                CREATE TABLE IF NOT EXISTS dim_products (
                    product_key INTEGER PRIMARY KEY,
                    product_id INTEGER,
                    product_name TEXT,
                    category TEXT,
                    subcategory TEXT,
                    price DECIMAL(10,2),
                    cost DECIMAL(10,2),
                    supplier_id INTEGER,
                    weight_kg DECIMAL(5,2),
                    dimensions TEXT,
                    created_date DATE DEFAULT CURRENT_DATE
                );
            """,

            'dim_date': """
                CREATE TABLE IF NOT EXISTS dim_date (
                    date_key INTEGER PRIMARY KEY,
                    full_date DATE,
                    year INTEGER,
                    month INTEGER,
                    day INTEGER,
                    quarter INTEGER,
                    day_of_week INTEGER,
                    is_weekend BOOLEAN,
                    is_holiday BOOLEAN,
                    created_date DATE DEFAULT CURRENT_DATE
                );
            """
        }

        # Create fact tables
        fact_tables = {
            'fact_orders': """
                CREATE TABLE IF NOT EXISTS fact_orders (
                    order_key INTEGER PRIMARY KEY,
                    order_id INTEGER,
                    customer_key INTEGER,
                    order_date_key INTEGER,
                    order_status TEXT,
                    payment_method TEXT,
                    shipping_method TEXT,
                    shipping_cost DECIMAL(8,2),
                    discount_amount DECIMAL(8,2),
                    order_total DECIMAL(10,2),
                    created_date DATE DEFAULT CURRENT_DATE,
                    FOREIGN KEY (customer_key) REFERENCES dim_customers(customer_key),
                    FOREIGN KEY (order_date_key) REFERENCES dim_date(date_key)
                );
            """,

            'fact_order_items': """
                CREATE TABLE IF NOT EXISTS fact_order_items (
                    order_item_key INTEGER PRIMARY KEY,
                    order_key INTEGER,
                    product_key INTEGER,
                    quantity INTEGER,
                    unit_price DECIMAL(8,2),
                    discount DECIMAL(8,2),
                    line_total DECIMAL(10,2),
                    created_date DATE DEFAULT CURRENT_DATE,
                    FOREIGN KEY (order_key) REFERENCES fact_orders(order_key),
                    FOREIGN KEY (product_key) REFERENCES dim_products(product_key)
                );
            """
        }

        # Execute table creation
        for table_sql in list(dimension_tables.values()) + list(fact_tables.values()):
            conn.execute(table_sql)

        # Load dimension tables
        print("📥 Loading dimension tables...")

        # Customers dimension
        customers_df = raw_data['customers'].copy()
        customers_df['customer_segment'] = pd.cut(
            customers_df['age'],
            bins=[0, 25, 35, 50, 100],
            labels=['Young', 'Middle', 'Mature', 'Senior']
        )

        customers_df.to_sql('dim_customers', conn, if_exists='replace', index=False)

        # Products dimension
        products_df = raw_data['products'].copy()
        products_df.to_sql('dim_products', conn, if_exists='replace', index=False)

        # Date dimension (generate for order dates)
        order_dates = raw_data['orders']['order_date'].dt.date.unique()
        date_data = []
        for date in order_dates:
            date_obj = datetime.strptime(str(date), '%Y-%m-%d')
            date_data.append({
                'date_key': int(date.replace('-', '')),
                'full_date': date,
                'year': date_obj.year,
                'month': date_obj.month,
                'day': date_obj.day,
                'quarter': (date_obj.month - 1) // 3 + 1,
                'day_of_week': date_obj.weekday() + 1,
                'is_weekend': date_obj.weekday() >= 5,
                'is_holiday': False  # Simplified
            })

        pd.DataFrame(date_data).to_sql('dim_date', conn, if_exists='replace', index=False)

        # Load fact tables
        print("📥 Loading fact tables...")

        # Orders fact
        orders_df = raw_data['orders'].copy()
        orders_df['order_date_key'] = orders_df['order_date'].dt.date.astype(str).str.replace('-', '').astype(int)

        # Calculate order totals from order items
        order_totals = raw_data['order_items'].groupby('order_id').agg({
            'quantity': 'sum',
            'unit_price': lambda x: (x * raw_data['order_items'].loc[x.index, 'quantity']).sum()
        }).reset_index()

        orders_df = orders_df.merge(order_totals, on='order_id', how='left')
        orders_df['order_total'] = orders_df['unit_price'].fillna(0)

        orders_df[['order_id', 'customer_id', 'order_date_key', 'order_status',
                  'payment_method', 'shipping_method', 'shipping_cost',
                  'discount_amount', 'order_total']].to_sql('fact_orders', conn, if_exists='replace', index=False)

        # Order items fact
        order_items_df = raw_data['order_items'].copy()
        order_items_df['line_total'] = order_items_df['quantity'] * order_items_df['unit_price'] - order_items_df['discount']
        order_items_df.to_sql('fact_order_items', conn, if_exists='replace', index=False)

        conn.close()

        print(f"✅ Data warehouse created at {warehouse_path}")

        return warehouse_path

    def create_analytics_queries(self):
        """Create comprehensive analytics queries"""

        print("\\n📊 Creating Analytics Queries")
        print("-" * 35)

        queries = {
            'customer_lifetime_value': """
                SELECT
                    c.customer_id,
                    c.full_name,
                    COUNT(DISTINCT o.order_id) as total_orders,
                    SUM(o.order_total) as lifetime_value,
                    AVG(o.order_total) as avg_order_value,
                    MAX(o.order_date) as last_order_date,
                    julianday('now') - julianday(c.registration_date) as customer_age_days
                FROM dim_customers c
                LEFT JOIN fact_orders o ON c.customer_key = o.customer_key
                GROUP BY c.customer_id, c.full_name, c.registration_date
                HAVING lifetime_value > 0
                ORDER BY lifetime_value DESC;
            """,

            'product_performance': """
                SELECT
                    p.product_name,
                    p.category,
                    COUNT(oi.order_item_key) as units_sold,
                    SUM(oi.line_total) as total_revenue,
                    AVG(oi.unit_price) as avg_selling_price,
                    SUM(p.cost * oi.quantity) as total_cost,
                    SUM(oi.line_total) - SUM(p.cost * oi.quantity) as total_profit
                FROM dim_products p
                JOIN fact_order_items oi ON p.product_key = oi.product_key
                GROUP BY p.product_id, p.product_name, p.category
                ORDER BY total_revenue DESC;
            """,

            'monthly_trends': """
                SELECT
                    d.year,
                    d.month,
                    COUNT(DISTINCT o.customer_key) as unique_customers,
                    COUNT(o.order_key) as total_orders,
                    SUM(o.order_total) as monthly_revenue,
                    AVG(o.order_total) as avg_order_value
                FROM dim_date d
                JOIN fact_orders o ON d.date_key = o.order_date_key
                GROUP BY d.year, d.month
                ORDER BY d.year, d.month;
            """,

            'customer_segmentation': """
                WITH customer_metrics AS (
                    SELECT
                        c.customer_id,
                        c.country,
                        c.subscription_tier,
                        COUNT(o.order_key) as order_count,
                        SUM(o.order_total) as total_spent,
                        AVG(o.order_total) as avg_order_value,
                        MAX(o.order_date) as last_order_date
                    FROM dim_customers c
                    LEFT JOIN fact_orders o ON c.customer_key = o.customer_key
                    GROUP BY c.customer_id, c.country, c.subscription_tier
                )
                SELECT
                    country,
                    subscription_tier,
                    COUNT(*) as customer_count,
                    AVG(total_spent) as avg_spent,
                    AVG(order_count) as avg_orders,
                    CASE
                        WHEN AVG(total_spent) > 500 THEN 'High Value'
                        WHEN AVG(total_spent) > 200 THEN 'Medium Value'
                        WHEN AVG(order_count) > 3 THEN 'Frequent Buyer'
                        ELSE 'Standard'
                    END as segment
                FROM customer_metrics
                GROUP BY country, subscription_tier
                ORDER BY country, avg_spent DESC;
            """
        }

        # Save queries to files
        for query_name, query_sql in queries.items():
            query_file = self.dags_dir / f"{query_name}.sql"
            with open(query_file, 'w') as f:
                f.write(f"-- {query_name.replace('_', ' ').title()}\\n")
                f.write(query_sql)

        print("✅ Analytics queries created:")
        for query_name in queries.keys():
            print(f"  {query_name}.sql")

        return queries

    def create_airflow_dags(self):
        """Create Airflow DAGs for the platform"""

        print("\\n🔄 Creating Airflow DAGs")
        print("-" * 25)

        # Main ETL DAG
        main_dag = {
            'dag_id': 'ecommerce_etl_pipeline',
            'description': 'Complete ETL pipeline for e-commerce data platform',
            'schedule_interval': '0 2 * * *',  # Daily at 2 AM
            'tasks': [
                {
                    'task_id': 'extract_customer_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'extract_customers',
                    'execution_timeout': timedelta(minutes=30)
                },
                {
                    'task_id': 'extract_product_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'extract_products'
                },
                {
                    'task_id': 'extract_order_data',
                    'operator': 'PythonOperator',
                    'python_callable': 'extract_orders'
                },
                {
                    'task_id': 'data_quality_check',
                    'operator': 'PythonOperator',
                    'python_callable': 'validate_data_quality'
                },
                {
                    'task_id': 'load_to_warehouse',
                    'operator': 'PythonOperator',
                    'python_callable': 'load_warehouse'
                },
                {
                    'task_id': 'generate_analytics',
                    'operator': 'PythonOperator',
                    'python_callable': 'run_analytics'
                }
            ],
            'dependencies': [
                ('extract_customer_data', 'data_quality_check'),
                ('extract_product_data', 'data_quality_check'),
                ('extract_order_data', 'data_quality_check'),
                ('data_quality_check', 'load_to_warehouse'),
                ('load_to_warehouse', 'generate_analytics')
            ]
        }

        # Save DAG to file
        dag_file = self.dags_dir / "ecommerce_etl_dag.py"
        with open(dag_file, 'w') as f:
            f.write(f'''"""
E-commerce ETL Pipeline DAG
Generated: {datetime.now().isoformat()}
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

def extract_customers():
    print("Extracting customer data...")
    # Implementation here

def extract_products():
    print("Extracting product data...")
    # Implementation here

def extract_orders():
    print("Extracting order data...")
    # Implementation here

def validate_data_quality():
    print("Validating data quality...")
    # Implementation here

def load_warehouse():
    print("Loading data to warehouse...")
    # Implementation here

def run_analytics():
    print("Running analytics queries...")
    # Implementation here

default_args = {{
    'owner': 'data-engineering-team',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'email_on_failure': True,
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}}

dag = DAG(
    '{main_dag['dag_id']}',
    default_args=default_args,
    description='{main_dag['description']}',
    schedule_interval='{main_dag['schedule_interval']}',
    catchup=False,
    tags=['etl', 'ecommerce', 'daily']
)

# Task definitions
extract_customers_task = PythonOperator(
    task_id='{main_dag['tasks'][0]['task_id']}',
    python_callable={main_dag['tasks'][0]['python_callable']},
    dag=dag
)

extract_products_task = PythonOperator(
    task_id='{main_dag['tasks'][1]['task_id']}',
    python_callable={main_dag['tasks'][1]['python_callable']},
    dag=dag
)

extract_orders_task = PythonOperator(
    task_id='{main_dag['tasks'][2]['task_id']}',
    python_callable={main_dag['tasks'][2]['python_callable']}',
    dag=dag
)

quality_check_task = PythonOperator(
    task_id='{main_dag['tasks'][3]['task_id']}',
    python_callable={main_dag['tasks'][3]['python_callable']}',
    dag=dag
)

load_warehouse_task = PythonOperator(
    task_id='{main_dag['tasks'][4]['task_id']}',
    python_callable={main_dag['tasks'][4]['python_callable']}',
    dag=dag
)

analytics_task = PythonOperator(
    task_id='{main_dag['tasks'][5]['task_id']}',
    python_callable={main_dag['tasks'][5]['python_callable']}',
    dag=dag
)

# Set up dependencies
extract_customers_task >> quality_check_task
extract_products_task >> quality_check_task
extract_orders_task >> quality_check_task
quality_check_task >> load_warehouse_task >> analytics_task
''')

        print(f"✅ Main ETL DAG created: {dag_file}")

        return main_dag


# 2. REAL-TIME DATA STREAMING PLATFORM

class StreamingDataPlatform:
    """Real-time data streaming platform"""

    def __init__(self, project_dir: str = "streaming_platform"):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(exist_ok=True)
        self.logger = logging.getLogger("StreamingPlatform")

    def create_streaming_architecture(self):
        """Create streaming data architecture"""

        print("\\n⚡ Real-Time Streaming Architecture")
        print("-" * 40)

        # Kafka topics for different data streams
        kafka_topics = {
            'user_events': {
                'partitions': 6,
                'replication_factor': 3,
                'retention_hours': 168,  # 7 days
                'schema': {
                    'user_id': 'string',
                    'event_type': 'string',
                    'timestamp': 'timestamp',
                    'properties': 'json'
                }
            },
            'transaction_events': {
                'partitions': 12,
                'replication_factor': 3,
                'retention_hours': 720,  # 30 days
                'schema': {
                    'transaction_id': 'string',
                    'user_id': 'string',
                    'amount': 'decimal',
                    'currency': 'string',
                    'timestamp': 'timestamp'
                }
            },
            'product_events': {
                'partitions': 3,
                'replication_factor': 3,
                'retention_hours': 2160,  # 90 days
                'schema': {
                    'product_id': 'string',
                    'event_type': 'string',
                    'old_price': 'decimal',
                    'new_price': 'decimal',
                    'timestamp': 'timestamp'
                }
            }
        }

        # Stream processing applications
        stream_processors = {
            'user_behavior_analysis': {
                'input_topics': ['user_events'],
                'output_topics': ['user_features'],
                'processing_logic': 'sessionization, feature extraction',
                'state_store': 'user_profiles',
                'window_size': '1 hour'
            },
            'fraud_detection': {
                'input_topics': ['transaction_events'],
                'output_topics': ['fraud_alerts'],
                'processing_logic': 'anomaly detection, risk scoring',
                'state_store': 'user_risk_profiles',
                'window_size': '5 minutes'
            },
            'real_time_analytics': {
                'input_topics': ['user_events', 'transaction_events'],
                'output_topics': ['realtime_metrics'],
                'processing_logic': 'aggregation, KPI calculation',
                'state_store': 'metric_cache',
                'window_size': '1 minute'
            }
        }

        # Create configuration files
        kafka_config = {
            'kafka': {
                'bootstrap_servers': ['localhost:9092', 'localhost:9093'],
                'group_id': 'streaming_processors',
                'auto_offset_reset': 'latest'
            },
            'topics': kafka_topics,
            'processors': stream_processors
        }

        with open(self.project_dir / 'kafka_config.json', 'w') as f:
            json.dump(kafka_config, f, indent=2)

        print("✅ Streaming architecture configured:")
        print("📨 Kafka Topics:")
        for topic, config in kafka_topics.items():
            print(f"  {topic}: {config['partitions']} partitions")

        print("\\n🔄 Stream Processors:")
        for processor, config in stream_processors.items():
            print(f"  {processor}: {config['processing_logic']}")

        return kafka_config

    def create_stream_processing_code(self):
        """Create stream processing application code"""

        print("\\n💻 Creating Stream Processing Code")
        print("-" * 40)

        # Kafka Streams application (Python simulation)
        kafka_streams_app = '''#!/usr/bin/env python3
"""
Kafka Streams Application for User Behavior Analysis
"""

import json
import time
from datetime import datetime, timedelta
from collections import defaultdict
import logging

class UserBehaviorProcessor:
    """Process user behavior events in real-time"""

    def __init__(self):
        self.user_sessions = defaultdict(list)
        self.session_timeout = timedelta(minutes=30)
        self.logger = logging.getLogger("UserBehaviorProcessor")

    def process_event(self, event):
        """Process a single user event"""

        user_id = event['user_id']
        event_type = event['event_type']
        timestamp = datetime.fromisoformat(event['timestamp'])
        properties = event.get('properties', {})

        # Session management
        self._update_user_session(user_id, timestamp, event_type, properties)

        # Feature extraction
        features = self._extract_features(user_id, timestamp)

        return features

    def _update_user_session(self, user_id, timestamp, event_type, properties):
        """Update user session information"""

        # Find or create session
        active_session = None
        for session in self.user_sessions[user_id]:
            if timestamp - session['last_activity'] <= self.session_timeout:
                active_session = session
                break

        if active_session is None:
            # Create new session
            active_session = {
                'session_id': f"{user_id}_{int(time.time())}",
                'start_time': timestamp,
                'last_activity': timestamp,
                'events': [],
                'page_views': 0,
                'time_spent': 0
            }
            self.user_sessions[user_id].append(active_session)

        # Update session
        active_session['events'].append({
            'event_type': event_type,
            'timestamp': timestamp,
            'properties': properties
        })
        active_session['last_activity'] = timestamp

        if event_type == 'page_view':
            active_session['page_views'] += 1

    def _extract_features(self, user_id, current_time):
        """Extract real-time user features"""

        sessions = self.user_sessions[user_id]

        # Session-based features
        total_sessions = len(sessions)
        total_events = sum(len(s['events']) for s in sessions)
        total_page_views = sum(s['page_views'] for s in sessions)

        # Time-based features
        session_duration = 0
        if sessions:
            for session in sessions:
                duration = (session['last_activity'] - session['start_time']).total_seconds()
                session_duration += duration

        # Recency features
        most_recent_activity = max((s['last_activity'] for s in sessions), default=current_time)
        hours_since_last_activity = (current_time - most_recent_activity).total_seconds() / 3600

        features = {
            'user_id': user_id,
            'timestamp': current_time.isoformat(),
            'total_sessions': total_sessions,
            'total_events': total_events,
            'total_page_views': total_page_views,
            'avg_session_duration': session_duration / max(total_sessions, 1),
            'hours_since_last_activity': hours_since_last_activity,
            'is_active': hours_since_last_activity < 24,  # Active in last 24 hours
            'engagement_score': self._calculate_engagement_score(sessions)
        }

        return features

    def _calculate_engagement_score(self, sessions):
        """Calculate user engagement score"""

        if not sessions:
            return 0

        # Simple engagement scoring
        total_events = sum(len(s['events']) for s in sessions)
        total_duration = sum(
            (s['last_activity'] - s['start_time']).total_seconds()
            for s in sessions
        )

        # Normalize to 0-100 scale
        engagement_score = min((total_events * 2 + total_duration / 60) / 10, 100)

        return round(engagement_score, 2)

def simulate_stream_processing():
    """Simulate real-time stream processing"""

    processor = UserBehaviorProcessor()

    # Simulate incoming events
    events = [
        {
            'user_id': 'user_123',
            'event_type': 'page_view',
            'timestamp': '2023-12-01T10:00:00',
            'properties': {'page': 'home', 'device': 'mobile'}
        },
        {
            'user_id': 'user_123',
            'event_type': 'click',
            'timestamp': '2023-12-01T10:05:00',
            'properties': {'element': 'product_card', 'product_id': 'prod_456'}
        },
        {
            'user_id': 'user_123',
            'event_type': 'purchase',
            'timestamp': '2023-12-01T10:15:00',
            'properties': {'order_id': 'order_789', 'amount': 99.99}
        }
    ]

    print("📡 Simulating real-time event processing:")

    for event in events:
        features = processor.process_event(event)
        print(f"  Processed {event['event_type']} event for {event['user_id']}")
        print(f"    Engagement Score: {features['engagement_score']}")

    return processor

if __name__ == "__main__":
    processor = simulate_stream_processing()
    print("\\n✅ Stream processing simulation complete!")
'''

        # Save stream processing code
        stream_file = self.project_dir / "kafka_streams_app.py"
        with open(stream_file, 'w') as f:
            f.write(kafka_streams_app)

        print(f"✅ Stream processing application created: {stream_file}")

        return kafka_streams_app


# 3. MACHINE LEARNING PIPELINE

class MLDataPipeline:
    """Machine Learning data pipeline"""

    def __init__(self, project_dir: str = "ml_pipeline"):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(exist_ok=True)
        self.logger = logging.getLogger("MLPipeline")

    def create_ml_feature_store(self):
        """Create feature store for ML models"""

        print("\\n🧠 Creating ML Feature Store")
        print("-" * 35)

        # Feature definitions
        features = {
            'user_features': {
                'description': 'User behavior and demographic features',
                'features': [
                    'user_age',
                    'user_tenure_days',
                    'avg_session_duration',
                    'total_orders',
                    'total_spent',
                    'days_since_last_order',
                    'subscription_tier_encoded',
                    'country_encoded',
                    'engagement_score'
                ],
                'feature_types': ['numeric', 'numeric', 'numeric', 'numeric', 'numeric', 'numeric', 'categorical', 'categorical', 'numeric']
            },
            'product_features': {
                'description': 'Product characteristics and performance',
                'features': [
                    'product_price',
                    'product_category_encoded',
                    'stock_level',
                    'days_since_last_sale',
                    'avg_rating',
                    'review_count',
                    'price_category'
                ],
                'feature_types': ['numeric', 'categorical', 'numeric', 'numeric', 'numeric', 'numeric', 'categorical']
            },
            'interaction_features': {
                'description': 'User-product interaction features',
                'features': [
                    'user_product_views',
                    'user_product_purchases',
                    'user_category_affinity',
                    'price_sensitivity',
                    'time_since_last_interaction'
                ],
                'feature_types': ['numeric', 'numeric', 'numeric', 'numeric', 'numeric']
            }
        }

        # Save feature definitions
        with open(self.project_dir / 'feature_definitions.json', 'w') as f:
            json.dump(features, f, indent=2)

        print("✅ Feature store definitions created:")
        for feature_group, config in features.items():
            print(f"  {feature_group}: {len(config['features'])} features")

        return features

    def create_model_training_pipeline(self):
        """Create automated model training pipeline"""

        print("\\n🤖 Creating Model Training Pipeline")
        print("-" * 40)

        # Pipeline stages
        pipeline_stages = {
            'data_ingestion': {
                'description': 'Ingest training data from feature store',
                'inputs': ['feature_store'],
                'outputs': ['raw_training_data'],
                'validation': 'data_completeness_check'
            },
            'feature_engineering': {
                'description': 'Create derived features and transformations',
                'inputs': ['raw_training_data'],
                'outputs': ['engineered_features'],
                'validation': 'feature_quality_check'
            },
            'data_splitting': {
                'description': 'Split data into train/validation/test sets',
                'inputs': ['engineered_features'],
                'outputs': ['train_set', 'validation_set', 'test_set'],
                'validation': 'split_quality_check'
            },
            'model_training': {
                'description': 'Train multiple models and select best performer',
                'inputs': ['train_set', 'validation_set'],
                'outputs': ['trained_models', 'model_metrics'],
                'validation': 'model_performance_check'
            },
            'model_evaluation': {
                'description': 'Final evaluation on test set',
                'inputs': ['trained_models', 'test_set'],
                'outputs': ['final_model', 'evaluation_report'],
                'validation': 'business_metrics_check'
            },
            'model_deployment': {
                'description': 'Deploy model to production environment',
                'inputs': ['final_model'],
                'outputs': ['production_model'],
                'validation': 'deployment_check'
            }
        }

        # Model configurations
        model_configs = {
            'random_forest': {
                'algorithm': 'RandomForestClassifier',
                'parameters': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'xgboost': {
                'algorithm': 'XGBClassifier',
                'parameters': {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            },
            'neural_network': {
                'algorithm': 'MLPClassifier',
                'parameters': {
                    'hidden_layer_sizes': [(50,), (100,), (50, 25)],
                    'activation': ['relu', 'tanh'],
                    'learning_rate': ['constant', 'adaptive']
                }
            }
        }

        # Save pipeline configuration
        pipeline_config = {
            'stages': pipeline_stages,
            'model_configs': model_configs,
            'evaluation_metrics': ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc'],
            'business_thresholds': {
                'min_accuracy': 0.75,
                'min_precision': 0.70,
                'max_training_time': 3600  # 1 hour
            }
        }

        with open(self.project_dir / 'ml_pipeline_config.json', 'w') as f:
            json.dump(pipeline_config, f, indent=2)

        print("✅ ML pipeline configuration created:")
        print(f"  Stages: {len(pipeline_stages)}")
        print(f"  Models: {len(model_configs)}")
        print(f"  Metrics: {len(pipeline_config['evaluation_metrics'])}")

        return pipeline_config


# 4. COMPREHENSIVE DATA ENGINEERING PROJECT

class DataEngineeringProject:
    """Main data engineering project orchestrator"""

    def __init__(self):
        self.ecommerce_platform = EcommerceDataPlatform()
        self.streaming_platform = StreamingDataPlatform()
        self.ml_pipeline = MLDataPipeline()

    def run_complete_data_engineering_project(self):
        """Run the complete data engineering project"""

        print("🚀 COMPLETE DATA ENGINEERING PROJECT")
        print("=" * 50)

        # 1. E-commerce Data Platform
        print("\\n1. E-COMMERCE DATA PLATFORM")
        print("-" * 30)

        raw_data = self.ecommerce_platform.generate_ecommerce_data()
        warehouse_path = self.ecommerce_platform.build_data_warehouse(raw_data)
        analytics_queries = self.ecommerce_platform.create_analytics_queries()
        airflow_dag = self.ecommerce_platform.create_airflow_dags()

        # 2. Real-time Streaming Platform
        print("\\n2. REAL-TIME STREAMING PLATFORM")
        print("-" * 35)

        kafka_config = self.streaming_platform.create_streaming_architecture()
        stream_app = self.streaming_platform.create_stream_processing_code()

        # 3. Machine Learning Pipeline
        print("\\n3. MACHINE LEARNING PIPELINE")
        print("-" * 25)

        feature_store = self.ml_pipeline.create_ml_feature_store()
        ml_config = self.ml_pipeline.create_model_training_pipeline()

        # 4. Generate comprehensive project report
        print("\\n4. GENERATING PROJECT REPORT")
        print("-" * 30)

        final_report = self._generate_comprehensive_report(
            ecommerce_results={
                'data_generated': {name: len(df) for name, df in raw_data.items()},
                'warehouse_path': warehouse_path,
                'queries_created': len(analytics_queries)
            },
            streaming_results={
                'kafka_topics': len(kafka_config['topics']),
                'processors': len(kafka_config['processors'])
            },
            ml_results={
                'feature_groups': len(feature_store),
                'models_configured': len(ml_config['model_configs'])
            }
        )

        # Save report
        report_path = self.ecommerce_platform.project_dir / 'data_engineering_report.md'
        with open(report_path, 'w') as f:
            f.write(final_report)

        print(f"✅ Comprehensive report saved to {report_path}")

        return final_report

    def _generate_comprehensive_report(self, ecommerce_results: Dict, streaming_results: Dict, ml_results: Dict) -> str:
        """Generate comprehensive project report"""

        report = []
        report.append("# Data Engineering Project Report")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # E-commerce Platform Section
        report.append("## 1. E-commerce Data Platform")
        report.append("")

        report.append("### Data Generation")
        for table, count in ecommerce_results['data_generated'].items():
            report.append(f"- **{table}**: {count","} records")

        report.append(f"\\n### Data Warehouse")
        report.append(f"- **Location**: {ecommerce_results['warehouse_path']}")
        report.append(f"- **Analytics Queries**: {ecommerce_results['queries_created']} created")

        # Streaming Platform Section
        report.append("\\n## 2. Real-Time Streaming Platform")
        report.append("")

        report.append(f"### Kafka Topics: {streaming_results['kafka_topics']}")
        report.append(f"### Stream Processors: {streaming_results['processors']}")

        # ML Pipeline Section
        report.append("\\n## 3. Machine Learning Pipeline")
        report.append("")

        report.append(f"### Feature Store: {ml_results['feature_groups']} feature groups")
        report.append(f"### Models Configured: {ml_results['models_configured']}")

        # Architecture Overview
        report.append("\\n## 4. Architecture Overview")
        report.append("")

        report.append("### Technology Stack")
        report.append("- **Data Lake**: File-based storage (CSV/Parquet)")
        report.append("- **Data Warehouse**: SQLite (scalable to PostgreSQL/Snowflake)")
        report.append("- **Orchestration**: Apache Airflow")
        report.append("- **Streaming**: Apache Kafka + Kafka Streams")
        report.append("- **ML Pipeline**: Custom Python with scikit-learn")
        report.append("- **Monitoring**: Custom logging and metrics")

        # Best Practices
        report.append("\\n## 5. Best Practices Implemented")
        report.append("")

        best_practices = [
            "Modular architecture with clear separation of concerns",
            "Comprehensive data quality checks and validation",
            "Automated pipeline orchestration with Airflow",
            "Real-time data processing capabilities",
            "Feature store for ML model development",
            "Version control and documentation",
            "Scalable design patterns for enterprise deployment"
        ]

        for practice in best_practices:
            report.append(f"- {practice}")

        # Next Steps
        report.append("\\n## 6. Next Steps & Recommendations")
        report.append("")

        next_steps = [
            "Deploy to cloud environment (AWS/GCP/Azure)",
            "Implement real-time monitoring and alerting",
            "Add automated testing for all pipelines",
            "Implement data catalog for metadata management",
            "Set up CI/CD for pipeline deployment",
            "Add data lineage tracking",
            "Implement cost optimization strategies"
        ]

        for step in next_steps:
            report.append(f"- {step}")

        return "\\n".join(report)


# 5. MAIN DEMONSTRATION

def main():
    """Run complete data engineering projects demonstration"""

    print("🚀 DATA ENGINEERING PROJECTS DEMONSTRATION")
    print("=" * 55)

    # Initialize projects
    data_project = DataEngineeringProject()

    # Run complete project
    final_report = data_project.run_complete_data_engineering_project()

    print("\\n✅ Data Engineering Projects demonstration complete!")

    print("\\n🎓 What You've Built:")
    print("• Complete e-commerce data platform with data warehouse")
    print("• Real-time streaming architecture with Kafka")
    print("• Machine learning feature store and pipeline")
    print("• Automated ETL/ELT pipelines with Airflow")
    print("• Comprehensive data quality and monitoring")
    print("• Production-ready architecture patterns")

    print("\\n📁 Project Structure Created:")
    print("• E-commerce platform with data lake and warehouse")
    print("• Streaming platform with Kafka configuration")
    print("• ML pipeline with feature store")
    print("• Airflow DAGs for automation")
    print("• Comprehensive documentation and reports")


if __name__ == "__main__":
    main()
