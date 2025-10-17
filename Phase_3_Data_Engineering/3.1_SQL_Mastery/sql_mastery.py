"""
SQL Mastery: Advanced SQL Concepts, Query Optimization, and PostgreSQL
Comprehensive guide to advanced SQL techniques with practical examples
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
import time


# 1. ADVANCED SQL CONCEPTS

class AdvancedSQL:
    """Comprehensive advanced SQL implementations"""

    def __init__(self, db_path: str = ":memory:"):
        """Initialize with database connection"""
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_sample_data()

    def _create_sample_data(self):
        """Create comprehensive sample datasets for SQL practice"""

        # Create tables
        tables_sql = """
        -- Customers table
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            email TEXT UNIQUE,
            registration_date DATE,
            country TEXT,
            age INTEGER,
            total_orders INTEGER DEFAULT 0,
            total_spent DECIMAL(10,2) DEFAULT 0.0
        );

        -- Products table
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT,
            price DECIMAL(8,2),
            stock_quantity INTEGER,
            supplier_id INTEGER
        );

        -- Orders table
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            order_date DATE,
            total_amount DECIMAL(10,2),
            status TEXT CHECK (status IN ('pending', 'processing', 'shipped', 'delivered', 'cancelled')),
            shipping_address TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        -- Order items table
        CREATE TABLE IF NOT EXISTS order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id INTEGER,
            product_id INTEGER,
            quantity INTEGER,
            unit_price DECIMAL(8,2),
            discount DECIMAL(5,2) DEFAULT 0.0,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );

        -- Reviews table
        CREATE TABLE IF NOT EXISTS reviews (
            review_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            product_id INTEGER,
            rating INTEGER CHECK (rating >= 1 AND rating <= 5),
            review_date DATE,
            comment TEXT,
            helpful_votes INTEGER DEFAULT 0,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );
        """

        self.conn.executescript(tables_sql)

        # Insert sample data
        sample_data_sql = """
        -- Sample customers
        INSERT OR IGNORE INTO customers VALUES
        (1, 'John', 'Doe', 'john.doe@email.com', '2022-01-15', 'USA', 28, 3, 299.50),
        (2, 'Jane', 'Smith', 'jane.smith@email.com', '2022-02-20', 'Canada', 34, 5, 549.75),
        (3, 'Bob', 'Johnson', 'bob.j@email.com', '2022-03-10', 'UK', 45, 2, 199.00),
        (4, 'Alice', 'Williams', 'alice.w@email.com', '2022-01-30', 'Australia', 31, 4, 399.25),
        (5, 'Charlie', 'Brown', 'charlie.b@email.com', '2022-04-05', 'USA', 29, 1, 89.99);

        -- Sample products
        INSERT OR IGNORE INTO products VALUES
        (1, 'Laptop Pro', 'Electronics', 1299.99, 50, 1),
        (2, 'Wireless Mouse', 'Electronics', 29.99, 200, 2),
        (3, 'Office Chair', 'Furniture', 249.99, 30, 3),
        (4, 'Coffee Mug', 'Home', 14.99, 500, 4),
        (5, 'Desk Lamp', 'Home', 49.99, 100, 3);

        -- Sample orders
        INSERT OR IGNORE INTO orders VALUES
        (1, 1, '2023-01-15', 1329.98, 'delivered', '123 Main St, USA'),
        (2, 2, '2023-01-20', 279.98, 'delivered', '456 Oak Ave, Canada'),
        (3, 1, '2023-02-10', 249.99, 'shipped', '123 Main St, USA'),
        (4, 4, '2023-02-15', 64.98, 'processing', '789 Pine Rd, Australia'),
        (5, 3, '2023-03-01', 29.99, 'cancelled', '321 Elm St, UK');

        -- Sample order items
        INSERT OR IGNORE INTO order_items VALUES
        (1, 1, 1, 1, 1299.99, 0.0),
        (2, 1, 2, 1, 29.99, 0.0),
        (3, 2, 2, 2, 29.99, 5.0),
        (4, 2, 4, 5, 14.99, 0.0),
        (5, 3, 3, 1, 249.99, 0.0),
        (6, 4, 4, 2, 14.99, 2.0),
        (7, 4, 5, 1, 49.99, 0.0);

        -- Sample reviews
        INSERT OR IGNORE INTO reviews VALUES
        (1, 1, 1, 5, '2023-01-16', 'Excellent laptop, very fast!', 12),
        (2, 2, 2, 4, '2023-01-21', 'Good mouse, comfortable grip', 8),
        (3, 1, 3, 3, '2023-02-11', 'Chair is okay, could be more comfortable', 3),
        (4, 4, 4, 5, '2023-02-16', 'Love these mugs, perfect size!', 15);
        """

        self.conn.executescript(sample_data_sql)
        self.conn.commit()

    def execute_query(self, query: str, params: Tuple = ()) -> List[Dict]:
        """Execute SQL query and return results as list of dictionaries"""
        cursor = self.conn.execute(query, params)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]
        return results

    def demonstrate_ctes(self):
        """Demonstrate Common Table Expressions (CTEs)"""

        print("📋 Common Table Expressions (CTEs)")
        print("-" * 40)

        # CTE for customer order summary
        cte_query = """
        WITH customer_order_summary AS (
            SELECT
                c.customer_id,
                c.first_name || ' ' || c.last_name as customer_name,
                COUNT(o.order_id) as total_orders,
                SUM(o.total_amount) as total_spent,
                AVG(o.total_amount) as avg_order_value
            FROM customers c
            LEFT JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.customer_id, c.first_name, c.last_name
        ),
        high_value_customers AS (
            SELECT *
            FROM customer_order_summary
            WHERE total_spent > 300
        )
        SELECT
            hvc.customer_name,
            hvc.total_orders,
            hvc.total_spent,
            hvc.avg_order_value,
            CASE
                WHEN hvc.total_spent > 500 THEN 'VIP'
                WHEN hvc.total_spent > 300 THEN 'Premium'
                ELSE 'Regular'
            END as customer_tier
        FROM high_value_customers hvc
        ORDER BY hvc.total_spent DESC;
        """

        results = self.execute_query(cte_query)
        print("High-value customers with order summary:")
        for row in results:
            print(f"  {row['customer_name']}: ${row['total_spent']".2f"} ({row['customer_tier']})")

        return results

    def demonstrate_window_functions(self):
        """Demonstrate window functions"""

        print("\\n🪟 Window Functions")
        print("-" * 20)

        # Window functions for ranking and analytics
        window_query = """
        SELECT
            product_name,
            category,
            price,
            -- Row number within category
            ROW_NUMBER() OVER (PARTITION BY category ORDER BY price DESC) as price_rank,
            -- Rank with ties
            RANK() OVER (PARTITION BY category ORDER BY price DESC) as price_rank_with_ties,
            -- Dense rank
            DENSE_RANK() OVER (PARTITION BY category ORDER BY price DESC) as dense_price_rank,
            -- Running total of stock
            SUM(stock_quantity) OVER (ORDER BY product_id) as running_stock_total,
            -- Moving average price by category
            AVG(price) OVER (PARTITION BY category ORDER BY price ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) as moving_avg_price,
            -- First and last price in category
            FIRST_VALUE(price) OVER (PARTITION BY category ORDER BY price) as cheapest_in_category,
            LAST_VALUE(price) OVER (PARTITION BY category ORDER BY price) as most_expensive_in_category
        FROM products
        ORDER BY category, price DESC;
        """

        results = self.execute_query(window_query)
        print("Product analytics with window functions:")
        for row in results:
            print(f"  {row['product_name']}: ${row['price']".2f"} (Rank: {row['price_rank']})")

        return results

    def demonstrate_subqueries(self):
        """Demonstrate subqueries and nested queries"""

        print("\\n🔍 Subqueries and Nested Queries")
        print("-" * 35)

        # Complex subquery example
        subquery_example = """
        SELECT
            c.first_name,
            c.last_name,
            c.total_orders,
            c.total_spent,
            -- Customers who spent more than average
            CASE WHEN c.total_spent > (SELECT AVG(total_spent) FROM customers) THEN 'Above Average'
                 ELSE 'Below Average' END as spending_category,
            -- Products they bought (using EXISTS)
            EXISTS(SELECT 1 FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
                   WHERE o.customer_id = c.customer_id AND oi.product_id = 1) as bought_laptop,
            -- Their most expensive order (correlated subquery)
            (SELECT MAX(total_amount) FROM orders WHERE customer_id = c.customer_id) as max_order_amount
        FROM customers c
        WHERE c.total_spent > (
            SELECT AVG(total_spent) * 0.8 FROM customers
        )
        ORDER BY c.total_spent DESC;
        """

        results = self.execute_query(subquery_example)
        print("Customer analysis with subqueries:")
        for row in results:
            print(f"  {row['first_name']} {row['last_name']}: ${row['total_spent']".2f"} ({row['spending_category']})")

        return results

    def demonstrate_joins(self):
        """Demonstrate advanced join techniques"""

        print("\\n🔗 Advanced Join Techniques")
        print("-" * 30)

        # Multiple joins with aggregations
        join_query = """
        SELECT
            p.product_name,
            p.category,
            COUNT(DISTINCT o.order_id) as times_ordered,
            COUNT(DISTINCT oi.order_item_id) as total_units_sold,
            SUM(oi.quantity * oi.unit_price) as total_revenue,
            AVG(r.rating) as avg_rating,
            -- Left join to include products never ordered
            COUNT(o.order_id) as orders_with_reviews
        FROM products p
        LEFT JOIN order_items oi ON p.product_id = oi.product_id
        LEFT JOIN orders o ON oi.order_id = o.order_id
        LEFT JOIN reviews r ON p.product_id = r.product_id
        GROUP BY p.product_id, p.product_name, p.category
        ORDER BY total_revenue DESC NULLS LAST;
        """

        results = self.execute_query(join_query)
        print("Product performance analysis:")
        for row in results:
            revenue = row['total_revenue'] or 0
            rating = row['avg_rating'] or 0
            print(f"  {row['product_name']}: ${revenue".2f"} (Rating: {rating".1f"})")

        return results

    def demonstrate_query_optimization(self):
        """Demonstrate query optimization techniques"""

        print("\\n⚡ Query Optimization")
        print("-" * 20)

        # Create indexes for optimization
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_customers_country ON customers(country);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_date ON orders(order_date);")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_order_items_product ON order_items(product_id);")
        self.conn.commit()

        # Before optimization: Full table scan
        start_time = time.time()
        inefficient_query = """
        SELECT c.first_name, c.last_name, o.total_amount, o.order_date
        FROM customers c, orders o
        WHERE c.customer_id = o.customer_id
        AND c.country = 'USA'
        AND o.order_date >= '2023-01-01'
        ORDER BY o.order_date DESC;
        """
        results_before = self.execute_query(inefficient_query)
        time_before = time.time() - start_time

        # After optimization: Using indexes
        start_time = time.time()
        optimized_query = """
        SELECT c.first_name, c.last_name, o.total_amount, o.order_date
        FROM customers c
        INNER JOIN orders o ON c.customer_id = o.customer_id
        WHERE c.country = 'USA'
        AND o.order_date >= '2023-01-01'
        ORDER BY o.order_date DESC;
        """
        results_after = self.execute_query(optimized_query)
        time_after = time.time() - start_time

        print(f"Inefficient query time: {time_before".6f"}s")
        print(f"Optimized query time: {time_after".6f"}s")
        print(f"Performance improvement: {time_before/time_after".2f"}x faster")

        print(f"\\nResults (first 3 rows):")
        for row in results_after[:3]:
            print(f"  {row['first_name']} {row['last_name']}: ${row['total_amount']".2f"} on {row['order_date']}")

        return results_after

    def demonstrate_analytical_queries(self):
        """Demonstrate analytical and reporting queries"""

        print("\\n📊 Analytical Queries")
        print("-" * 20)

        # Complex analytical query
        analytical_query = """
        WITH monthly_sales AS (
            SELECT
                strftime('%Y-%m', o.order_date) as month,
                COUNT(DISTINCT o.customer_id) as unique_customers,
                COUNT(o.order_id) as total_orders,
                SUM(o.total_amount) as total_revenue,
                AVG(o.total_amount) as avg_order_value,
                -- Customer retention calculation
                LAG(COUNT(DISTINCT o.customer_id)) OVER (ORDER BY strftime('%Y-%m', o.order_date)) as prev_month_customers
            FROM orders o
            WHERE o.order_date >= '2023-01-01'
            GROUP BY strftime('%Y-%m', o.order_date)
        ),
        product_performance AS (
            SELECT
                p.product_name,
                p.category,
                SUM(oi.quantity) as total_units_sold,
                SUM(oi.quantity * oi.unit_price) as total_revenue,
                AVG(oi.unit_price) as avg_selling_price,
                COUNT(DISTINCT o.customer_id) as unique_buyers
            FROM products p
            JOIN order_items oi ON p.product_id = oi.product_id
            JOIN orders o ON oi.order_id = o.order_id
            GROUP BY p.product_id, p.product_name, p.category
        )
        SELECT
            ms.month,
            ms.total_revenue,
            ms.total_orders,
            ROUND(ms.total_revenue / ms.total_orders, 2) as avg_order_value,
            ROUND(CAST(ms.unique_customers AS FLOAT) / NULLIF(ms.prev_month_customers, 0) * 100, 2) as retention_rate,
            pp.product_name,
            pp.total_revenue as product_revenue
        FROM monthly_sales ms
        CROSS JOIN (
            SELECT product_name, total_revenue
            FROM product_performance
            ORDER BY total_revenue DESC
            LIMIT 1
        ) pp
        ORDER BY ms.month;
        """

        results = self.execute_query(analytical_query)
        print("Monthly sales and top product performance:")
        for row in results:
            retention = row['retention_rate'] or 0
            print(f"  {row['month']}: ${row['total_revenue']".2f"} (Top: {row['product_name']}, Retention: {retention}%)")

        return results

    def create_performance_dashboard(self):
        """Create SQL queries for performance dashboard"""

        print("\\n📈 Performance Dashboard Queries")
        print("-" * 35)

        dashboard_queries = {
            'kpi_summary': """
                SELECT
                    COUNT(DISTINCT customer_id) as total_customers,
                    COUNT(order_id) as total_orders,
                    SUM(total_amount) as total_revenue,
                    AVG(total_amount) as avg_order_value,
                    COUNT(CASE WHEN status = 'delivered' THEN 1 END) as delivered_orders
                FROM orders;
            """,

            'top_customers': """
                SELECT
                    c.first_name || ' ' || c.last_name as customer_name,
                    COUNT(o.order_id) as order_count,
                    SUM(o.total_amount) as total_spent,
                    MAX(o.order_date) as last_order_date
                FROM customers c
                JOIN orders o ON c.customer_id = o.customer_id
                GROUP BY c.customer_id, c.first_name, c.last_name
                ORDER BY total_spent DESC
                LIMIT 5;
            """,

            'product_popularity': """
                SELECT
                    p.product_name,
                    COUNT(oi.order_item_id) as times_ordered,
                    SUM(oi.quantity) as total_quantity_sold,
                    AVG(r.rating) as avg_rating
                FROM products p
                LEFT JOIN order_items oi ON p.product_id = oi.product_id
                LEFT JOIN reviews r ON p.product_id = r.product_id
                GROUP BY p.product_id, p.product_name
                ORDER BY times_ordered DESC;
            """,

            'monthly_trends': """
                SELECT
                    strftime('%Y-%m', order_date) as month,
                    COUNT(*) as orders,
                    SUM(total_amount) as revenue,
                    COUNT(DISTINCT customer_id) as unique_customers
                FROM orders
                GROUP BY strftime('%Y-%m', order_date)
                ORDER BY month;
            """
        }

        dashboard_data = {}
        for metric, query in dashboard_queries.items():
            results = self.execute_query(query)
            dashboard_data[metric] = results
            print(f"\\n{metric.replace('_', ' ').title()}:")
            for row in results:
                if metric == 'kpi_summary':
                    print(f"  Total Revenue: ${row['total_revenue']".2f"}")
                    print(f"  Total Orders: {row['total_orders']}")
                    print(f"  Avg Order Value: ${row['avg_order_value']".2f"}")
                elif metric == 'top_customers':
                    print(f"  {row['customer_name']}: {row['order_count']} orders (${row['total_spent']".2f"})")
                elif metric == 'product_popularity':
                    print(f"  {row['product_name']}: {row['times_ordered']} orders")
                elif metric == 'monthly_trends':
                    print(f"  {row['month']}: {row['orders']} orders (${row['revenue']".2f"})")

        return dashboard_data

    def close(self):
        """Close database connection"""
        self.conn.close()


# 2. QUERY OPTIMIZATION STRATEGIES

class QueryOptimizer:
    """Query optimization strategies and best practices"""

    @staticmethod
    def analyze_query_performance():
        """Analyze and optimize query performance"""

        print("\\n🔍 Query Performance Analysis")
        print("-" * 30)

        # Create larger dataset for performance testing
        conn = sqlite3.connect(":memory:")
        conn.execute("""
        CREATE TABLE large_orders AS
        SELECT * FROM orders
        UNION ALL SELECT * FROM orders
        UNION ALL SELECT * FROM orders
        UNION ALL SELECT * FROM orders
        UNION ALL SELECT * FROM orders;
        """)

        # Test different query approaches
        queries = {
            "Suboptimal (no index)": """
                SELECT c.first_name, c.last_name, o.total_amount
                FROM customers c, large_orders o
                WHERE c.customer_id = o.customer_id
                AND c.country = 'USA'
                ORDER BY o.total_amount DESC;
            """,

            "Optimized (with JOIN)": """
                SELECT c.first_name, c.last_name, o.total_amount
                FROM customers c
                INNER JOIN large_orders o ON c.customer_id = o.customer_id
                WHERE c.country = 'USA'
                ORDER BY o.total_amount DESC;
            """,

            "With Index": """
                CREATE INDEX IF NOT EXISTS idx_large_orders_customer_amount
                ON large_orders(customer_id, total_amount);

                SELECT c.first_name, c.last_name, o.total_amount
                FROM customers c
                INNER JOIN large_orders o ON c.customer_id = o.customer_id
                WHERE c.country = 'USA'
                ORDER BY o.total_amount DESC;
            """
        }

        print("Performance comparison:")
        for name, query in queries.items():
            start_time = time.time()

            if "CREATE INDEX" in query:
                conn.execute(query.replace("CREATE INDEX IF NOT EXISTS idx_large_orders_customer_amount ON large_orders(customer_id, total_amount); SELECT...", ""))
                continue

            cursor = conn.execute(query)
            results = cursor.fetchall()
            execution_time = time.time() - start_time

            print(f"  {name}: {execution_time".6f"}s ({len(results)} rows)")

        conn.close()

    @staticmethod
    def explain_query_plan():
        """Demonstrate query execution plan analysis"""

        print("\\n📋 Query Execution Plan Analysis")
        print("-" * 35)

        # Note: SQLite uses EXPLAIN QUERY PLAN, PostgreSQL uses EXPLAIN ANALYZE
        conn = sqlite3.connect(":memory:")

        # Create test tables
        conn.execute("""
        CREATE TABLE test_customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
        CREATE TABLE test_orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount DECIMAL);

        INSERT INTO test_customers VALUES (1, 'John', 'USA'), (2, 'Jane', 'Canada');
        INSERT INTO test_orders VALUES (1, 1, 100.00), (2, 2, 200.00);
        """)

        # Analyze query plan
        query = """
        SELECT c.name, o.amount
        FROM test_customers c
        LEFT JOIN test_orders o ON c.id = o.customer_id
        WHERE c.country = 'USA';
        """

        print("Query execution plan:")
        cursor = conn.execute(f"EXPLAIN QUERY PLAN {query}")
        for row in cursor.fetchall():
            print(f"  {row}")

        # Execute the query
        print("\\nQuery results:")
        cursor = conn.execute(query)
        for row in cursor.fetchall():
            print(f"  {row}")

        conn.close()

    @staticmethod
    def indexing_strategies():
        """Demonstrate indexing strategies"""

        print("\\n📌 Indexing Strategies")
        print("-" * 20)

        strategies = {
            "Single Column Index": "CREATE INDEX idx_customers_email ON customers(email);",
            "Composite Index": "CREATE INDEX idx_orders_customer_date ON orders(customer_id, order_date);",
            "Partial Index": "CREATE INDEX idx_active_orders ON orders(total_amount) WHERE status = 'delivered';",
            "Unique Index": "CREATE UNIQUE INDEX idx_products_name ON products(product_name);",
            "Expression Index": "CREATE INDEX idx_customer_names_lower ON customers(LOWER(first_name || ' ' || last_name));"
        }

        print("Common indexing strategies:")
        for name, strategy in strategies.items():
            print(f"  {name}:")
            print(f"    {strategy}")

        # Demonstrate index usage
        print("\\nIndex usage examples:")
        print("  • Email lookups: Fast with idx_customers_email")
        print("  • Customer order history: Optimized with idx_orders_customer_date")
        print("  • Active order analysis: Efficient with idx_active_orders")
        print("  • Product name searches: Fast with idx_products_name")
        print("  • Case-insensitive name searches: Enabled with idx_customer_names_lower")


# 3. POSTGRESQL-SPECIFIC FEATURES

class PostgreSQLFeatures:
    """PostgreSQL-specific advanced features"""

    @staticmethod
    def demonstrate_postgresql_features():
        """Demonstrate PostgreSQL-specific features"""

        print("\\n🐘 PostgreSQL-Specific Features")
        print("-" * 35)

        # Note: These would work in PostgreSQL, showing syntax for reference
        postgresql_features = {
            "Array Operations": """
                -- PostgreSQL arrays
                SELECT product_id, ARRAY_AGG(order_id) as order_ids
                FROM order_items
                GROUP BY product_id;

                -- Array contains check
                SELECT * FROM products
                WHERE supplier_id = ANY(ARRAY[1,2,3]);
            """,

            "JSON Operations": """
                -- JSON data handling
                SELECT json_build_object(
                    'product_name', product_name,
                    'orders', (
                        SELECT json_agg(
                            json_build_object(
                                'order_id', oi.order_id,
                                'quantity', oi.quantity
                            )
                        )
                        FROM order_items oi
                        WHERE oi.product_id = p.product_id
                    )
                ) as product_summary
                FROM products p;
            """,

            "Full-Text Search": """
                -- Full-text search
                SELECT product_name, ts_rank(
                    to_tsvector('english', product_name || ' ' || category),
                    plainto_tsquery('english', 'laptop')
                ) as rank
                FROM products
                WHERE to_tsvector('english', product_name || ' ' || category)
                      @@ plainto_tsquery('english', 'laptop')
                ORDER BY rank DESC;
            """,

            "Window Function Frames": """
                -- Advanced window functions
                SELECT
                    product_name,
                    total_sold,
                    AVG(total_sold) OVER (
                        ORDER BY total_sold
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) as running_avg,
                    ROW_NUMBER() OVER (ORDER BY total_sold DESC) as sales_rank
                FROM (
                    SELECT product_name, SUM(quantity) as total_sold
                    FROM products p JOIN order_items oi ON p.product_id = oi.product_id
                    GROUP BY product_name
                ) sales;
            """
        }

        print("PostgreSQL advanced features (syntax examples):")
        for feature, sql in postgresql_features.items():
            print(f"\\n{feature}:")
            print(f"  {sql.replace(chr(10), chr(10) + '  ')}")


# 4. PRACTICAL SQL PROJECTS

class SQLProjects:
    """Practical SQL projects for hands-on practice"""

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.sql_engine = AdvancedSQL(db_path)

    def ecommerce_analytics(self):
        """Complete e-commerce analytics project"""

        print("\\n🛒 E-Commerce Analytics Project")
        print("-" * 35)

        # Customer segmentation
        segmentation_query = """
        WITH customer_metrics AS (
            SELECT
                c.customer_id,
                c.first_name || ' ' || c.last_name as customer_name,
                COUNT(DISTINCT o.order_id) as order_count,
                SUM(o.total_amount) as total_spent,
                AVG(o.total_amount) as avg_order_value,
                MAX(o.order_date) as last_order_date,
                julianday('now') - julianday(MAX(o.order_date)) as days_since_last_order
            FROM customers c
            LEFT JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.customer_id, c.first_name, c.last_name
        ),
        customer_segments AS (
            SELECT *,
                CASE
                    WHEN total_spent > 500 THEN 'High Value'
                    WHEN total_spent > 200 THEN 'Medium Value'
                    WHEN order_count > 2 THEN 'Frequent Buyer'
                    WHEN days_since_last_order < 30 THEN 'Recent Customer'
                    ELSE 'Standard'
                END as segment
            FROM customer_metrics
        )
        SELECT
            segment,
            COUNT(*) as customer_count,
            AVG(total_spent) as avg_spent,
            AVG(order_count) as avg_orders
        FROM customer_segments
        GROUP BY segment
        ORDER BY avg_spent DESC;
        """

        results = self.sql_engine.execute_query(segmentation_query)
        print("Customer segmentation analysis:")
        for row in results:
            print(f"  {row['segment']}: {row['customer_count']} customers (Avg: ${row['avg_spent']".2f"})")

        return results

    def inventory_management(self):
        """Inventory management and optimization"""

        print("\\n📦 Inventory Management Project")
        print("-" * 35)

        inventory_query = """
        WITH inventory_analysis AS (
            SELECT
                p.product_name,
                p.category,
                p.price,
                p.stock_quantity,
                COALESCE(SUM(oi.quantity), 0) as units_sold,
                -- Stock turnover rate
                CASE WHEN p.stock_quantity > 0 THEN
                    CAST(SUM(oi.quantity) AS FLOAT) / p.stock_quantity
                ELSE 0 END as turnover_rate,
                -- Days of stock remaining (assuming average daily sales)
                CASE WHEN AVG(oi.quantity) > 0 THEN
                    p.stock_quantity / AVG(oi.quantity)
                ELSE 999 END as days_of_stock
            FROM products p
            LEFT JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN orders o ON oi.order_id = o.order_id
            GROUP BY p.product_id, p.product_name, p.category, p.price, p.stock_quantity
        )
        SELECT
            product_name,
            category,
            price,
            stock_quantity,
            units_sold,
            ROUND(turnover_rate, 2) as turnover_rate,
            ROUND(days_of_stock, 1) as days_of_stock,
            CASE
                WHEN days_of_stock < 7 THEN 'URGENT: Reorder immediately'
                WHEN days_of_stock < 30 THEN 'LOW: Plan reorder'
                WHEN days_of_stock > 90 THEN 'OVERSTOCK: Consider discount'
                ELSE 'OPTIMAL'
            END as stock_status
        FROM inventory_analysis
        ORDER BY days_of_stock;
        """

        results = self.sql_engine.execute_query(inventory_query)
        print("Inventory analysis and recommendations:")
        for row in results:
            print(f"  {row['product_name']}: {row['stock_quantity']} in stock ({row['stock_status']})")

        return results

    def sales_performance_analysis(self):
        """Sales performance and trend analysis"""

        print("\\n📈 Sales Performance Analysis")
        print("-" * 35)

        sales_query = """
        WITH monthly_performance AS (
            SELECT
                strftime('%Y-%m', o.order_date) as month,
                COUNT(DISTINCT o.customer_id) as new_customers,
                COUNT(o.order_id) as total_orders,
                SUM(o.total_amount) as monthly_revenue,
                AVG(o.total_amount) as avg_order_value,
                -- Month-over-month growth
                LAG(SUM(o.total_amount)) OVER (ORDER BY strftime('%Y-%m', o.order_date)) as prev_month_revenue
            FROM orders o
            WHERE o.order_date >= '2023-01-01'
            GROUP BY strftime('%Y-%m', o.order_date)
        ),
        product_sales AS (
            SELECT
                p.product_name,
                p.category,
                COUNT(oi.order_item_id) as units_ordered,
                SUM(oi.quantity * oi.unit_price) as revenue,
                AVG(r.rating) as avg_rating,
                COUNT(r.review_id) as review_count
            FROM products p
            JOIN order_items oi ON p.product_id = oi.product_id
            LEFT JOIN reviews r ON p.product_id = r.product_id
            GROUP BY p.product_id, p.product_name, p.category
        )
        SELECT
            mp.month,
            mp.monthly_revenue,
            ROUND(mp.monthly_revenue / NULLIF(mp.prev_month_revenue, 0) * 100 - 100, 2) as growth_rate,
            ps.product_name as top_product,
            ps.revenue as product_revenue
        FROM monthly_performance mp
        CROSS JOIN (
            SELECT product_name, revenue
            FROM product_sales
            ORDER BY revenue DESC
            LIMIT 1
        ) ps
        ORDER BY mp.month;
        """

        results = self.sql_engine.execute_query(sales_query)
        print("Monthly sales performance:")
        for row in results:
            growth = row['growth_rate'] or 0
            print(f"  {row['month']}: ${row['monthly_revenue']".2f"} (Growth: {growth"+.1f"}%)")

        return results

    def close(self):
        """Close database connection"""
        self.sql_engine.close()


# 5. MAIN DEMONSTRATION

def main():
    """Run complete SQL mastery demonstration"""

    print("🚀 SQL MASTERY - ADVANCED CONCEPTS")
    print("=" * 50)

    # Initialize SQL engine
    sql_engine = AdvancedSQL()

    # 1. Advanced SQL Concepts
    print("\\n1. ADVANCED SQL CONCEPTS")
    print("-" * 25)

    sql_engine.demonstrate_ctes()
    sql_engine.demonstrate_window_functions()
    sql_engine.demonstrate_subqueries()
    sql_engine.demonstrate_joins()

    # 2. Query Optimization
    print("\\n2. QUERY OPTIMIZATION")
    print("-" * 20)

    sql_engine.demonstrate_query_optimization()
    QueryOptimizer.analyze_query_performance()
    QueryOptimizer.explain_query_plan()
    QueryOptimizer.indexing_strategies()

    # 3. PostgreSQL Features
    print("\\n3. POSTGRESQL FEATURES")
    print("-" * 22)

    PostgreSQLFeatures.demonstrate_postgresql_features()

    # 4. Practical Projects
    print("\\n4. PRACTICAL PROJECTS")
    print("-" * 20)

    projects = SQLProjects()
    projects.ecommerce_analytics()
    projects.inventory_management()
    projects.sales_performance_analysis()
    projects.close()

    # 5. Performance Dashboard
    print("\\n5. PERFORMANCE DASHBOARD")
    print("-" * 25)

    dashboard_data = sql_engine.create_performance_dashboard()

    print("\\n✅ SQL Mastery demonstration complete!")

    # Close connection
    sql_engine.close()

    print("\\n🎓 Key Learning Outcomes:")
    print("• Mastered CTEs for complex query organization")
    print("• Applied window functions for advanced analytics")
    print("• Implemented sophisticated subqueries and joins")
    print("• Optimized queries with proper indexing strategies")
    print("• Built comprehensive analytical dashboards")
    print("• Understood PostgreSQL-specific features")
    print("• Completed practical e-commerce analytics projects")


if __name__ == "__main__":
    main()
