"""
Advanced Python Concepts: Decorators, Generators, Context Managers
Comprehensive examples of advanced Python features with practical applications
"""

import functools
import time
import logging
from contextlib import contextmanager
from typing import Generator, Any, Callable, Dict
import json
import os


# 1. DECORATORS

def timer_decorator(func: Callable) -> Callable:
    """Basic timer decorator - measures function execution time"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} took {end_time - start_time".4f"} seconds")
        return result

    return wrapper


def cache_decorator(func: Callable) -> Callable:
    """Caching decorator - stores results of expensive function calls"""
    cache = {}

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Create a hashable key from arguments
        key = str(args) + str(sorted(kwargs.items()))

        if key not in cache:
            cache[key] = func(*args, **kwargs)

        return cache[key]

    return wrapper


def retry_decorator(max_retries: int = 3, delay: float = 1.0):
    """Retry decorator - retries function calls on failure"""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries:
                        raise e
                    print(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                    time.sleep(delay)

            return None  # Should never reach here
        return wrapper
    return decorator


def validate_input(*validators):
    """Generic input validation decorator"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for validator, arg in zip(validators, args):
                if not validator(arg):
                    raise ValueError(f"Validation failed for argument: {arg}")
            return func(*args, **kwargs)
        return wrapper
    return decorator


# Class-based decorators
class RateLimiter:
    """Class-based decorator for rate limiting"""

    def __init__(self, calls_per_second: float = 1.0):
        self.calls_per_second = calls_per_second
        self.last_call = 0
        self.min_interval = 1.0 / calls_per_second

    def __call__(self, func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            current_time = time.time()
            time_since_last_call = current_time - self.last_call

            if time_since_last_call < self.min_interval:
                sleep_time = self.min_interval - time_since_last_call
                time.sleep(sleep_time)

            self.last_call = time.time()
            return func(*args, **kwargs)

        return wrapper


# Property decorators for computed attributes
class Circle:
    """Example class using @property decorator"""

    def __init__(self, radius: float):
        self._radius = radius

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float):
        if value <= 0:
            raise ValueError("Radius must be positive")
        self._radius = value

    @property
    def area(self) -> float:
        return 3.14159 * self._radius ** 2

    @property
    def circumference(self) -> float:
        return 2 * 3.14159 * self._radius


# Static and class methods
class MathUtils:
    """Utility class demonstrating @staticmethod and @classmethod"""

    @staticmethod
    def is_prime(n: int) -> bool:
        """Check if number is prime"""
        if n < 2:
            return False
        for i in range(2, int(n**0.5) + 1):
            if n % i == 0:
                return False
        return True

    @classmethod
    def from_string(cls, s: str):
        """Alternative constructor"""
        num = float(s)
        return cls(num)


# 2. GENERATORS

def fibonacci_generator(n: int) -> Generator[int, None, None]:
    """Generator for Fibonacci sequence"""
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b


def file_line_generator(file_path: str) -> Generator[str, None, None]:
    """Generator that yields lines from a file"""
    try:
        with open(file_path, 'r') as file:
            for line in file:
                yield line.strip()
    except FileNotFoundError:
        print(f"File {file_path} not found")


def infinite_counter(start: int = 0, step: int = 1) -> Generator[int, None, None]:
    """Infinite generator example"""
    current = start
    while True:
        yield current
        current += step


def chunk_generator(data: list, chunk_size: int) -> Generator[list, None, None]:
    """Generator that yields chunks of data"""
    for i in range(0, len(data), chunk_size):
        yield data[i:i + chunk_size]


class DataProcessor:
    """Class demonstrating generator methods"""

    def __init__(self, data: list):
        self.data = data

    def process_in_batches(self, batch_size: int = 10) -> Generator[list, None, None]:
        """Process data in batches"""
        for i in range(0, len(self.data), batch_size):
            batch = self.data[i:i + batch_size]
            # Simulate processing
            processed_batch = [x * 2 for x in batch]
            yield processed_batch

    def filter_generator(self, condition_func) -> Generator[Any, None, None]:
        """Generator method for filtering"""
        for item in self.data:
            if condition_func(item):
                yield item


# 3. CONTEXT MANAGERS

class DatabaseConnection:
    """Custom context manager for database connections"""

    def __init__(self, db_name: str):
        self.db_name = db_name
        self.connection = None

    def __enter__(self):
        print(f"Connecting to database: {self.db_name}")
        self.connection = f"mock_connection_to_{self.db_name}"
        return self.connection

    def __exit__(self, exc_type, exc_val, exc_tb):
        print(f"Closing database connection: {self.db_name}")
        self.connection = None
        # Don't suppress exceptions
        return False


class FileManager:
    """Context manager for file operations with error handling"""

    def __init__(self, filename: str, mode: str = 'r'):
        self.filename = filename
        self.mode = mode
        self.file = None

    def __enter__(self):
        try:
            self.file = open(self.filename, self.mode)
            return self.file
        except FileNotFoundError:
            print(f"File {self.filename} not found")
            raise

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()
            print(f"File {self.filename} closed")
        return False


@contextmanager
def timer_context():
    """Context manager using contextlib"""
    start_time = time.time()
    yield
    end_time = time.time()
    print(f"Execution took {end_time - start_time".4f"} seconds")


@contextmanager
def change_directory(new_dir: str):
    """Context manager for changing directories"""
    old_dir = os.getcwd()
    try:
        os.chdir(new_dir)
        yield
    finally:
        os.chdir(old_dir)


# 4. ADVANCED FEATURES AND METACLASSES

class LoggingMeta(type):
    """Metaclass that adds logging to all methods"""

    def __new__(cls, name, bases, namespace):
        # Add logging to all methods
        for key, value in namespace.items():
            if callable(value) and not key.startswith('_'):
                namespace[key] = cls._add_logging(value, key)

        return super().__new__(cls, name, bases, namespace)

    @staticmethod
    def _add_logging(func, method_name):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            print(f"Entering {method_name}")
            result = func(*args, **kwargs)
            print(f"Exiting {method_name}")
            return result
        return wrapper


class Calculator(metaclass=LoggingMeta):
    """Class using the LoggingMeta metaclass"""

    def add(self, a, b):
        return a + b

    def multiply(self, a, b):
        return a * b


# 5. PRACTICAL APPLICATIONS

# Decorator for API rate limiting
def api_rate_limit(calls_per_minute: int = 60):
    """Decorator for API rate limiting"""
    min_interval = 60.0 / calls_per_minute
    last_called = [0.0]  # Use list for mutability

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            current_time = time.time()
            if current_time - last_called[0] < min_interval:
                raise ValueError("Rate limit exceeded")

            last_called[0] = current_time
            return func(*args, **kwargs)
        return wrapper
    return decorator


# Generator for data streaming
def data_stream_simulation():
    """Simulate streaming data"""
    import random

    for i in range(100):
        # Simulate data point
        data_point = {
            'id': i,
            'value': random.random() * 100,
            'timestamp': time.time()
        }
        yield data_point
        time.sleep(0.1)  # Simulate delay


# Context manager for temporary files
@contextmanager
def temporary_file(suffix: str = '', delete: bool = True):
    """Context manager for creating temporary files"""
    import tempfile

    temp_fd, temp_path = tempfile.mkstemp(suffix=suffix)

    try:
        with os.fdopen(temp_fd, 'w') as temp_file:
            yield temp_file, temp_path
    finally:
        if delete and os.path.exists(temp_path):
            os.unlink(temp_path)


# 6. PERFORMANCE COMPARISONS

def list_vs_generator():
    """Compare memory usage: list vs generator"""

    def generate_squares_list(n: int) -> list:
        return [i**2 for i in range(n)]

    def generate_squares_generator(n: int) -> Generator[int, None, None]:
        for i in range(n):
            yield i**2

    print("=== Memory Comparison ===")
    n = 1000000

    # List approach
    start = time.time()
    squares_list = generate_squares_list(n)
    list_time = time.time() - start
    list_memory = len(squares_list) * 28  # Approximate bytes per int

    # Generator approach
    start = time.time()
    squares_gen = list(generate_squares_generator(n))  # Convert to list for fair comparison
    gen_time = time.time() - start
    gen_memory = 88  # Approximate bytes for generator object

    print(f"List: {list_time".4f"}s, ~{list_memory} bytes")
    print(f"Generator: {gen_time".4f"}s, ~{gen_memory} bytes")


# Example usage and demonstrations
if __name__ == "__main__":
    print("=== DECORATORS ===")

    # Timer decorator
    @timer_decorator
    def slow_function():
        time.sleep(0.1)
        return "Done"

    result = slow_function()

    # Cache decorator
    @cache_decorator
    def expensive_computation(n):
        print(f"Computing {n}...")
        return n ** 2

    print("First call:")
    print(expensive_computation(5))
    print("Second call (cached):")
    print(expensive_computation(5))

    # Retry decorator
    @retry_decorator(max_retries=2)
    def unreliable_function():
        import random
        if random.random() < 0.7:
            raise ConnectionError("Network error")
        return "Success!"

    print("Trying unreliable function:")
    print(unreliable_function())

    print("\n=== GENERATORS ===")

    # Fibonacci generator
    print("Fibonacci sequence:")
    for num in fibonacci_generator(10):
        print(num, end=" ")
    print()

    # File processing with generator
    print("\nFile processing example:")
    for line in file_line_generator("test.txt"):
        print(f"Line: {line}")
        break  # Just first line

    print("\n=== CONTEXT MANAGERS ===")

    # Custom context manager
    with DatabaseConnection("test_db") as conn:
        print(f"Using connection: {conn}")

    # Built-in context manager
    with open("test.txt", "w") as f:
        f.write("Hello, World!")

    # Custom context manager with contextlib
    with timer_context():
        time.sleep(0.05)

    print("\n=== ADVANCED FEATURES ===")

    # Property demonstration
    circle = Circle(5)
    print(f"Circle radius: {circle.radius}")
    print(f"Circle area: {circle.area}")
    circle.radius = 10
    print(f"New area: {circle.area}")

    # Metaclass demonstration
    calc = Calculator()
    result = calc.add(3, 5)
    print(f"Calculator result: {result}")

    print("\n=== PERFORMANCE COMPARISON ===")
    list_vs_generator()
