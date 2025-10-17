"""
Object-Oriented Programming & Complexity Analysis Examples
Demonstrating OOP principles, design patterns, and performance analysis
"""

import time
import cProfile
import pstats
from abc import ABC, abstractmethod
from typing import List, Dict, Any


# 1. OOP Principles Demonstration

class Animal(ABC):
    """Abstract base class demonstrating abstraction and inheritance"""

    def __init__(self, name: str, age: int):
        self.name = name
        self.age = age

    @abstractmethod
    def speak(self) -> str:
        """Abstract method - must be implemented by subclasses"""
        pass

    def describe(self) -> str:
        """Encapsulation - accessing private attributes through methods"""
        return f"I am {self.name}, a {self._get_species()}, aged {self.age}"

    @abstractmethod
    def _get_species(self) -> str:
        """Protected method - only accessible within class hierarchy"""
        pass


class Dog(Animal):
    """Concrete class demonstrating inheritance and polymorphism"""

    def __init__(self, name: str, age: int, breed: str):
        super().__init__(name, age)
        self.breed = breed

    def speak(self) -> str:
        return "Woof!"

    def _get_species(self) -> str:
        return f"dog ({self.breed})"


class Cat(Animal):
    """Another concrete class showing polymorphism"""

    def speak(self) -> str:
        return "Meow!"

    def _get_species(self) -> str:
        return "cat"


# 2. Design Patterns Implementation

class Singleton:
    """Singleton Pattern - ensures only one instance exists"""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


class DatabaseConnection(Singleton):
    """Singleton applied to database connection"""

    def __init__(self):
        self.connected = False

    def connect(self):
        if not self.connected:
            print("Connecting to database...")
            self.connected = True
        else:
            print("Already connected")


class ShapeFactory:
    """Factory Pattern - creates objects without specifying exact classes"""

    @staticmethod
    def create_shape(shape_type: str, *args, **kwargs):
        shapes = {
            'circle': Circle,
            'rectangle': Rectangle,
            'square': Square
        }

        if shape_type.lower() not in shapes:
            raise ValueError(f"Unknown shape type: {shape_type}")

        return shapes[shape_type.lower()](*args, **kwargs)


class Shape(ABC):
    @abstractmethod
    def area(self) -> float:
        pass

    @abstractmethod
    def perimeter(self) -> float:
        pass


class Circle(Shape):
    def __init__(self, radius: float):
        self.radius = radius

    def area(self) -> float:
        return 3.14159 * self.radius ** 2

    def perimeter(self) -> float:
        return 2 * 3.14159 * self.radius


class Rectangle(Shape):
    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height

    def area(self) -> float:
        return self.width * self.height

    def perimeter(self) -> float:
        return 2 * (self.width + self.height)


class Square(Rectangle):
    """Demonstrates inheritance - Square is a special Rectangle"""
    def __init__(self, side: float):
        super().__init__(side, side)


# 3. Complexity Analysis Examples

class ComplexityAnalyzer:
    """Analyzes time complexity of different algorithms"""

    @staticmethod
    def analyze_algorithms():
        """Compare different approaches to the same problem"""

        # Generate test data
        sizes = [10, 100, 1000, 10000]
        test_data = {size: list(range(size)) for size in sizes}

        print("=== Complexity Analysis ===")

        for size, data in test_data.items():
            print(f"\nData size: {size}")

            # O(1) - Constant time
            start = time.time()
            _ = data[0] if data else None
            constant_time = time.time() - start

            # O(n) - Linear time
            start = time.time()
            sum(data)
            linear_time = time.time() - start

            # O(n^2) - Quadratic time
            start = time.time()
            for i in range(len(data)):
                for j in range(len(data)):
                    _ = data[i] + data[j]
            quadratic_time = time.time() - start

            print(f"O(1): {constant_time".6f"}s")
            print(f"O(n): {linear_time".6f"}s")
            print(f"O(n²): {quadratic_time".6f"}s")


def bubble_sort_analysis(arr: List[int]) -> List[int]:
    """Bubble sort with step counting for complexity analysis"""
    n = len(arr)
    comparisons = 0

    for i in range(n):
        for j in range(0, n - i - 1):
            comparisons += 1
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]

    print(f"Bubble sort: {comparisons} comparisons for {n} elements")
    return arr


def merge_sort_analysis(arr: List[int]) -> List[int]:
    """Merge sort with recursion depth tracking"""
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort_analysis(arr[:mid])
    right = merge_sort_analysis(arr[mid:])

    return merge_analysis(left, right)


def merge_analysis(left: List[int], right: List[int]) -> List[int]:
    """Helper for merge sort analysis"""
    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


# 4. Performance Profiling Examples

class PerformanceProfiler:
    """Demonstrates profiling techniques"""

    @staticmethod
    def profile_function():
        """Example function to profile"""

        def fibonacci_recursive(n):
            """Recursive fibonacci - exponential time complexity"""
            if n <= 1:
                return n
            return fibonacci_recursive(n - 1) + fibonacci_recursive(n - 2)

        def fibonacci_iterative(n):
            """Iterative fibonacci - linear time complexity"""
            if n <= 1:
                return n

            a, b = 0, 1
            for _ in range(2, n + 1):
                a, b = b, a + b
            return b

        # Profile recursive version
        print("=== Profiling Recursive Fibonacci ===")
        profiler = cProfile.Profile()
        profiler.enable()
        result1 = fibonacci_recursive(30)
        profiler.disable()
        stats1 = pstats.Stats(profiler)
        stats1.sort_stats('cumulative')
        stats1.print_stats(10)

        # Profile iterative version
        print("\n=== Profiling Iterative Fibonacci ===")
        profiler = cProfile.Profile()
        profiler.enable()
        result2 = fibonacci_iterative(1000)
        profiler.disable()
        stats2 = pstats.Stats(profiler)
        stats2.sort_stats('cumulative')
        stats2.print_stats(10)

        print(f"\nRecursive result (n=30): {result1}")
        print(f"Iterative result (n=1000): {result2}")


# 5. SOLID Principles Examples

class OrderProcessor:
    """Demonstrates SOLID principles"""

    def __init__(self, payment_processor, inventory_manager, notification_service):
        # Dependency Inversion - depend on abstractions, not concretions
        self.payment_processor = payment_processor
        self.inventory_manager = inventory_manager
        self.notification_service = notification_service

    def process_order(self, order):
        """Single Responsibility - only handles order processing logic"""
        try:
            # Check inventory
            if not self.inventory_manager.check_availability(order.items):
                raise ValueError("Items not available")

            # Process payment
            payment_result = self.payment_processor.process_payment(order.payment_info)

            # Update inventory
            self.inventory_manager.update_inventory(order.items)

            # Send notification
            self.notification_service.send_confirmation(order.customer_email)

            return {"status": "success", "payment_id": payment_result["id"]}

        except Exception as e:
            self.notification_service.send_failure_notification(order.customer_email, str(e))
            return {"status": "failed", "error": str(e)}


# Interfaces (using ABC for dependency inversion)
class PaymentProcessor(ABC):
    @abstractmethod
    def process_payment(self, payment_info):
        pass


class InventoryManager(ABC):
    @abstractmethod
    def check_availability(self, items):
        pass

    @abstractmethod
    def update_inventory(self, items):
        pass


class NotificationService(ABC):
    @abstractmethod
    def send_confirmation(self, email):
        pass

    @abstractmethod
    def send_failure_notification(self, email, error):
        pass


# 6. Memory Management and Optimization

class MemoryAnalyzer:
    """Analyzes memory usage patterns"""

    def __init__(self):
        self.data = []

    def inefficient_method(self, size: int):
        """Creates many temporary objects"""
        for i in range(size):
            temp_list = [i] * 1000  # Creates new list each iteration
            self.data.append(sum(temp_list))

    def efficient_method(self, size: int):
        """Reuses objects efficiently"""
        temp_list = [0] * 1000  # Create once, reuse
        for i in range(size):
            for j in range(1000):
                temp_list[j] = i
            self.data.append(sum(temp_list))


# Example usage and demonstrations
if __name__ == "__main__":
    # OOP Examples
    animals = [Dog("Buddy", 3, "Golden Retriever"), Cat("Whiskers", 2)]
    for animal in animals:
        print(f"{animal.name}: {animal.speak()} - {animal.describe()}")

    # Design Patterns
    db1 = DatabaseConnection()
    db2 = DatabaseConnection()
    print(f"Same instance: {db1 is db2}")  # Should be True

    circle = ShapeFactory.create_shape("circle", 5)
    print(f"Circle area: {circle.area()}")

    # Complexity Analysis
    ComplexityAnalyzer.analyze_algorithms()

    # Performance Profiling
    PerformanceProfiler.profile_function()

    # SOLID Principles
    print("\n=== SOLID Principles Demo ===")
    print("Order processing system initialized with dependency injection")
