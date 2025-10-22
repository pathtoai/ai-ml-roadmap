"""
Data Structures & Algorithms Implementation Examples
Comprehensive examples covering fundamental data structures and algorithms
"""

# Array-based implementations
class ArrayStack:
    """Stack implementation using Python list"""
    def __init__(self):
        self._data = []

    def push(self, item):
        self._data.append(item)

    def pop(self):
        if self.is_empty():
            raise IndexError("Stack is empty")
        return self._data.pop()

    def peek(self):
        if self.is_empty():
            raise IndexError("Stack is empty")
        return self._data[-1]

    def is_empty(self):
        return len(self._data) == 0

    def size(self):
        return len(self._data)


class ArrayQueue:
    """Queue implementation using Python list"""
    def __init__(self):
        self._data = []

    def enqueue(self, item):
        self._data.append(item)

    def dequeue(self):
        if self.is_empty():
            raise IndexError("Queue is empty")
        return self._data.pop(0)

    def front(self):
        if self.is_empty():
            raise IndexError("Queue is empty")
        return self._data[0]

    def is_empty(self):
        return len(self._data) == 0

    def size(self):
        return len(self._data)


# Linked List implementation
class Node:
    def __init__(self, data=None, next=None):
        self.data = data
        self.next = next


class LinkedList:
    def __init__(self):
        self.head = None
        self.size = 0

    def append(self, data):
        new_node = Node(data)
        if not self.head:
            self.head = new_node
        else:
            current = self.head
            while current.next:
                current = current.next
            current.next = new_node
        self.size += 1

    def prepend(self, data):
        new_node = Node(data, self.head)
        self.head = new_node
        self.size += 1

    def delete(self, data):
        if not self.head:
            return

        if self.head.data == data:
            self.head = self.head.next
            self.size -= 1
            return

        current = self.head
        while current.next:
            if current.next.data == data:
                current.next = current.next.next
                self.size -= 1
                return
            current = current.next

    def find(self, data):
        current = self.head
        while current:
            if current.data == data:
                return current
            current = current.next
        return None

    def print_list(self):
        current = self.head
        while current:
            print(current.data, end=" -> ")
            current = current.next
        print("None")


# Binary Tree implementation
class TreeNode:
    def __init__(self, data):
        self.data = data
        self.left = None
        self.right = None


class BinarySearchTree:
    def __init__(self):
        self.root = None

    def insert(self, data):
        if not self.root:
            self.root = TreeNode(data)
        else:
            self._insert_recursive(self.root, data)

    def _insert_recursive(self, node, data):
        if data < node.data:
            if node.left is None:
                node.left = TreeNode(data)
            else:
                self._insert_recursive(node.left, data)
        else:
            if node.right is None:
                node.right = TreeNode(data)
            else:
                self._insert_recursive(node.right, data)

    def search(self, data):
        return self._search_recursive(self.root, data)

    def _search_recursive(self, node, data):
        if node is None or node.data == data:
            return node
        if data < node.data:
            return self._search_recursive(node.left, data)
        return self._search_recursive(node.right, data)

    def inorder_traversal(self):
        result = []
        self._inorder_recursive(self.root, result)
        return result

    def _inorder_recursive(self, node, result):
        if node:
            self._inorder_recursive(node.left, result)
            result.append(node.data)
            self._inorder_recursive(node.right, result)


# Hash Table implementation
class HashTable:
    def __init__(self, size=10):
        self.size = size
        self.table = [[] for _ in range(size)]

    def _hash(self, key):
        return hash(key) % self.size

    def put(self, key, value):
        hash_key = self._hash(key)
        bucket = self.table[hash_key]

        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return

        bucket.append((key, value))

    def get(self, key):
        hash_key = self._hash(key)
        bucket = self.table[hash_key]

        for k, v in bucket:
            if k == key:
                return v

        raise KeyError(f"Key {key} not found")

    def remove(self, key):
        hash_key = self._hash(key)
        bucket = self.table[hash_key]

        for i, (k, v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                return

        raise KeyError(f"Key {key} not found")


# Sorting Algorithms
def bubble_sort(arr):
    """Time: O(n^2), Space: O(1)"""
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr


def quick_sort(arr):
    """Time: O(n log n) average, Space: O(log n)"""
    if len(arr) <= 1:
        return arr

    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]

    return quick_sort(left) + middle + quick_sort(right)


def merge_sort(arr):
    """Time: O(n log n), Space: O(n)"""
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    return merge(left, right)


def merge(left, right):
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


# Searching Algorithms
def binary_search(arr, target):
    """Time: O(log n), Space: O(1)"""
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1


def linear_search(arr, target):
    """Time: O(n), Space: O(1)"""
    for i, item in enumerate(arr):
        if item == target:
            return i
    return -1


# Graph implementations (Adjacency List and Matrix)
class Graph:
    def __init__(self, vertices):
        self.vertices = vertices
        self.graph = [[] for _ in range(vertices)]

    def add_edge(self, u, v):
        self.graph[u].append(v)
        self.graph[v].append(u)  # Undirected graph

    def bfs(self, start):
        visited = [False] * self.vertices
        queue = [start]
        visited[start] = True
        result = []

        while queue:
            vertex = queue.pop(0)
            result.append(vertex)

            for neighbor in self.graph[vertex]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    queue.append(neighbor)

        return result

    def dfs(self, start):
        visited = [False] * self.vertices
        result = []
        self._dfs_util(start, visited, result)
        return result

    def _dfs_util(self, vertex, visited, result):
        visited[vertex] = True
        result.append(vertex)

        for neighbor in self.graph[vertex]:
            if not visited[neighbor]:
                self._dfs_util(neighbor, visited, result)


# Dynamic Programming Examples
def fibonacci_dp(n):
    """Fibonacci using DP - Time: O(n), Space: O(n)"""
    if n <= 1:
        return n

    dp = [0] * (n + 1)
    dp[1] = 1

    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]

    return dp[n]


def knapsack_dp(weights, values, capacity):
    """0/1 Knapsack using DP - Time: O(n*capacity), Space: O(n*capacity)"""
    n = len(weights)
    dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        for w in range(1, capacity + 1):
            if weights[i - 1] <= w:
                dp[i][w] = max(values[i - 1] + dp[i - 1][w - weights[i - 1]], dp[i - 1][w])
            else:
                dp[i][w] = dp[i - 1][w]

    return dp[n][capacity]


# Example usage and testing
if __name__ == "__main__":
    # Test Stack
    stack = ArrayStack()
    stack.push(1)
    stack.push(2)
    stack.push(3)
    print("Stack peek:", stack.peek())
    print("Stack pop:", stack.pop())

    # Test BST
    bst = BinarySearchTree()
    bst.insert(50)
    bst.insert(30)
    bst.insert(70)
    bst.insert(20)
    bst.insert(40)
    print("BST inorder:", bst.inorder_traversal())

    # Test Sorting
    arr = [64, 34, 25, 12, 22, 11, 90]
    print("Original array:", arr)
    print("Bubble sort:", bubble_sort(arr.copy()))
    print("Quick sort:", quick_sort(arr))
    print("Merge sort:", merge_sort(arr))

    # Test Binary Search
    sorted_arr = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    print("Binary search for 5:", binary_search(sorted_arr, 5))
    print("Binary search for 10:", binary_search(sorted_arr, 10))

    # Test Graph
    g = Graph(5)
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    g.add_edge(1, 3)
    g.add_edge(2, 4)
    print("BFS traversal:", g.bfs(0))
    print("DFS traversal:", g.dfs(0))

    # Test Dynamic Programming
    print("Fibonacci(10):", fibonacci_dp(10))
    weights = [1, 2, 3, 5]
    values = [1, 6, 10, 16]
    capacity = 7
    print("Knapsack max value:", knapsack_dp(weights, values, capacity))
