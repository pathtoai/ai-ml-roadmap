#!/usr/bin/env python3
"""
Environment Management Setup Script
Demonstrates different ways to set up Python environments for the AI roadmap project
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


class EnvironmentManager:
    """Manages different Python environment setups"""

    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.requirements_file = self.project_root / "requirements.txt"
        self.environment_file = self.project_root / "environment.yml"
        self.pyproject_file = self.project_root / "pyproject.toml"

    def setup_pip_venv(self, venv_name: str = "ai_roadmap_venv") -> bool:
        """Set up virtual environment using pip + venv"""
        print(f"Setting up pip virtual environment: {venv_name}")

        try:
            # Create virtual environment
            subprocess.run([sys.executable, "-m", "venv", venv_name], check=True)

            # Activate and install requirements
            if platform.system() == "Windows":
                activate_script = Path(venv_name) / "Scripts" / "activate.bat"
                pip_path = Path(venv_name) / "Scripts" / "pip"
            else:
                activate_script = Path(venv_name) / "bin" / "activate"
                pip_path = Path(venv_name) / "bin" / "pip"

            # Install requirements
            if self.requirements_file.exists():
                subprocess.run([str(pip_path), "install", "-r", str(self.requirements_file)], check=True)

            print(f"✅ Successfully created pip virtual environment: {venv_name}")
            print(f"   Activate with: source {activate_script}")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create pip virtual environment: {e}")
            return False

    def setup_conda_env(self, env_name: str = "ai_roadmap") -> bool:
        """Set up conda environment"""
        print(f"Setting up conda environment: {env_name}")

        try:
            # Create conda environment
            if self.environment_file.exists():
                subprocess.run(["conda", "env", "create", "-f", str(self.environment_file), "-n", env_name], check=True)
            else:
                subprocess.run(["conda", "create", "-n", env_name, "python=3.9", "pip"], check=True)

            print(f"✅ Successfully created conda environment: {env_name}")
            print(f"   Activate with: conda activate {env_name}")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create conda environment: {e}")
            print("   Make sure conda is installed and available in PATH")
            return False

    def setup_poetry_env(self) -> bool:
        """Set up Poetry environment"""
        print("Setting up Poetry environment")

        try:
            # Initialize poetry (if not already done)
            if not self.pyproject_file.exists():
                print("❌ pyproject.toml not found. Please create it first.")
                return False

            # Install dependencies with poetry
            subprocess.run(["poetry", "install"], check=True)

            print("✅ Successfully set up Poetry environment")
            print("   Activate with: poetry shell")
            print("   Run with: poetry run python script.py")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to set up Poetry environment: {e}")
            print("   Make sure Poetry is installed: pip install poetry")
            return False

    def verify_installation(self, package_name: str = "numpy") -> bool:
        """Verify that packages are properly installed"""
        try:
            import importlib
            module = importlib.import_module(package_name)
            print(f"✅ {package_name} version {getattr(module, '__version__', 'unknown')} is installed")
            return True
        except ImportError:
            print(f"❌ {package_name} is not installed")
            return False

    def create_jupyter_kernel(self, kernel_name: str = "ai_roadmap") -> bool:
        """Create a Jupyter kernel for the environment"""
        print(f"Creating Jupyter kernel: {kernel_name}")

        try:
            # Install ipykernel if not already installed
            subprocess.run([sys.executable, "-m", "pip", "install", "ipykernel"], check=True)

            # Create kernel
            subprocess.run([
                sys.executable, "-m", "ipykernel", "install",
                "--user", "--name", kernel_name,
                "--display-name", f"Python ({kernel_name})"
            ], check=True)

            print(f"✅ Successfully created Jupyter kernel: {kernel_name}")
            print(f"   Select this kernel in Jupyter: Python ({kernel_name})")
            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create Jupyter kernel: {e}")
            return False

    def run_diagnostics(self) -> dict:
        """Run comprehensive diagnostics"""
        print("=== Running Environment Diagnostics ===")

        diagnostics = {
            "python_version": sys.version,
            "platform": platform.platform(),
            "packages": {},
            "virtual_env": os.environ.get("VIRTUAL_ENV", "None"),
            "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "None")
        }

        # Check key packages
        key_packages = ["numpy", "pandas", "matplotlib", "jupyter"]
        for package in key_packages:
            try:
                import importlib
                module = importlib.import_module(package)
                diagnostics["packages"][package] = getattr(module, "__version__", "installed")
            except ImportError:
                diagnostics["packages"][package] = "not installed"

        return diagnostics

    def print_diagnostics(self, diagnostics: dict):
        """Print diagnostics in a readable format"""
        print(f"Python Version: {diagnostics['python_version']}")
        print(f"Platform: {diagnostics['platform']}")
        print(f"Virtual Environment: {diagnostics['virtual_env']}")
        print(f"Conda Environment: {diagnostics['conda_env']}")

        print("\nPackage Status:")
        for package, status in diagnostics['packages'].items():
            print(f"  {package}: {status}")


def main():
    """Main setup function"""
    print("🚀 AI Roadmap - Environment Setup")
    print("=" * 50)

    # Get project root (assuming script is in the management directory)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent

    manager = EnvironmentManager(project_root)

    # Run diagnostics first
    initial_diagnostics = manager.run_diagnostics()
    print("\n📊 Initial Environment Status:")
    manager.print_diagnostics(initial_diagnostics)

    # Setup options
    print("\n🔧 Environment Setup Options:")
    print("1. pip + virtualenv (recommended for beginners)")
    print("2. conda (recommended for data science)")
    print("3. Poetry (recommended for advanced users)")
    print("4. Skip setup (use existing environment)")

    choice = input("\nSelect setup method (1-4): ").strip()

    success = False

    if choice == "1":
        success = manager.setup_pip_venv()
    elif choice == "2":
        success = manager.setup_conda_env()
    elif choice == "3":
        success = manager.setup_poetry_env()
    elif choice == "4":
        print("Skipping environment setup...")
        success = True
    else:
        print("❌ Invalid choice")
        return

    if success:
        # Create Jupyter kernel
        print("\n📚 Setting up Jupyter kernel...")
        manager.create_jupyter_kernel()

        # Final diagnostics
        print("\n📊 Final Environment Status:")
        final_diagnostics = manager.run_diagnostics()
        manager.print_diagnostics(final_diagnostics)

        print("\n✅ Environment setup complete!")
        print("\n🚀 Next steps:")
        print("   1. Activate your environment")
        print("   2. Launch Jupyter: jupyter lab")
        print("   3. Start working through the roadmap examples!")
        print("   4. Run tests: python -m pytest")


if __name__ == "__main__":
    main()
