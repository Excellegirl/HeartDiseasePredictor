"""
Hugging Face Production Runtime Wrapper.
Uses clean top-level paths to completely eliminate circular naming loops.
"""
import os
import sys

# Compute root project directory absolute path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Insert project root at the very front of the path lookup array
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import the interface runtime assembly safely from the app folder package
from app.application_interface import interface_assembly

if __name__ == "__main__":
    # Launch interface deployment configuration parameters inside the Space container environment
    interface_assembly.launch()