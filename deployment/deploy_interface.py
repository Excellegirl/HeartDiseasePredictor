"""
Hugging Face Production Runtime Wrapper.
Copies the interface setup to handle application entry points smoothly.
"""
import os
import sys

# Add the project root to the system path to handle relative module references cleanly
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from app.application_interface import interface_assembly

if __name__ == "__main__":
    # Launch interface deployment configuration parameters inside the Space container environment
    interface_assembly.launch()