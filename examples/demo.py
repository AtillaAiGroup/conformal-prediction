import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from conformal_prediction.benchmark import run_benchmark, format_table
print(format_table(run_benchmark()))
