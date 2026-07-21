#!/bin/bash
set -e

echo "================================================="
echo " BDNA GRAND UNIFIED BENCHMARK PIPELINE"
echo "================================================="

echo "1. Compiling BDNA Core Engine..."
cd build
cmake ..
make bdna_shared -j$(nproc)
cd ..

echo "2. Creating Python Benchmark Environment..."
python3 -m venv venv_bench
source venv_bench/bin/activate

echo "3. Installing PyTorch, TensorFlow, OpenCV..."
pip install --upgrade pip
pip install torch tensorflow opencv-python tabulate numpy

echo "4. Installing BDNA Python Bindings..."
pip install .

echo "5. Executing Grand Showdown..."
python3 benchmarks/grand_benchmark.py

echo "================================================="
echo " BENCHMARK COMPLETE"
echo "================================================="
