import math
import os
import gc
import random
import time
import matplotlib.pyplot as plt
import numpy as np
from numba import jit, cuda
print(cuda.is_available())
print(cuda.gpus)
###TESTING CODE
###This code is meant to help provide more accurate results, provided by Professor Brian Herring at CSU Chico,
###from my CSCI 630 final project.
def create_memory_pressure():
    """Create memory pressure to force cache misses"""
    garbage = []
    for _ in range(10):
        # Create string objects to consume memory
        chunk = [''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=20))
                for _ in range(100_000)]
        garbage.append(chunk)
        # Touch random locations
        for _ in range(1000):
            idx = random.randint(0, len(chunk)-1)
            _ = chunk[idx]
    garbage.clear()
###Graphing metrics
###This code is meant to graph runtime results, adapting code from CSCI 630 final project.
def graph_test(title, filename, run_times):
    runs = list(range(1, len(run_times) + 1))
    plt.plot(runs, run_times, marker='o', linestyle='-', linewidth=2, markersize=6)

    plt.title(title)
    plt.xlabel('Run Number')
    plt.ylabel('Time (seconds)')
    plt.grid(True, linestyle='--', alpha=0.7)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(current_dir, filename + '.png')
    plt.savefig(plot_path)
    plt.close()
    print("Graph saved to: ", plot_path)
    print("Graph runtimes of ", len(run_times), " runs: ", )
    print("Mean:", np.array(run_times).mean())
    print("StdDev:", np.array(run_times).std())
    print("Variance:", np.array(run_times).var())
    # E = sqrt(Z^2* variance/n)
    temp = 1.96*1.96*np.array(run_times).var()
    margin_of_error = math.sqrt(temp/len(run_times))
    if(margin_of_error < 0.05*np.array(run_times).mean()):
        print("Values are within 5% of mean.")
    else:
        print("Values are more than 5% of mean.")
    return np.array(run_times).mean()

###GENERATES RANDOM LIST OF INTEGERS
def generate_list(n):
    test_arr = []
    for i in range(n):
        test_arr.append(random.randint(0,102))

    return test_arr

###CPU sum reduction calculator
def sumReduction_CPU(arr):
    result = 0
    for i in range(len(arr)):
        result += arr[i]
    return result

#GPU variant of Sum Reduction
def sumReduction_GPU(device_arr1, device_result):
    threadsperblock = 32
    blockspergrid = math.ceil(device_arr1.size / threadsperblock)

    start = cuda.event(timing=True)
    end = cuda.event(timing=True)
    start.record()
    GPU1[blockspergrid, threadsperblock](device_arr1, device_result)
    end.record()
    end.synchronize()
    t = cuda.event_elapsed_time(start, end)
    result = device_result.copy_to_host()
    return result, t
@cuda.jit
def GPU1(device_arr1, device_result):
    j = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if j < device_arr1.size:
        cuda.atomic.add(device_result, 0, device_arr1[j])

@cuda.reduce
def sum_reduce(a, b):
    return a + b

#CPU TEST METHOD
def run_test_CPU_SR(n, filename, num_runs):
    print("Sum Reduction calculation on CPU, ", n, "elements, ", num_runs, " runs")
    run_times = []
    for i in range(num_runs):
        gc.collect()
        create_memory_pressure()
        test_arr = generate_list(n)
        """
        #Validation Testing
        print("Test array ", i , ": ", test_arr)
        result_npSR = np.sum(test_arr)
        print("Expected array ", i , ": ", result_npSR)
        """
        start = time.time()
        result = sumReduction_CPU(test_arr)
        end = time.time()
        run_time = end - start
        run_times.append(run_time)
        """
        #Validation Testing
        print("Calculated array ", i , ": ", result)
        """
    return graph_test("CPU sum reduction", filename, run_times)

###GPU TEST METHOD
###Built using Numba documentations, and from paper
def run_test_GPU_SR(n, filename, num_runs):
    print("Sum Reduction calculation on GPU, ", n, "elements, ", num_runs, " runs")
    run_times = []
    for i in range(num_runs):
        gc.collect()
        create_memory_pressure()
        test_arr = generate_list(n)
        np_arr = np.array(test_arr, dtype=np.int64)
        result = [0]
        np_result = np.array(result, dtype=np.int64)
        """
        #Validation Testing
        print("Test array ", i , ": ", test_arr)
        result_npSR = np.sum(np_arr)
        print("Expected array ", i , ": ", result_npSR)
        """
        device_arr = cuda.to_device(np_arr)
        device_result = cuda.to_device(np_result)
        """TIMER"""

        result, t = sumReduction_GPU(device_arr, device_result)
        if i > 0:
            run_times.append(t)
        """
        #Validation Testing
        print("Calculated array ", i , ": ", result)
        """
    return graph_test("GPU sum reduction", filename, run_times)

###GPU TEST METHOD
###Built using Numba documentations, and from paper
def run_test_GPU_SR2(n, filename, num_runs):
    print("Sum Reduction calculation on GPU, ", n, "elements, ", num_runs, " runs")
    run_times = []
    for i in range(num_runs):
        gc.collect()
        create_memory_pressure()
        test_arr = generate_list(n)
        np_arr = np.array(test_arr, dtype=np.int64)

        """
        #Validation Testing
        print("Test array ", i , ": ", test_arr)
        result_npSR = np.sum(np_arr)
        print("Expected sum ", i , ": ", result_npSR)
        """
        """TIMER"""
        start = time.time()
        result = sum_reduce(np_arr)
        cuda.synchronize()
        end = time.time()
        run_time = end - start
        if i > 0:
            run_times.append(run_time)
        """
        #Validation Testing
        print("Calculated sum ", i , ": ", result)
        """
    return graph_test("GPU sum reduction", filename, run_times)

#TEST LOADER
def main():
    cpu_avg_time = run_test_CPU_SR(10000,"CPU_SR_t1", 100)
    gpu_avg_time = run_test_GPU_SR(10000,"GPU_SR_t1", 100)
    gpu_avg_time2 = run_test_GPU_SR2(10000,"GPU_SR_t2", 100)
    #Non tree GPU
    ratio1 = gpu_avg_time / cpu_avg_time
    #Tree based GPU
    ratio2 = gpu_avg_time2 / cpu_avg_time
    print(ratio1)
    print(ratio2)
main()

