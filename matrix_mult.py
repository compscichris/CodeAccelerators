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
    temp = 1.96 * 1.96 * np.array(run_times).var()
    margin_of_error = math.sqrt(temp / len(run_times))
    if (margin_of_error < 0.05 * np.array(run_times).mean()):
        print("Values are within 5% of mean.")
    else:
        print("Values are more than 5% of mean.")
    return np.array(run_times).mean()

###Matrix validation
def mm2d_check(arr1, arr2):
    a1_rows = len(arr1)
    a2_rows = len(arr2)
    a1_cols = len(arr1[0])
    a2_cols = len(arr2[0])
    for i in range(1, a1_rows):
        if len(arr1[i]) != a1_cols:
            print("Inconsistent array passed as matrix: arr1")
            return False
    for j in range(1, a2_rows):
        if len(arr2[j]) != a2_cols:
            print("Inconsistent array passed as matrix: arr2")
            return False
    if a2_rows != a1_cols:
        print("Incorrect attempt. ")
        return False
    return True

###GENERATES RANDOM MATRICES FOR MATRIX MULTIPLICATION
def generate_matrix(x, y):
    test_arr = []
    for i in range(x):
        temp = []
        for j in range(y):
            temp.append(random.randint(0,10))
        #print(temp)
        test_arr.append(temp)
    return test_arr

def print2d(matrix2D):
    print(len(matrix2D))
    for i in range(len(matrix2D)):
        print(matrix2D[i])

###CPU 2D matrix multiplication calculator
###Pattern: 2d matrixes A and B as arrays

# Result Row 1
# A[0,0] * B[0,0] + A[0,1] * B[1,0] + ... + A[0,n] * B[n,0]
# A[0,0] * B[0,1] + A[0,1] * B[1,1] + ... + A[0,n] * B[n,1]
# .....
# A[0,0] * B[0,n] + A[0,1] * B[1,n] + ... + A[0,n] * B[n,n]

# Result Row 2
# A[1,0] * B[0,0] + A[1,1] * B[1,0] + ... + A[1,n] * B[n,0]
# A[1,0] * B[0,1] + A[1,1] * B[1,1] + ... + A[1,n] * B[n,1]
# .....
# A[1,0] * B[0,n] + A[1,1] * B[1,n] + ... + A[1,n] * B[n,n]

#..............
#Result Row N
# A[n,0] * B[0,0] + A[n,1] * B[1,0] + ... + A[n,n] * B[n,0]
# A[n,0] * B[0,1] + A[n,1] * B[1,1] + ... + A[n,n] * B[n,1]
# .....
# A[n,0] * B[0,n] + A[n,1] * B[1,n] + ... + A[n,n] * B[n,n]
def mm2D_CPU(arr1, arr2, n):
    result = []
    for i in range(n):
        temp = [0] * n
        for j in range(n):
            for k in range(n):
                temp[j] += arr1[i][k] * arr2[k][j]
        result.append(temp)
    return result

#GPU variant of Matrix Multiplication
#Code sourced from paper, and adapted from Numba library reference
def mm2D_GPU(device_arr1, device_arr2, device_result, n):
    #use large block
    threadsperblock = (32,32)
    #find min number of blocks to create threads
    blockspergrid_x = math.ceil(device_arr1.size / threadsperblock[0])
    blockspergrid_y = math.ceil(device_arr2.size / threadsperblock[1])
    blockspergrid = (blockspergrid_x, blockspergrid_y)
    start = cuda.event(timing=True)
    end = cuda.event(timing=True)
    start.record()
    GPU1[blockspergrid, threadsperblock](device_arr1, device_arr2, device_result, n)
    end.record()
    end.synchronize()
    t = cuda.event_elapsed_time(start, end)
    result = device_result.copy_to_host()
    return result, t
@cuda.jit
#Code sourced from paper, and adapted from Numba library reference
def GPU1(a, b, c, n):
    # thread code to compute one element of c
    # element(i, j) of the product matrix is to be computed
    i = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    j = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    #i=2 row3, j=2 col3, row order form
    #matrices a and b [1,2,3,4,5,6,7,8,9]
    #a[i * n+k] = a[2*3 +{0,2}inclusive]
    #b[k * n+j] = b[{0,2}inclusive*3 +2]
    temp = 0
    if(i < n and j < n):
        for k in range(0, n):
            temp += a[i * n+k] * b[k * n+j]
        c[i * n+j] = temp

#CPU TEST METHOD
def run_test_CPU_MM(n1,n2, filename, num_runs):
    print("Matrix multiplication calculation on CPU, ", n1, "x", n2, " and ", n2, "x", n1, ", ", num_runs, " runs")
    run_times = []
    for i in range(num_runs):
        gc.collect()
        create_memory_pressure()
        test_arr1 = generate_matrix(n1, n2)
        test_arr2 = generate_matrix(n2, n1)
        if not mm2d_check(test_arr1, test_arr2):
            print("Matrix verification failed")
            return
        """
        #Validation Testing
        print("Test matrix1 case ", i, ": ")
        print2d(test_arr1)
        print("Test matrix2 case ", i, ": ")
        print2d(test_arr2)
        result_npMM = np.matmul(test_arr1, test_arr2)
        print("Expected matrix case ", i, ": ")
        print2d(result_npMM)
        """
        start = time.time()
        result = mm2D_CPU(test_arr1, test_arr2, n1)
        end = time.time()
        run_time = end - start
        run_times.append(run_time)
        """
        #Validation Testing
        print("Calculated matrix case ", i, ": ")
        print2d(result)
        """
    return graph_test("CPU matrix multiplication", filename, run_times)

###GPU TEST METHOD
def run_test_GPU_MM(n1,n2, filename,num_runs):
    print("Matrix multiplication  on GPU, ", n1, "x", n2, " and ", n2, "x", n1, ", ", num_runs, " runs")
    run_times = []
    for i in range(num_runs):
        gc.collect()
        create_memory_pressure()
        test_arr1 = generate_matrix(n1, n2)
        test_arr2 = generate_matrix(n2, n1)
        result = [0] * (n1 * n2)
        if not mm2d_check(test_arr1, test_arr2):
            print("Matrix verification failed")
            return
        np_arr1 = np.array(test_arr1, dtype=np.int64).reshape(-1)
        np_arr2 = np.array(test_arr2, dtype=np.int64).reshape(-1)
        np_result = np.array(result, dtype=np.int64)
        """
        #Validation Testing
        print("Test matrix1 case ", i, ": ")
        print2d(test_arr1)
        print("Test matrix2 case ", i, ": ")
        print2d(test_arr2)
        result_npMM = np.matmul(test_arr1, test_arr2)
        print("Expected matrix case ", i, ": ")
        print2d(result_npMM)
        """
        device_arr1 = cuda.to_device(np_arr1)
        device_arr2 = cuda.to_device(np_arr2)
        device_result = cuda.to_device(np_result)

        result, t = mm2D_GPU(device_arr1, device_arr2, device_result, n1)

        if i > 0:
            run_times.append(t/1000)
        """
        #Validation Testing
        print("Calculated matrix case ", i, ": ")
        print(result)
        """

    return graph_test("GPU matrix multiplication", filename, run_times)
#TEST LOADER
def main():
    cpu_avg_time = run_test_CPU_MM(100,100,"CPU_MM_t1", 100)
    gpu_avg_time = run_test_GPU_MM(100,100,"GPU_MM_t1", 101)
    ratio = gpu_avg_time/cpu_avg_time
    print(ratio)
main()

