import math
import os
import gc
import random
import time
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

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
###Import image
def importIMG(filename):
    image = Image.open(filename)
    np_img = np.asarray(image, dtype=np.int32)#important for jpeg, because it uses uint8
    return np_img

#Applies simple greyscale (r+g+b)/3 using CPU
def greyscale_CPU(img_arr):
    greyscale = np.zeros((img_arr.shape[0], img_arr.shape[1]), dtype=np.uint8)
    for i in range(img_arr.shape[0]):
        for j in range(img_arr.shape[1]):
            greyscale[i, j] = (img_arr[i, j, 0] + img_arr[i, j, 1] + img_arr[i, j, 2]) / 3
    return greyscale

#Applies simple greyscale (r+g+b)/3 using GPU
def greyscale_GPU(img_arr, device_result):
    threadsperblock = (32,32)
    blockspergrid_x = math.ceil(img_arr.shape[0] / threadsperblock[0])
    blockspergrid_y = math.ceil(img_arr.shape[1] / threadsperblock[1])
    blockspergrid = (blockspergrid_x, blockspergrid_y)
    start = cuda.event(timing=True)
    end = cuda.event(timing=True)
    start.record()
    GPU1[blockspergrid, threadsperblock](img_arr, device_result)
    end.record()
    end.synchronize()
    t = cuda.event_elapsed_time(start, end)
    result = device_result.copy_to_host()
    return result, t

@cuda.jit
def GPU1(img_arr, device_result):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    j = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if i < img_arr.shape[0] and j < img_arr.shape[1]:
        device_result[i][j] = (img_arr[i][j][0] + img_arr[i][j][1] + img_arr[i][j][2])/3

def run_test_CPU_IF(filepath, file_ext, filenames, outfile, loops):
    runs = len(filenames)
    print("Image Filtering on CPU for ", runs, " jpgs")
    run_times = []
    for j in range(loops):
        print("Loop:", j)
        for i in range(runs):
            gc.collect()
            create_memory_pressure()
            filename = filepath + filenames[i] + file_ext
            np_img = importIMG(filename)
            """TESTING
            print(np_img)
            print(np_img.shape)
            """
            start = time.time()
            greyscale = greyscale_CPU(np_img)
            end = time.time()
            new_img = Image.fromarray(greyscale)
            new_fname = "CPUresults/" + filenames[i] + "greyscale" + file_ext
            new_img.save(new_fname)
            run_time = end - start
            run_times.append(run_time)

    return graph_test("CPU image filtering", outfile, run_times)

def run_test_GPU_IF(filepath, file_ext, filenames, outfile, loops):
    runs = len(filenames)
    print("Image Filtering on GPU for ", runs, " jpgs")
    run_times = []
    for j in range(loops):
        for i in range(runs):
            gc.collect()
            create_memory_pressure()
            filename = filepath + filenames[i] + file_ext
            np_img = importIMG(filename)
            greyscale = np.zeros((np_img.shape[0], np_img.shape[1]), dtype=np.uint8)
            img_arr = cuda.to_device(np_img)
            device_result = cuda.to_device(greyscale)
            """TESTING
            print(np_img)
            print(np_img.shape)
            """

            greyscale, t= greyscale_GPU(img_arr, device_result)

            new_img = Image.fromarray(greyscale)
            new_img.save("GPUresults/" + filenames[i] + "greyscale" + file_ext)
            run_times.append(t/1000)
    run_times.pop(0)
    return graph_test("GPU image filtering", outfile, run_times)
#TEST LOADER
def main():
    filepath = "images/"
    file_ext = ".jpg"
    filenames1 = ["astronaut", "blackheart1", "blackheart2", "cyberpunk", "destiny2", "homelander", "lizzywizzy", "OmegaLock", "subnautica2", "subnauticasub",
                 "kiriko", "msi (1)", "msi (2)", "msi (3)", "msi (4)", "wuwa (1)", "wuwa (2)", "wuwa (3)", "wuwa (4)", "wuwa (5)", "wuwa (6)", "wuwa (7)",
                 "wuwa (8)", "wuwa (9)", "zeromech"]
    # These are same size files for better testing accuracy
    filenames = ["astronaut", "destiny2", "subnautica2", "msi (1)"]
    #print(len(filenames))
    cpu_avg_time = run_test_CPU_IF(filepath, file_ext, filenames, "CPU_IF_t1", 25)
    gpu_avg_time = run_test_GPU_IF(filepath, file_ext, filenames, "GPU_IF_t1", 25)
    ratio1 = gpu_avg_time / cpu_avg_time
    print(ratio1)
main()

