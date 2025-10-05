import numpy as np
import subprocess as sp
import os

# __new parameters to be used when executing preprocessing
__NEW_IMG_DIM = (128, 128)
__NEW_SERIES_LENGTH = 64
_USE_DEFAULT_VOX_SIZE = False
__NUM_CLASSES = 6

GPU_ID = 0

def use_default_vox_size():
    return _USE_DEFAULT_VOX_SIZE

def get_gpu_memory(gpu_id = 0, max_mem = 0.95):
    command = "nvidia-smi --query-gpu=memory.free --format=csv"
    memory_free_info = sp.check_output(command.split()).decode('ascii').split('\n')[:-1][1:]
    memory_free_values = [int(x.split()[0]) for i, x in enumerate(memory_free_info)]
    return memory_free_values[gpu_id]*max_mem

def get_img_dim():
    return np.load('build/dataset/input/0-0.npy').shape[1:3]

def get_series_length():
    return np.load('build/dataset/input/0-0.npy').shape[0]

def get_num_classes():
    return __NUM_CLASSES

def get_new_img_dim():
    return __NEW_IMG_DIM

def get_new_series_length():
    return __NEW_SERIES_LENGTH