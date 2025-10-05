import os
import random
import numpy as np
from tensorflow import keras
import keras as keras

# directory where slices of all volumes are stored
target_dir = "build/dataset/target"
input_dir = "build/dataset/input"
extension = ".npy"

def sort_key(filename):
    # Split the filename by the hyphen and the dot, and convert to integers
    parts = filename.split('-')
    first_number = int(parts[0])  # Before the hyphen
    second_number = int(parts[1].split('.')[0])  # After the hyphen, before the dot
    return first_number, second_number  # Return a tuple for comparison


input_img_paths = sorted(
    [
        os.path.join(input_dir, fname)
        for fname in os.listdir(input_dir)
        if fname.endswith(extension) and int(fname.split(sep='-')[0]) > 20
    ],
    key=lambda fname: sort_key(os.path.basename(fname))  # Use the sort_key for sorting
)

target_img_paths = sorted(
    [
        os.path.join(target_dir, fname)
        for fname in os.listdir(target_dir)
        if fname.endswith(extension) and int(fname.split(sep='-')[0]) > 20
    ],
    key=lambda fname: sort_key(os.path.basename(fname))  # Use the sort_key for sorting
)

input_test_img_paths = sorted(
    [
        os.path.join(input_dir, fname)
        for fname in os.listdir(input_dir)
        if fname.endswith(extension) and int(fname.split(sep='-')[0]) <= 20
    ],
    key=lambda fname: sort_key(os.path.basename(fname))  # Use the sort_key for sorting
)

target_test_img_paths = sorted(
    [
        os.path.join(target_dir, fname)
        for fname in os.listdir(target_dir)
        if fname.endswith(extension) and int(fname.split(sep='-')[0]) <= 20
    ],
    key=lambda fname: sort_key(os.path.basename(fname))  # Use the sort_key for sorting
)

for input_path, target_path in zip(input_img_paths, target_img_paths):
    assert os.path.basename(input_path) == os.path.basename(target_path)

for input_path, target_path in zip(input_test_img_paths, target_test_img_paths):
    assert os.path.basename(input_path) == os.path.basename(target_path)


def explode_img(time_steps, img, num_classes, img_size):
    """
    @param img: numpy array image to be transformed in a binary (n,n,num_classes) volume
    @param num_classes: the number of labels present in the dataset
    @param img_size: firsts two dimensions of the output 3D volume
    @return: A binary n by n by num_classes volume where img[:, :, class_i] is equal to 1 where pixel of the i-th
    class are present
    """
    exploded = np.zeros(shape=(time_steps,) + img_size + (num_classes,), dtype=np.uint8)    
    for i in range(num_classes):
        exploded[:, :, :, i] = (img[:, :, :, 0] == i).astype(np.uint8)
    return exploded


class DataGen(keras.utils.Sequence):
    """Helper to iterate over the data (as Numpy arrays)."""

    def __init__(self, batch_size, time_steps, img_size, input_paths, target_paths, num_classes=6, offset=6):
        self.batch_size = batch_size
        self.time_steps = time_steps
        self.img_size = img_size
        self.input_img_paths = input_paths
        self.target_img_paths = target_paths
        self.num_classes = num_classes
        self.offset = offset
        if len(self.input_img_paths) != len(self.target_img_paths):
            raise ValueError("The number of input images and target images should be equal.")

    def __len__(self):
        return int(len(self.target_img_paths) - 2 - (self.offset-1)*(self.batch_size - 1))  # number of batches

    def __getitem__(self, idx):
        """Returns tuple (input, target) correspond to batch #idx."""
        indices = np.arange(idx, idx+1 + (self.offset-1)*(self.batch_size - 1), self.offset-1)
        batch_input_img_paths = [self.input_img_paths[i] for i in indices]
        batch_target_img_paths = [self.target_img_paths[i] for i in indices]
        # print(batch_target_img_paths[0])
        x = np.zeros((self.batch_size,) + (self.time_steps,) + self.img_size + (1,), dtype="float32")
        y = np.zeros((self.batch_size,) + (self.time_steps,) + self.img_size + (self.num_classes,), dtype="uint8")
        for j, path in enumerate(batch_input_img_paths):
            img = np.load(path)
            x[j] = img
        
        for j, path in enumerate(batch_target_img_paths):
            img = np.load(path)
            y[j] = explode_img(self.time_steps, img, self.num_classes, self.img_size)  # the labels are presented as a binary volume
        return x, y

def get_train_len():
    return len(input_test_img_paths)