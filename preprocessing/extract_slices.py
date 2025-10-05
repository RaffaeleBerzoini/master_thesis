# MIT License
#
# Copyright (c) 2022 Raffaele Berzoini, Eleonora D'Arnese, Davide Conficconi
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import cv2
import os
import shutil
from tqdm import tqdm
from preprocessing.preprocess_volumes import *
from configuration.config import get_new_img_dim, get_new_series_length

original_data_dir = 'preprocessing/OrganSegmentations/'
same_vox_data_dir = 'preprocessing/OrganSegmentationsSameVoxel/'
brain_label = 6
dataset_input_dir = 'build/dataset/input/'
dataset_target_dir = 'build/dataset/target/'
new_dim = get_new_img_dim()
time_steps = get_new_series_length()


def create_dataset_structure(dataset_dir):
    # Remove the existing dataset directory if it exists
    if os.path.exists(dataset_dir):
        shutil.rmtree(dataset_dir)

    # Create the dataset directory
    os.mkdir(dataset_dir)

    # Create subdirectories 'input' and 'target' inside the dataset directory
    os.mkdir(os.path.join(dataset_dir, 'input'))
    os.mkdir(os.path.join(dataset_dir, 'target'))


def gamma_transformation(img, high_in, high_out, low_in, low_out, gamma=3.5):
    img[img < low_in] = low_in
    img[img > high_in] = high_in
    return low_out + ((high_out - low_out) * ((img - low_in + 1e-5) / (high_in - low_in + 1e-5)) ** gamma)


def remove_background(slice):
    n_pixel = slice.shape[0] * slice.shape[1]
    slice4hist = slice.copy()
    hist = plt.hist(slice4hist.flatten(), bins=100)
    i = 1
    while np.sum(hist[0][:i]) / n_pixel < 0.3:
        i = i + 1

    threshold = hist[1][i]
    slice[slice < threshold] = np.min(slice)

    return slice


def extract_slices(use_default_vox_size=False):
    if use_default_vox_size:
        vox_size_out = np.array([1.0, 1.0, 1.0])
    else:
        vox_size_out, _ = volumes_analysis()
    print("All voxels of all volumes will be scaled to: ", vox_size_out)

    for i in tqdm(range(140)):
        vol = adjust_voxel_size(original_data_dir + f'volume-{i}.nii.gz', vox_size_out=vox_size_out)
        lab = adjust_voxel_size(original_data_dir + f'labels-{i}.nii.gz', vox_size_out=vox_size_out, isLabel=True)

        # UNCOMMENT TO SAVE VOX_ADJUSTED_VOLS
        # nib.save(vol, same_vox_data_dir + f'volume-{i}.nii.gz')
        # nib.save(lab, same_vox_data_dir + f'labels-{i}.nii.gz')

        vol = vol.get_fdata()
        lab = lab.get_fdata()

        new_vol = np.zeros((1,) + new_dim + (1,))
        new_lab = np.zeros((1,) + new_dim + (1,))

        # print(f'Saving {vol.shape[-1]} slices...')
        for z in range(vol.shape[-1]):
            slice_input = vol[:, :, z]
            # slice_input = remove_background(slice_input)
            label = lab[:, :, z]
            if not brain_label in np.rint(np.unique(label)).astype(np.int8):
                high_in = 1000 # np.max(slice_input)
                low_in = -500 # np.min(slice_input)
                high_out = 1
                low_out = -1
                
                input_slice = gamma_transformation(slice_input, high_in, high_out, low_in, low_out, gamma=1)
                input_slice = cv2.resize(input_slice, dsize=new_dim)
                input_slice = np.expand_dims(input_slice, axis=2)
                input_slice = np.expand_dims(input_slice, axis=0)
                # np.save(dataset_input_dir + f'{i}-{z}.npy', cv2.resize(input_slice, dsize=new_dim))
                
                label = np.rint(label).astype(np.uint8)
                label = cv2.resize(label, dsize=new_dim)
                label = np.expand_dims(label, axis=2)
                label = np.expand_dims(label, axis=0)
                # np.save(dataset_target_dir + f'{i}-{z}.npy', cv2.resize(label, dsize=new_dim))
                # print(dataset_input_dir + f'{i}-{z}.npy', ' ', dataset_target_dir + f'{i}-{z}.npy')

                new_vol = np.concatenate((new_vol, input_slice), axis=0)
                new_lab = np.concatenate((new_lab, label), axis=0)
        
        assert new_vol.shape == new_lab.shape
        new_vol = new_vol[1:, :, :, :]
        new_lab = new_lab[1:, :, :, :]
        timesteps = time_steps
        slices = new_vol.shape[0]

        for section in range(slices // timesteps + 1):
            start = section * timesteps
            end = (section + 1) * timesteps
            if end > slices:
                end = slices
                new_vol_timestep = np.zeros((timesteps,) + new_dim + (1,))
                new_lab_timestep = np.zeros((timesteps,) + new_dim + (1,))
                new_vol_timestep[:end-start] = new_vol[start:end]
                new_lab_timestep[:end-start] = new_lab[start:end]
            else:
                new_vol_timestep = new_vol[start:end]
                new_lab_timestep = new_lab[start:end]
            np.save(dataset_input_dir + f'{i}-{section}.npy', new_vol_timestep)
            np.save(dataset_target_dir + f'{i}-{section}.npy', new_lab_timestep)

        # print(f'volume-{i} saved!')

if __name__ == '__main__':
    dataset_dir = '../build/dataset'
    create_dataset_structure(dataset_dir)
    extract_slices()
