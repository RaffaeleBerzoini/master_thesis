from preprocessing.extract_slices import create_dataset_structure, extract_slices
from configuration.config import use_default_vox_size

dataset_dir = 'build/dataset'
create_dataset_structure(dataset_dir)
extract_slices(use_default_vox_size=use_default_vox_size())