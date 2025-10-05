import sys
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget, QLabel
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt
import matplotlib.pyplot as plt
from train_utils.dataset_utils import DataGen, input_img_paths, target_img_paths
from configuration.config import *

class SliceViewer(QWidget):
    def __init__(self, data):
        super().__init__()
        self.data = data
        print(self.data.shape)
        self.slice_index = data.shape[0] // 2  # Start with the middle slice
        self.initUI()

    def initUI(self):
        self.setWindowTitle('3D Volume Viewer')
        self.setGeometry(100, 100, 500, 500)

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.update_slice()

    def update_slice(self):
        slice_image = self.data[self.slice_index % self.data.shape[0], :, :, 0]
        plt.imshow(slice_image, cmap='gray')
        plt.title(f"Slice [{self.slice_index % self.data.shape[0]}, :, :]")
        plt.colorbar()
        plt.savefig('temp.png', bbox_inches='tight')
        plt.close()

        pixmap = QPixmap('temp.png')
        self.label.setPixmap(pixmap)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Left:
            self.slice_index = self.slice_index - 1
        elif event.key() == Qt.Key_Right:
            self.slice_index = self.slice_index + 1
        else:
            return

        self.update_slice()

def main():
    app = QApplication(sys.argv)
    
    # # Load your 3D Numpy array here
    # file_path = 'build/dataset/target/107-19.npy'
    # data = np.load(file_path)
    # print(data.shape)
    global input_img_paths 
    input_img_paths = input_img_paths[:5]
    print(input_img_paths)
    global target_img_paths
    target_img_paths = target_img_paths[:5]
    dataGen = DataGen(1, get_new_series_length(), get_img_dim(), input_img_paths, target_img_paths)
    x, y = dataGen.__getitem__(4)
    print(x.shape)
    print(y.shape)
    # data = y[0, :, :, :, 0]
    # data = np.expand_dims(data, axis=-1)
    data = x[0]

    viewer = SliceViewer(data)
    viewer.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
