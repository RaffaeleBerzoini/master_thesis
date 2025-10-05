import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from model.convLSTMUnetCell import UnetLSTMCell
from model.unet_lstm_2d import get_UnetLSTM2D

if __name__ == '__main__':
    model = get_UnetLSTM2D(batch_size=6)
    print(model.summary())