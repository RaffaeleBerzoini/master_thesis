from model.convLSTMUnetCell import UnetLSTMCell
from model.unet import get_unet
import tensorflow as tf
from tensorflow import keras
from keras import layers, models # tf-gpu env
# from keras import layers, models # tf-cpu env

def get_UnetLSTM2D(batch_size, return_sequences=True, time_major=False, stateful=True, unroll=False) -> models.Model: 
    cell = UnetLSTMCell()  # This is your custom LSTM cell

    # Input layer
    inputs = layers.Input(shape=(None, None, None, 1), name='input_layer', batch_size=batch_size)

    # RNN layer with UnetLSTMCell
    rnn_layer = layers.RNN(cell, return_sequences=return_sequences,
                           time_major=time_major, stateful=stateful,
                           unroll=unroll, name='rnn_layer')
    rnn_outputs = rnn_layer(inputs)

    unetLSTM2D = models.Model(inputs=inputs, outputs=rnn_outputs, name='unet_lstm_2d_model')

    return unetLSTM2D
