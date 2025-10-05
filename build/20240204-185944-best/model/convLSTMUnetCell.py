import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow import keras
from keras import layers, models # tf-gpu env
# from keras import layers, models # tf-cpu env
import tensorflow as tf
from model.unet import get_unet
from configuration.config import get_num_classes, get_img_dim

class UnetLSTMCell(layers.Layer):
    """Custom LSTM cell that combines a U-Net architecture with LSTM recurrent connections.

    This cell takes as input a 5D tensor and applies U-Net processing to the input and previous output states.
    It then combines the U-Net outputs with the previous carry state to produce the current output and carry state.

    Attributes:
        state_size: A tuple of two tensor shapes representing the output and carry states.
        num_classes: The number of classes in the output segmentation mask.
        unet_i: The input processing U-Net.
        unet_f: The forget processing U-Net.
        unet_c: The carry processing U-Net.
        unet_o: The output processing U-Net.
        unet_output: The output U-Net.
        recurrent_activation: The activation function used for the recurrent connections.
    """
    def __init__(self, **kwargs):
        super(UnetLSTMCell, self).__init__(**kwargs)
        self.num_classes = get_num_classes()
        rows, cols = get_img_dim()
        # TODO: should be able to use None instead of rows and cols
        self.state_size = (tf.TensorShape([rows, cols, self.num_classes + 1]), tf.TensorShape([rows, cols, self.num_classes + 1]))

    def build(self, input_shape):
        """Build the U-Net models and set the activation functions.

        Args:
            input_shape: The shape of the input tensor (not used in this implementation).
        """
        # input processing unets
        self.unet_i = get_unet(num_layers=4, num_filters=1, 
                                num_input_channels=self.num_classes + 2, 
                                num_classes=self.num_classes + 1,
                                last_activation=None)
        
        self.unet_f = get_unet(num_layers=4, num_filters=1, 
                                num_input_channels=self.num_classes + 2, 
                                num_classes=self.num_classes + 1,
                                last_activation=None)
        
        self.unet_c = get_unet(num_layers=4, num_filters=1, 
                                num_input_channels=self.num_classes + 2, 
                                num_classes=self.num_classes + 1,
                                last_activation=None)
        
        self.unet_o = get_unet(num_layers=4, num_filters=1, 
                                num_input_channels=self.num_classes + 2, 
                                num_classes=self.num_classes + 1,
                                last_activation=None)

        self.unet_output = get_unet(num_layers=3, num_filters=12,
                                    num_input_channels=self.num_classes + 2,
                                    num_classes=self.num_classes,
                                    last_activation='softmax')     

        self.recurrent_activation = tf.nn.sigmoid

    def call(self, inputs, states, training=None):
        """Apply the U-Net LSTM cell to the inputs and previous states.

        Args:
            inputs: The input tensor.
            states: A list of two tensors representing the previous output and carry states.

        Returns:
            A tuple containing the current output tensor and a list of two tensors representing the current output and carry states.
        """
        h_tm1 = states[0]  # previous output state
        c_tm1 = states[1]  # previous carry state

        inputs_i = tf.concat([inputs, h_tm1], axis=-1)
        inputs_f = tf.concat([inputs, h_tm1], axis=-1)
        inputs_c = tf.concat([inputs, h_tm1], axis=-1)
        inputs_o = tf.concat([inputs, h_tm1], axis=-1)

        x_i_h_i = self.unet_i(inputs_i, training=training)
        x_f_h_f = self.unet_f(inputs_f, training=training)
        x_c_h_c = self.unet_c(inputs_c, training=training)
        x_o_h_o = self.unet_o(inputs_o, training=training)

        i = self.recurrent_activation(x_i_h_i)
        f = self.recurrent_activation(x_f_h_f)
        c = f * c_tm1 + i * (x_c_h_c)
        o = self.recurrent_activation(x_o_h_o)
        h = o * c
        inputs_out = tf.concat([inputs, h], axis=-1)
        h_out = self.unet_output(inputs_out, training=training)
        return h_out, [h, c]

if __name__ == '__main__':
    cell = UnetLSTMCell()
    inputs = layers.Input(shape=(None, None, None, 1))
    layer = layers.RNN(cell, return_sequences=True, time_major=False, stateful=False, unroll=False)
    outputs = layer(inputs)

    # Create a model
    model = models.Model(inputs=inputs, outputs=outputs)

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])

    # Print the model summary
    print(model.summary())

    x = tf.random.normal(shape=(1, 10, 128, 128, 1))
    y = model.predict(x)
    print(y.shape)

