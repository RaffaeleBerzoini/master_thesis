import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
  # Restrict TensorFlow to only use the first GPU
  try:
    tf.config.set_visible_devices(gpus[1], 'GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
  except RuntimeError as e:
    # Visible devices must be set before GPUs have been initialized
    print(e)
from tensorflow import keras
from keras import layers # tf-cpu env
from keras.models import Model

DIVIDER = '-----------------------------------------'

def cba(unet, num_filters=16, kernel_size=(3, 3), activation='relu', padding='same'):
    """
    Convolution - BatchNorm - Activation
    """
    unet = layers.Conv2D(num_filters, kernel_size, padding=padding)(unet)
    unet = layers.BatchNormalization()(unet)
    unet = layers.Activation(activation)(unet)

    return unet


def down_block(unet, num_filters, kernel_size=(3, 3), activation='relu', padding='same', dropout_rate=0.15,
               pool_size=(2, 2), pool_and_drop=True, concatenations=None):
    """
    Encoding layer
    Convolution - BatchNorm - Activation - Max Pooling - Dropout
    """
    if concatenations is None:
        concatenations = []
    unet = cba(unet, num_filters, kernel_size, activation, padding)
    unet = cba(unet, num_filters, kernel_size, activation, padding)

    concatenations.append(unet)

    if pool_and_drop is True:
        unet = layers.MaxPooling2D(pool_size=pool_size)(unet)
        unet = layers.Dropout(rate=dropout_rate)(unet)

    return unet


def up_block(unet, num_filters, concatenations, kernel_size=(3, 3), activation='relu', strides=(2, 2), padding='same',
             dropout_rate=0.15):
    """Decoding layer"""
    unet = layers.Conv2DTranspose(num_filters, kernel_size, strides=strides, padding=padding)(unet)
    unet = layers.concatenate([unet, concatenations.pop()])
    unet = layers.Dropout(rate=dropout_rate)(unet)
    unet = cba(unet, num_filters, kernel_size, activation, padding)
    unet = cba(unet, num_filters, kernel_size, activation, padding)

    return unet


def get_unet(num_classes, num_input_channels=1, num_layers=4, num_filters=4, last_activation='relu'):
    """
    @param img_size: dimension of images fed to the Net
    @param num_classes: number of classes present in the dataset
    @param batch_size: number of slices in each batch
    @param num_layers: number of layers of the encoding and decoding path.
    @param num_filters: Number of filters of first encoding layer. This number is doubled for each encoding layer
    and halved for each decoding layer
    @return: A U-Net will have 2*num_layers + 1 layers
    """
    inputs = layers.Input(shape=(128, 128, num_input_channels))  # (img_h, img_w, 1)
    unet = inputs
    LAYERS = num_layers

    concatenations = []

    for i in range(LAYERS):
        unet = down_block(unet, num_filters=num_filters * (2 ** i),
                          concatenations=concatenations)  # up to 16*32 filters

    unet = down_block(unet, num_filters=num_filters * (2 ** LAYERS), pool_and_drop=False, concatenations=concatenations)

    concatenations.pop()  # remove last element, not needed for upscaling

    for i in range(LAYERS):
        unet = up_block(unet, num_filters=num_filters * (2 ** (LAYERS - i)), concatenations=concatenations)

    output = layers.Conv2D(num_classes, (3, 3), padding='same', activation=last_activation)(unet) # TODO: softmax should be removed? Maybe relu since i have softmax in the LSTMConv2D layer
    
    # define and return the model
    return Model(inputs, output)

if __name__ == '__main__':
    # Create a model
    print(get_unet(num_classes=6, num_input_channels=8, num_layers=4, num_filters=4, last_activation=None).summary())
    # print(get_unet(num_classes=6, num_input_channels=6, num_layers=4, num_filters=4, last_activation='softmax').summary())
    