import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from model.unet_lstm_2d import get_UnetLSTM2D

import tensorflow as tf
from keras.optimizers import Adam

import train_utils.dataset_utils as dataset_utils
from train_utils.dataset_utils import DataGen
from train_utils.scores_losses import foc_tversky_loss, dice
from masks_evaluation import evaluate_results
from configuration.config import get_img_dim, get_series_length

DIVIDER = '-----------------------------------------'

TIME_STEPS = get_series_length()
IMG_SIZE = get_img_dim()

def evaluate(date_time, offset, batch_size):

    model = get_UnetLSTM2D(batch_size=batch_size)
    latest = tf.train.latest_checkpoint('build/' + date_time + '/floating_model_checkpoints/')
    print(latest)

    datagen = DataGen(batch_size=batch_size, time_steps=TIME_STEPS, img_size=IMG_SIZE,
                      input_paths=dataset_utils.input_test_img_paths,
                      target_paths=dataset_utils.target_test_img_paths,
                      offset=offset) 
    
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss=foc_tversky_loss, 
                  metrics=dice)
    
    model.load_weights(latest).expect_partial()
    model.evaluate(datagen)

    preds = []
    true = []
    for i in range(datagen.__len__()):
        x, y = datagen.__getitem__(i)
        predictions = model.predict(x)
        for j in range(batch_size):
            for z in range(TIME_STEPS):
                preds.append(predictions[j][z])
                true.append(y[j][z])

    assert len(preds) == len(true)

    return evaluate_results(preds, true)


if __name__ == "__main__":
    evaluate(date_time = '20240103-104711')