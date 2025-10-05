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
from keras.optimizers import Adam
from keras.callbacks import TensorBoard, ModelCheckpoint, LearningRateScheduler
from keras.callbacks import CSVLogger
from keras.models import load_model

from train_utils.scores_losses import foc_tversky_loss, dice, liver_w, bladder_w, lungs_w, kidneys_w, bones_w
from model.unet_lstm_2d import get_UnetLSTM2D
from train_utils import dataset_utils
from configuration.config import get_gpu_memory, get_img_dim, get_series_length, GPU_ID

import numpy as np
from distutils.dir_util import copy_tree
import matplotlib.pyplot as plt

from evaluate import evaluate

EPOCHS = 300
TIME_STEPS = get_series_length()
BATCH_SIZE = 6
IMG_SIZE = get_img_dim()
STEP_SIZE = 20
GAMMA = 0.6
INITIAL_LR = 0.004
OFFSET_TRAIN = len(dataset_utils.input_img_paths) // BATCH_SIZE
OFFSET_TEST = len(dataset_utils.input_test_img_paths) // BATCH_SIZE

from datetime import datetime
from train_utils import telegram_callback
from train_utils.telegram_callback import send_message

DIVIDER = '-----------------------------------------'

def save_variables_to_file(filename):
    with open(filename, "w") as file:
        file.write(f"EPOCHS = {EPOCHS}\n")
        file.write(f"TIME_STEPS = {TIME_STEPS}\n")
        file.write(f"BATCH_SIZE = {BATCH_SIZE}\n")
        file.write(f"IMG_SIZE = {IMG_SIZE}\n")
        file.write(f"STEP_SIZE = {STEP_SIZE}\n")
        file.write(f"GAMMA = {GAMMA}\n")
        file.write(f"INITIAL_LR = {INITIAL_LR}\n")
        file.write(f"OFFSET_TRAIN = {OFFSET_TRAIN}\n")
        file.write(f"OFFSET_TEST = {OFFSET_TEST}\n")
        file.write(f"liver_w = {liver_w}\n")
        file.write(f"bladder_w = {bladder_w}\n")
        file.write(f"lungs_w = {lungs_w}\n")
        file.write(f"kidneys_w = {kidneys_w}\n")
        file.write(f"bones_w = {bones_w}\n")

def get_lr_schedluer(step_size = 15, gamma = 0.5, initial_lr = 0.1):

    def step_decay(epoch):
            """
            Learning rate scheduler used by callback
            Reduces learning rate depending on number of epochs
            """
            lr = initial_lr * (gamma ** np.floor(epoch/step_size))

            return lr
    
    return step_decay

def train(time_steps=TIME_STEPS):
    
    print(DIVIDER)    
    now = datetime.now() # current date and time
    date_time = now.strftime("%Y%m%d-%H%M%S")
    print("Training of: ", date_time)
    print(DIVIDER)

    model = get_UnetLSTM2D(batch_size=BATCH_SIZE)

    model.compile(optimizer=Adam(learning_rate=1e-2), 
                  loss=foc_tversky_loss, 
                  metrics=dice)

    print(' Model Summary')
    print(DIVIDER)
    print(model.summary())
    print("Model Inputs: {ips}".format(ips=model.inputs))
    print("Model Outputs: {ops}".format(ops=model.outputs))

    # train and validation batch-generators
    dataset_utils.input_img_paths = dataset_utils.input_img_paths[:]
    dataset_utils.target_img_paths = dataset_utils.target_img_paths[:]
    dataset_utils.input_test_img_paths = dataset_utils.input_test_img_paths[:]
    dataset_utils.target_test_img_paths = dataset_utils.target_test_img_paths[:]
    train_dataset = dataset_utils.DataGen(batch_size=BATCH_SIZE, time_steps=time_steps, img_size=IMG_SIZE, 
                                          input_paths=dataset_utils.input_img_paths, 
                                          target_paths=dataset_utils.target_img_paths,
                                          offset=OFFSET_TRAIN)
    val_dataset = dataset_utils.DataGen(batch_size=BATCH_SIZE, time_steps=time_steps, img_size=IMG_SIZE, 
                                        input_paths=dataset_utils.input_test_img_paths, 
                                        target_paths=dataset_utils.target_test_img_paths,
                                        offset=OFFSET_TEST)
    # tensorboard
    tboard = "build/" + date_time + "/tb_logs"
    tb_call = TensorBoard(log_dir=tboard)

    # float-model saving during training
    chkpt_dir = "build/" + date_time + "/floating_model_checkpoints"
    chkpt_call = ModelCheckpoint(
        filepath=os.path.join(chkpt_dir, '{val_loss:.4f}-f_model.ckpt'),        
        monitor='val_loss',
        save_weights_only=True,
        verbose=1,
        save_best_only=True)
    
    logdir = "build/" + date_time + "/train_log.csv"
    csv_logger = CSVLogger(logdir, append=True, separator=';')

    lr_scheduler_call = LearningRateScheduler(schedule=get_lr_schedluer(step_size=STEP_SIZE, gamma=GAMMA, initial_lr=INITIAL_LR),
                                              verbose=1)    
    
    print('\n' + DIVIDER)
    print(' Training model with training set..')
    print(DIVIDER)

    # make folder for saving trained model checkpoint
    os.makedirs(chkpt_dir, exist_ok=True)  # does not raise an error if the directory already exists
    os.makedirs('build/' + date_time + '/model', exist_ok=True)
    copy_tree("model/", 'build/' + date_time + '/model')  # copy model files to build folder
    save_variables_to_file('build/' + date_time + '/global_params.txt')

    callbacks_list = [tb_call, chkpt_call, lr_scheduler_call, csv_logger, 
                      telegram_callback.OnEpochEndTelegramCallback('build/' + date_time + '/global_params.txt')]

    # run training
    epochs = EPOCHS
    model.fit(train_dataset,
              epochs=epochs,
              validation_data=val_dataset,
              validation_freq=1,
              callbacks=callbacks_list,
              verbose=1,
              shuffle=False)

    print("\nTensorBoard can be opened with the command: tensorboard --logdir={dir} --host localhost --port 6006".format(dir=tboard))

    return model, date_time


if __name__ == '__main__':
    # _, date_time = train(time_steps=TIME_STEPS)    
    date_time = '20240204-185944-best'
    model = get_UnetLSTM2D(batch_size=BATCH_SIZE)
    print(model.summary())

    val_dataset = dataset_utils.DataGen(batch_size=BATCH_SIZE, time_steps=TIME_STEPS, img_size=IMG_SIZE, 
                                        input_paths=dataset_utils.input_test_img_paths, 
                                        target_paths=dataset_utils.target_test_img_paths,
                                        offset=OFFSET_TEST)  

    # todo maybe change to checkpoint with lowest validation loss
    latest = tf.train.latest_checkpoint('build/' + date_time + '/floating_model_checkpoints/')
    print(latest)
    model.compile(optimizer=Adam(learning_rate=INITIAL_LR), 
                  loss=foc_tversky_loss, 
                  metrics=dice)
    model.load_weights(latest).expect_partial()

    model.evaluate(val_dataset)
    report = evaluate(date_time=date_time, offset=OFFSET_TEST, batch_size=BATCH_SIZE)
    send_message(report)

    with open('build/' + date_time + '/global_params.txt', "a") as file:
        file.write(report)

    def display_all_timesteps(preds, ground_truth, inputs, sample_index=0, data_set="validation"):
        # Taking argmax to get the most probable label for each pixel
        pred_labels = np.argmax(preds[sample_index], axis=-1)
        true_labels = np.argmax(ground_truth[sample_index], axis=-1)
        input_imgs = inputs[sample_index]

        num_timesteps = preds.shape[1]
        fig, axes = plt.subplots(3, num_timesteps, figsize=(num_timesteps * 3, 9))

        for i in range(num_timesteps):
            # Displaying input images
            axes[0, i].imshow(input_imgs[i])
            axes[0, i].set_title(f'Input Timestep {i}')
            axes[0, i].axis('off')

            # Displaying predicted labels
            axes[1, i].imshow(pred_labels[i])
            axes[1, i].set_title(f'Pred Timestep {i}')
            axes[1, i].axis('off')

            # Displaying ground truth labels
            axes[2, i].imshow(true_labels[i])
            axes[2, i].set_title(f'GT Timestep {i}')
            axes[2, i].axis('off')

        plt.tight_layout()
        plt.savefig("build/" + date_time + "/input_output_vs_ground_truth_" + data_set + ".png", bbox_inches='tight', pad_inches=0)

    train_dataset = dataset_utils.DataGen(batch_size=BATCH_SIZE, time_steps=TIME_STEPS, img_size=IMG_SIZE, 
                                        input_paths=dataset_utils.input_img_paths, 
                                        target_paths=dataset_utils.target_img_paths,
                                        offset=OFFSET_TRAIN)
    # Shape of both: (BATCH_SZIE, 32, 64, 64, 6)
    x, ground_truth = val_dataset.__getitem__(0)
    predictions = model.predict(x)
    display_all_timesteps(predictions, ground_truth, x, sample_index=0, data_set="validation")
    x, ground_truth = train_dataset.__getitem__(0)
    predictions = model.predict(x)
    display_all_timesteps(predictions, ground_truth, x, sample_index=0, data_set="train")
