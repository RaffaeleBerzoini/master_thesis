import keras

import time
import requests
import signal
import sys

token = "your_telegram_bot_token"
chat_id = "398276359"
num_of_updates = 5

def handleMessage(msg_text, string_resp):
    if msg_text == '/start':
        send_message("Hello, " + string_resp['message']['from']['first_name'])
    else:
        send_message("Invalid command\nValid commands are:\n\n None")

def make_request():
    resp = requests.get("https://api.telegram.org/bot" + token + "/getUpdates?=-" + str(num_of_updates)).json()

    string_resps = resp['result'][-1:]
    for string_resp in string_resps:
        with open('last_message_id.txt', 'r') as f:
            last_message_id = int(f.read())
            if string_resp['message']['message_id'] == last_message_id:
                continue
        last_message_id = string_resp['message']['message_id']
        with open('last_message_id.txt', 'w') as f:
            f.write(str(last_message_id))
        msg_text = string_resp['message']['text']
        print(string_resp['message']['from']['first_name'] + ": " + msg_text)
        handleMessage(msg_text, string_resp)


def send_message(text: str):
    global chat_id
    postRequest(chat_id, text)
            

def postRequest(sender_id, text):
    url = ("https://api.telegram.org/bot"+token+"/sendMessage?chat_id="+str(sender_id)+"&text="+text)
    url_txt = requests.post(url)

    payload_txt = {
        "UrlBox":url_txt,
        "AgentList" : "Google Chrome",
        "VersionsList" : "HTTP/1.1",
        "MethodList" : "POST"
    }
    req = requests.post("https://www.httpdebugger.com/tools/ViewHttpHeaders.aspx", payload_txt)

def read_global_params(file_path):
    # Reading all lines from the file
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    return ''.join(lines)

class OnEpochEndTelegramCallback(keras.callbacks.Callback):
    def __init__(self, file_path):
        super().__init__()
        global_params = read_global_params(file_path)
        text = "Training started" + "\n\n" + \
                "Global params: " + "\n" + \
                global_params        
        send_message(text)

    def on_epoch_end(self, epoch, logs=None):
        text =  "Epoch " + str(epoch) + " ended\n" + \
                "Loss: " + str(logs['loss']) + "\n" + \
                "Dice: " + str(logs['dice']) + "\n" + \
                "Val loss: " + str(logs['val_loss']) + "\n" + \
                "Val dice: " + str(logs['val_dice']) + "\n" + \
                "Learning rate: " + str(logs['lr'])       
        send_message(text) 