import numpy as np

y_true = {0: np.array([0, 1, 0, 0, 0]),
          1: np.array([0, 1, 1, 1, 0]),
          2: np.array([0, 1, 1, 1, 0]),
          3: np.array([0, 1, 1, 1, 0]),
          4: np.array([0, 0, 0, 0, 0]),}
y_true = np.array(list(y_true.values()))
print("y_true")
print(y_true)

y_pred = {0: np.array([0, 0, 0, 0, 0]),
          1: np.array([1, 1, 0, 1, 1]),
          2: np.array([0, 1, 1, 1, 0]),
          3: np.array([0, 0, 1, 1, 0]),
          4: np.array([0, 0, 0, 0, 0]),}
y_pred = np.array(list(y_pred.values()))
print("y_pred")
print(y_pred)


y_true_prev = {0: np.array([0, 0, 0, 0, 0]),
               1: np.array([0, 0, 1, 1, 1]),
               2: np.array([0, 1, 1, 1, 0]),
               3: np.array([0, 1, 1, 1, 0]),
               4: np.array([0, 0, 0, 0, 0]),}
y_true_prev = np.array(list(y_true_prev.values()))
print("y_true_prev")
print(y_true_prev)

y_pred_prev = {0: np.array([0, 0, 0, 0, 0]),
               1: np.array([0, 1, 1, 1, 1]),
               2: np.array([0, 1, 1, 1, 0]),
               3: np.array([0, 0, 1, 1, 0]),
               4: np.array([0, 0, 0, 1, 0]),}
y_pred_prev = np.array(list(y_pred_prev.values()))
print("y_pred_prev")
print(y_pred_prev)

print("y_p = y_true_prev * y_true") # positive y_true_prev and y_true
y_p = y_true_prev * y_true
print(y_p)
print("y_pp = y_p * y_pred_prev") # TP previous frame that are also positive in current ground_truth
y_pp = y_p * y_pred_prev
print(y_pp)
print("y_p_loss = y_pp * (1 - y_pred)") # positive in both ground_truth, well predicted in previous frame, but not in current frame 
y_p_loss = y_pp * (1 - y_pred)
print(y_p_loss)

print("y_n = (1 - y_true_prev) * (1 - y_true)") # negative y_true_prev and y_true
y_n = (1 - y_true_prev) * (1 - y_true)
print(y_n)
print("y_nn = y_n * (1 - y_pred_prev)") # TN previous frame that are also negative in current ground_truth
y_nn = y_n * (1 - y_pred_prev)
print(y_nn)
print("y_n_loss = y_nn * y_pred") # negative in both ground_truth, well predicted in previous frame, but not in current frame
y_n_loss = y_nn * y_pred
print(y_n_loss)