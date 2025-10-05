import numpy as np
inputs = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19'] * 20

batch_size = 4
offset = len(inputs) // batch_size
print("offset: ", offset)
# offset = 6
number_of_batches = int(len(inputs) - 2 - (offset-1)*(batch_size - 1))
print("number_of_batches: ", number_of_batches)

def __getitem__(idx):
    indices = np.arange(idx, idx+1 + (offset-1)*(batch_size - 1), offset-1)
    # print(indices)
    elements = [inputs[i] for i in indices]
    print(elements)

for i in range(number_of_batches):
    print(f"Batch {i}")
    __getitem__(i)