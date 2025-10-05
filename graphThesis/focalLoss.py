import numpy as np
import matplotlib.pyplot as plt

def focal_curve(high_in=1, high_out=1, low_in=0, low_out=0, gamma=3.5):
    # Create an array of input intensity values from low_in to high_in.
    index = np.linspace(low_in, high_in, 100)
    
    # Apply the gamma transformation formula.
    loss = (1 - index)**gamma
    
    # Return the original and transformed values for plotting.
    return index, loss

# Define different gamma values to plot.
gammas = [4, 1, 0.25]

# Plot the transformation curve for each gamma value.
plt.figure(figsize=(12, 6))
for gamma in gammas:
    img, transformed = focal_curve(gamma=gamma)
    plt.plot(img, transformed, label=f'Gamma = {gamma}')

plt.xlabel('Index Value', fontsize=24)
plt.ylabel('Loss Value', fontsize=24)
plt.title('Focal Loss for Different Gamma Values', fontsize=23)
plt.xticks(np.linspace(0, 1, 11), fontsize=18) # Set x-axis ticks every 0.1 units
plt.yticks(fontsize=18) # Set y-axis ticks font size
plt.legend(fontsize=18)
plt.grid(True)
plt.show()
