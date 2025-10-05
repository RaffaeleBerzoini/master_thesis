import numpy as np
import matplotlib.pyplot as plt

def gamma_transformation_curve(high_in, high_out, low_in, low_out, gamma=3.5):
    # Create an array of input intensity values from low_in to high_in.
    img = np.linspace(low_in, high_in, 500)
    
    # Apply the gamma transformation formula.
    transformed = low_out + ((high_out - low_out) * ((img - low_in + 1e-5) / (high_in - low_in + 1e-5)) ** gamma)
    
    # Return the original and transformed values for plotting.
    return img, transformed

# Define the parameters for the transformation.
high_in = 1000
high_out = 1
low_in = -500
low_out = -1
gamma = 1.5

# Get the input and transformed output values.
img, transformed = gamma_transformation_curve(high_in, high_out, low_in, low_out, gamma)

# Plot the transformation curve.
plt.figure(figsize=(24, 6))
plt.plot(img, transformed, label=f'Gamma Transformation (Gamma={gamma})')
plt.xlabel('Input Intensity', fontsize=24)
plt.ylabel('Output Intensity', fontsize=24)
plt.title('Gamma Transformation Curve')
plt.xticks(np.arange(low_in, high_in+1, 250), fontsize=18) # Set x-axis ticks every 100 units
plt.yticks(fontsize=18) # Set y-axis ticks every 0.25 units
plt.legend(fontsize=18)
plt.grid(True)
plt.show()
