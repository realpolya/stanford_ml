"""
Week 3 Lab 05 – Cost Function for Logistic Regression
"""

import numpy as np
import matplotlib.pyplot as plt
from lab_utils_common import  plot_data, sigmoid, dlc
plt.style.use('/Users/polinastepanova/Desktop/comp_design_coding/stanford_ml/deeplearning.mplstyle')

# start a dataset with two x features (age of patient and size of tumor)
# y – malignancy of tumor
X_train = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])  #(m,n)
y_train = np.array([0, 0, 0, 1, 1, 1]) 

fig,ax = plt.subplots(1,1,figsize=(4,4))
plot_data(X_train, y_train, ax)

# Set both axes to be from 0-4
ax.axis([0, 4, 0, 3.5])
ax.set_ylabel('$x_1$', fontsize=12)
ax.set_xlabel('$x_0$', fontsize=12)
plt.show()

def compute_cost_logistics(X, y, w, b):
    '''
    Computes cost, loops over all m examples

    Args: 
        X – ndarray (m,n) data m examples with n features
        y – ndarray (m,) target values
        w – ndarray (n,) model parameters
        b – scalar model parameters

    Returns:
        cost scalar
    '''

    cost = 0.0

    return cost
