"""
Week 3 Lab 06 – Gradient Descent for Logistic Regression
"""

import copy, math
import numpy as np
import matplotlib.pyplot as plt
from lab_utils_common import dlc, plot_data, plt_tumor_data, sigmoid, compute_cost_logistic
from plt_quad_logistic import plt_quad_logistic, plt_prob
plt.style.use('/Users/polinastepanova/Desktop/comp_design_coding/stanford_ml/deeplearning.mplstyle')

# establish the data set
X_train = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y_train = np.array([0, 0, 0, 1, 1, 1])

# plot the data
fig,ax = plt.subplots(1,1,figsize=(4,4))
plot_data(X_train, y_train, ax)

ax.axis([0, 4, 0, 3.5])
ax.set_ylabel('$x_1$', fontsize=12)
ax.set_xlabel('$x_0$', fontsize=12)
plt.show()

# implement gradient descent
# the loop: repeat derivation until convergence
# calculation of current gradient

# compute current gradient function
def compute_gradient_logistic(X, y, w, b):
    '''
    Computes the gradient for logistic regression

    Args:
        X – ndarray (m,n) data with m examples and n features
        y – ndarray (m,) of target values
        w – ndarray (n,) of model parameters
        b – scalar model parameter
    
    Returns:
        dj_dw – ndarray (n,) gradient of the cost with respect to w
        dj_db – scalar – gradient of the cost with respect to b
        
    '''

    m,n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.

    # loop over examples
    for i in range(m):

        # calculate sigmoid function for current example
        f_wb_i = sigmoid(np.dot(X[i],w) + b)

        # calculate error between prediction and target value
        err_i = f_wb_i - y[i]

        # loop over features of this example
        for j in range(n):

            # calculate rate of change of the weight for this particular feature
            # reassign dj_dw
            dj_dw[j] += err_i * X[i,j]

        # calculate rate of change for scalar b
        dj_db += err_i

    # divide derivatives by number of examples
    dj_dw /= m
    dj_db /= m

    return dj_db, dj_dw


