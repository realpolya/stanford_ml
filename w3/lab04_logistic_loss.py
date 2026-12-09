"""
Week 3 Lab 04 – Logistic Regression + Logistic Loss
"""

import numpy as np
import matplotlib.pyplot as plt
from plt_logistic_loss import  plt_logistic_cost, plt_two_logistic_loss_curves, plt_simple_example
from plt_logistic_loss import soup_bowl, plt_logistic_squared_error
plt.style.use('/Users/polinastepanova/Desktop/comp_design_coding/stanford_ml/deeplearning.mplstyle')

print("all good")

# shows the local minimum for squared error cost function in linear regression
# soup_bowl()

# this kind of cost function does not work as well for logistic regression

# try the logistic regression on categorical data
x_train = np.array([0., 1, 2, 3, 4, 5],dtype=np.longdouble)
y_train = np.array([0,  0, 0, 1, 1, 1],dtype=np.longdouble)
plt_simple_example(x_train, y_train)

# produce logistic squared error cost function
plt.close('all')
plt_logistic_squared_error(x_train,y_train)
plt.show()
# this plot is not even close to being as neat as the soup bowl

# loss – measure of how wrong this prediction is
# cost – average of all losses

plt_two_logistic_loss_curves()

plt.close('all')
cst = plt_logistic_cost(x_train,y_train)