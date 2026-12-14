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
# plt.show()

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


# check the implementation of the function
X_tmp = np.array([[0.5, 1.5], [1,1], [1.5, 0.5], [3, 0.5], [2, 2], [1, 2.5]])
y_tmp = np.array([0, 0, 0, 1, 1, 1])
w_tmp = np.array([2.,3.])
b_tmp = 1.
dj_db_tmp, dj_dw_tmp = compute_gradient_logistic(X_tmp, y_tmp, w_tmp, b_tmp)
print(f"dj_db: {dj_db_tmp}" )
print(f"dj_dw: {dj_dw_tmp.tolist()}" )


# write function to approximate w, b
def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    '''
    Performs batch gradient descent

    Args: 
        X – ndarray (m,n) – data of m examples with n features
        y – ndarray (m,) – target values
        w_in – ndarray (n,) – initial values of model parameters
        b_in – scalar – initial values of model parameter
        alpha – float – learning rate
        num_iters – scalar – number of iterations to run gradient descent

    Returns:
        w – ndarray (n,) – updated values of parameters
        b – scalar – updated value of parameter
    '''

    J_history = []

    # create a copy of initial w
    w = copy.deepcopy(w_in)
    b = b_in

    # loop over the number of iterations
    for i in range(num_iters):

        # calculate the gradient and update the parameters
        dj_db, dj_dw = compute_gradient_logistic(X, y, w, b)

        # update parameters
        w -= alpha * dj_dw
        b -= alpha * dj_db

        # keep history of cost function
        if i < 10000:
            J_history.append(compute_cost_logistic(X, y, w, b))

        # Print cost every at intervals 10 times or as many iterations if < 10
        if i% math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]}   ")

    return w, b, J_history


# test gradient descent function
w_tmp  = np.zeros_like(X_train[0])
b_tmp  = 0.
alph = 0.1
iters = 10000

w_out, b_out, _ = gradient_descent(X_train, y_train, w_tmp, b_tmp, alph, iters) 
print(f"\nupdated parameters: w:{w_out}, b:{b_out}")


# plot results of gradient descent
fig,ax = plt.subplots(1,1,figsize=(5,4))
# plot the probability 
plt_prob(ax, w_out, b_out)

# Plot the original data
ax.set_ylabel(r'$x_1$')
ax.set_xlabel(r'$x_0$')   
ax.axis([0, 4, 0, 3.5])
plot_data(X_train,y_train,ax)

# Plot the decision boundary
x0 = -b_out/w_out[0]
x1 = -b_out/w_out[1]
ax.plot([0,x0],[x1,0], c=dlc["dlblue"], lw=1)
# plt.show()


# another data set 
x_train = np.array([0., 1, 2, 3, 4, 5])
y_train = np.array([0,  0, 0, 1, 1, 1])

fig,ax = plt.subplots(1,1,figsize=(4,3))
plt_tumor_data(x_train, y_train, ax)
plt.show()

w_range = np.array([-1, 7])
b_range = np.array([1, -14])
quad = plt_quad_logistic( x_train, y_train, w_range, b_range )