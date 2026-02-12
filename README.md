Sklearn Multi-task Gaussian Process Regression via the Intrinsic Coregionalization Model.

Learns a shared covariance structure across tasks:

    k((x, t), (x', t')) = k_rbf(x, x') * B[t, t']

where B is a positive semi-definite task covariance matrix and k_rbf is an
ARD RBF kernel. Does NOT require overlapping input spaces between tasks.

"""
>>> import numpy as np
>>> from mt_gp import MultitaskGP
>>>
>>> rng = np.random.default_rng(0)
>>> # Task 0: noisy sin, Task 1: noisy cos (correlated tasks, different inputs)
>>> X0 = rng.uniform(0, 6, (40, 1))
>>> y0 = np.sin(X0).ravel() + rng.normal(0, 0.1, 40)
>>> X1 = rng.uniform(0, 6, (30, 1))
>>> y1 = np.cos(X1).ravel() + rng.normal(0, 0.1, 30)
>>>
>>> X = np.vstack([X0, X1])
>>> y = np.concatenate([y0, y1])
>>> tasks = np.array([0]*40 + [1]*30)
>>>
>>> model = MultitaskGP(n_tasks=2, random_state=42)
>>> model.fit(X, y, tasks)
>>> print("Task correlation:\\n", model.task_correlation)
>>> y_pred, y_std = model.predict(X[:5], tasks[:5], return_std=True)
"""
