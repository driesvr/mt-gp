import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class MultitaskGP(BaseEstimator, RegressorMixin):
    """Multi-task Gaussian Process Regressor (ICM kernel).

    Parameters
    ----------
    n_tasks : int, default=2
        Number of tasks.
    noise : float, default=1e-2
        Initial observation noise variance (shared across tasks).
    n_restarts : int, default=5
        Number of random restarts for hyperparameter optimization.
    random_state : int or None, default=None
        Random seed for reproducibility.

    Attributes (after fit)
    ----------------------
    length_scale_ : ndarray of shape (n_features,)
        Learned ARD length scales.
    B_ : ndarray of shape (n_tasks, n_tasks)
        Learned task covariance matrix.
    noise_ : float
        Learned observation noise variance.
    log_marginal_likelihood_ : float
        Log marginal likelihood at optimum.
    """

    def __init__(self, n_tasks=2, noise=1e-2, n_restarts=5, random_state=None):
        self.n_tasks = n_tasks
        self.noise = noise
        self.n_restarts = n_restarts
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Kernel helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rbf(X1, X2, length_scale):
        """ARD RBF kernel."""
        sq = cdist(X1 / length_scale, X2 / length_scale, "sqeuclidean")
        return np.exp(-0.5 * sq)

    def _unpack_chol(self, chol_params):
        """Cholesky params -> lower triangular L (diagonal stored in log space)."""
        L = np.zeros((self.n_tasks, self.n_tasks))
        k = 0
        for i in range(self.n_tasks):
            for j in range(i + 1):
                if i == j:
                    L[i, j] = np.exp(chol_params[k])
                else:
                    L[i, j] = chol_params[k]
                k += 1
        return L

    def _n_chol_params(self):
        return self.n_tasks * (self.n_tasks + 1) // 2

    def _unpack_theta(self, theta):
        n_f = self.n_features_in_
        n_c = self._n_chol_params()
        log_ls = theta[:n_f]
        chol_params = theta[n_f : n_f + n_c]
        log_noise = theta[n_f + n_c]
        return np.exp(log_ls), self._unpack_chol(chol_params), np.exp(log_noise)

    def _build_K(self, X1, t1, X2, t2, ls, L, noise=None):
        """Full covariance: K_rbf(X1, X2) * B[t1, t2]  (+  noise * I)."""
        K_x = self._rbf(X1, X2, ls)
        B = L @ L.T
        K_t = B[np.ix_(t1, t2)]
        K = K_x * K_t
        if noise is not None:
            K[np.diag_indices_from(K)] += noise
        return K

    # ------------------------------------------------------------------
    # Log marginal likelihood
    # ------------------------------------------------------------------

    def _nll(self, theta):
        """Negative log marginal likelihood."""
        try:
            ls, L, noise = self._unpack_theta(theta)
            K = self._build_K(
                self.X_train_, self.t_train_,
                self.X_train_, self.t_train_,
                ls, L, noise,
            )
            C = cho_factor(K)
            alpha = cho_solve(C, self.y_centered_)
            nll = 0.5 * self.y_centered_ @ alpha
            nll += np.sum(np.log(np.diag(C[0])))
            nll += 0.5 * len(self.y_centered_) * np.log(2 * np.pi)
            if not np.isfinite(nll):
                return 1e10
            return nll
        except (np.linalg.LinAlgError, ValueError):
            return 1e10

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X, y, task_indices):
        """Fit the multi-task GP.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training inputs.  Samples from different tasks do NOT need to
            share the same input locations.
        y : array-like of shape (n_samples,)
            Target values.
        task_indices : array-like of shape (n_samples,)
            Integer task label for each sample (0-indexed).

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        task_indices = np.asarray(task_indices, dtype=int)
        if X.ndim == 1:
            X = X[:, None]

        self.n_features_in_ = X.shape[1]
        self.X_train_ = X
        self.t_train_ = task_indices

        # Per-task mean subtraction for numerical stability.
        self.y_mean_ = np.zeros(self.n_tasks)
        for t in range(self.n_tasks):
            mask = task_indices == t
            if mask.any():
                self.y_mean_[t] = y[mask].mean()
        self.y_centered_ = y - self.y_mean_[task_indices]

        # --- Optimise hyperparameters ---
        n_f = self.n_features_in_
        n_c = self._n_chol_params()
        n_params = n_f + n_c + 1

        rng = np.random.RandomState(self.random_state)
        best_nll = np.inf
        best_theta = None

        for i in range(self.n_restarts + 1):
            if i == 0:
                # Sensible defaults: unit length scales, identity B, user noise.
                theta0 = np.zeros(n_params)
                theta0[n_f + n_c] = np.log(max(self.noise, 1e-8))
            else:
                theta0 = rng.randn(n_params) * 0.5

            res = minimize(
                self._nll, theta0,
                method="L-BFGS-B",
                options={"maxiter": 500},
            )
            if res.fun < best_nll:
                best_nll = res.fun
                best_theta = res.x

        self.log_marginal_likelihood_ = -best_nll
        self.length_scale_, self.L_chol_, self.noise_ = self._unpack_theta(best_theta)
        self.B_ = self.L_chol_ @ self.L_chol_.T

        # Pre-compute Cholesky and weight vector for prediction.
        K = self._build_K(
            X, task_indices, X, task_indices,
            self.length_scale_, self.L_chol_, self.noise_,
        )
        self.L_factor_ = cho_factor(K)
        self.alpha_ = cho_solve(self.L_factor_, self.y_centered_)

        return self

    def predict(self, X, task_indices, return_std=False, return_cov=False):
        """Predict at new inputs.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        task_indices : array-like of shape (n_samples,)
        return_std : bool, default=False
        return_cov : bool, default=False

        Returns
        -------
        y_mean : ndarray of shape (n_samples,)
        y_std  : ndarray of shape (n_samples,)  — only if return_std
        y_cov  : ndarray of shape (n_samples, n_samples) — only if return_cov
        """
        check_is_fitted(self)
        X = np.asarray(X, dtype=np.float64)
        task_indices = np.asarray(task_indices, dtype=int)
        if X.ndim == 1:
            X = X[:, None]

        K_star = self._build_K(
            X, task_indices,
            self.X_train_, self.t_train_,
            self.length_scale_, self.L_chol_,
        )
        y_mean = K_star @ self.alpha_ + self.y_mean_[task_indices]

        if not (return_std or return_cov):
            return y_mean

        v = cho_solve(self.L_factor_, K_star.T)
        K_ss = self._build_K(
            X, task_indices, X, task_indices,
            self.length_scale_, self.L_chol_,
        )
        y_cov = K_ss - K_star @ v

        result = (y_mean,)
        if return_std:
            result += (np.sqrt(np.maximum(np.diag(y_cov), 0)),)
        if return_cov:
            result += (y_cov,)
        return result

    def score(self, X, y, task_indices):
        """R^2 score.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)
        task_indices : array-like of shape (n_samples,)
        """
        y = np.asarray(y, dtype=np.float64).ravel()
        y_pred = self.predict(X, task_indices)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1 - ss_res / ss_tot

    @property
    def task_covariance(self):
        """Learned task covariance matrix B."""
        check_is_fitted(self)
        return self.B_

    @property
    def task_correlation(self):
        """Task correlation matrix derived from B."""
        check_is_fitted(self)
        d = np.sqrt(np.diag(self.B_))
        return self.B_ / np.outer(d, d)

    def __repr__(self):
        return (
            f"MultitaskGP(n_tasks={self.n_tasks}, noise={self.noise}, "
            f"n_restarts={self.n_restarts}, random_state={self.random_state})"
        )
