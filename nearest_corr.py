import numpy as np
import sys

def project_psd(A):
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.maximum(eigvals, 0)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T

def project_unit_diag(A):
    return A - np.diag(np.diag(A)) + np.eye(A.shape[0])

def nearest_correlation(A, tol=1e-8, max_iter=10000):
    n = A.shape[0]
    delta_s = np.zeros((n, n))
    Y = A.copy()
    for k in range(1, max_iter + 1):
        R = Y - delta_s
        X = project_psd(R)
        delta_s = X - R
        Y = project_unit_diag(X)
        if np.linalg.norm(Y - X, 'fro') < tol * np.linalg.norm(Y, 'fro'):
            print(f"Converged in {k} iterations.")
            return Y
    print(f"Reached max iterations ({max_iter}).")
    return Y

def check_correlation_matrix(X, n, diag_tol=1e-6, psd_tol=1e-10):
    # Check unit diagonal
    diag_check = np.allclose(np.diag(X), np.ones(n), atol=diag_tol)
    print(f"Unit diagonal check (tol={diag_tol}): {'Passed' if diag_check else 'Failed'}")

    # Check PSD (eigenvalues >= -psd_tol to allow numerical noise)
    eigvals = np.linalg.eigh(X)[0]
    psd_check = np.all(eigvals >= -psd_tol)
    print(f"PSD check (tol={psd_tol}): {'Passed' if psd_check else 'Failed'}")

    if not diag_check or not psd_check:
        print("Warning: Output matrix may not be a valid correlation matrix. Inspect eigenvalues or input data.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python nearest_corr.py input_csv.csv output_csv.csv")
        sys.exit(1)
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    A = np.genfromtxt(input_file, delimiter=',')
    X = nearest_correlation(A)
    np.savetxt(output_file, X, delimiter=',')
    print(f"Nearest correlation matrix saved to {output_file}")

    # Reload and check the saved file
    X_loaded = np.genfromtxt(output_file, delimiter=',')
    n = X_loaded.shape[0]
    check_correlation_matrix(X_loaded, n)