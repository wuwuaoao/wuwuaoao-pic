
import time
import numpy as np
from fpylll import IntegerMatrix, LLL


# ============================================================
# 1. 多维子集和实例
# ============================================================

A = np.array([
    [3, 5, 7, 2, 6, 4, 8, 9],
    [2, 4, 6, 3, 5, 7, 1, 8],
    [5, 2, 4, 7, 3, 6, 8, 1]
], dtype=int)

x_known = np.array([1, 0, 1, 1, 0, 1, 0, 1], dtype=int)

t = A @ x_known

n = A.shape[1]
d = A.shape[0]

C = 10
h_values = [1, 2, 3, 4, 5, 8, 10]
C_values = [1, 2, 5, 10, 20, 50, 100]

REPEATS = 10


print("========== 多维子集和实例 ==========")
print("A =")
print(A)
print("已知解 x =", x_known)
print("目标向量 t =", t)
print("变量数量 n =", n)
print("约束数量 d =", d)
print("实例验证：", np.array_equal(A @ x_known, t))


# ============================================================
# 2. 构造 Direct CVP 格基
# ============================================================

def build_direct_lattice(A, t, C):
    n = A.shape[1]
    d = A.shape[0]

    # R_A = [2I_n | C A^T]
    R = np.hstack((
        2 * np.eye(n, dtype=int),
        C * A.T
    ))

    # u_A = (1, ..., 1, C*t_1, ..., C*t_d)
    u = np.concatenate((
        np.ones(n, dtype=int),
        C * t
    ))

    return R, u


R, u = build_direct_lattice(A, t, C)

print("\n========== 格基信息 ==========")
print("R_A =")
print(R)
print("R 的形状：", R.shape)
print("R 的行秩：", np.linalg.matrix_rank(R))
print("环境维数：", R.shape[1])
print("u_A =", u)


# ============================================================
# 3. 恒等式验证
# ============================================================

left = x_known @ R - u

right = np.concatenate((
    2 * x_known - 1,
    np.zeros(d, dtype=int)
))

print("\n========== 恒等式验证 ==========")
print("左侧 =", left)
print("右侧 =", right)
print("恒等式验证结果：", np.array_equal(left, right))


# ============================================================
# 4. Babai 最近平面算法
# ============================================================

def babai_nearest_plane(B, target):

    basis = np.array(B, dtype=float)
    target = np.array(target, dtype=float)

    # Gram-Schmidt 正交化
    orthogonal = []

    for i in range(len(basis)):
        v = basis[i].copy()

        for j in range(i):
            denominator = np.dot(
                orthogonal[j],
                orthogonal[j]
            )

            mu = np.dot(
                basis[i],
                orthogonal[j]
            ) / denominator

            v -= mu * orthogonal[j]

        orthogonal.append(v)

    # 从最后一行向第一行进行 Babai 取整
    residual = target.copy()
    lattice_point = np.zeros(len(target), dtype=float)

    for i in range(len(basis) - 1, -1, -1):

        coefficient = round(
            np.dot(residual, orthogonal[i])
            / np.dot(orthogonal[i], orthogonal[i])
        )

        lattice_point += coefficient * basis[i]

        # 注意：这里必须减去原始格基 basis[i]
        residual -= coefficient * basis[i]

    return lattice_point, residual


# ============================================================
# 5. Direct CVP
# ============================================================

def direct_cvp(A, t, C, show_detail=False):

    n = A.shape[1]

    R, u = build_direct_lattice(A, t, C)

    # 转换为 fpylll 格基
    B = IntegerMatrix.from_matrix(R.tolist())

    # LLL 约化
    start = time.perf_counter()
    LLL.reduction(B)
    lll_time = time.perf_counter() - start

    reduced_basis = np.array(
        [[B[i, j] for j in range(B.ncols)]
         for i in range(B.nrows)],
        dtype=int
    )

    # Babai 解码
    start = time.perf_counter()

    closest, residual = babai_nearest_plane(
        reduced_basis,
        u
    )

    # 转换成整数，消除浮点显示误差
    closest = np.rint(closest).astype(int)
    residual = u - closest

    candidate_float = closest[:n] / 2

    success = np.all(
        np.isclose(candidate_float, 0) |
        np.isclose(candidate_float, 1)
    )

    candidate = None

    if success:

        candidate = np.rint(candidate_float).astype(int)

        success = np.array_equal(
            A @ candidate,
            t
        )

    decode_time = time.perf_counter() - start

    if show_detail:

        print("\n----- Direct CVP 调试信息 -----")
        print("Babai 最近格点 =", closest)
        print("残差 =", residual)
        print("残差距离 =", np.linalg.norm(residual))
        print("候选解（除以2） =", candidate_float)

        if candidate is None:
            print("失败原因：候选解不是二进制向量")
        else:
            print("恢复候选解 =", candidate)
            print("A @ candidate =", A @ candidate)
            print("目标向量 t =", t)

            if success:
                print("验证成功")
            else:
                print("失败原因：候选解不满足原方程")

    return success, lll_time, decode_time


# ============================================================
# 6. 构造 Kannan Embedding 格基
# ============================================================

def build_kannan_lattice(A, t, C, h):

    R, u = build_direct_lattice(A, t, C)

    n = A.shape[1]

    # E = [ R  0 ]
    #     [ u  h ]
    upper = np.hstack((
        R,
        np.zeros((n, 1), dtype=int)
    ))

    lower = np.concatenate((
        u,
        np.array([h], dtype=int)
    )).reshape(1, -1)

    E = np.vstack((
        upper,
        lower
    ))

    return E


# ============================================================
# 7. Kannan Embedding 解码
# ============================================================

def kannan_embedding(A, t, C, h):

    n = A.shape[1]
    d = A.shape[0]

    E = build_kannan_lattice(A, t, C, h)

    B = IntegerMatrix.from_matrix(E.tolist())

    # LLL 约化
    start = time.perf_counter()
    LLL.reduction(B)
    lll_time = time.perf_counter() - start

    reduced_basis = np.array(
        [[B[i, j] for j in range(B.ncols)]
         for i in range(B.nrows)],
        dtype=int
    )

    # 扫描 LLL 约化后的基向量
    start = time.perf_counter()

    success = False
    candidate = None

    for v in reduced_basis:

        # 最后一维必须为 ±h
        if abs(v[-1]) != h:
            continue

        # 约束坐标必须全部为 0
        if not np.all(v[n:n + d] == 0):
            continue

        # 前 n 维必须全部为 ±1
        if not np.all(
            (v[:n] == 1) |
            (v[:n] == -1)
        ):
            continue

        # 将最后一维统一为 -h
        if v[-1] > 0:
            v = -v

        # 此时前 n 维应为 2x - 1
        candidate = ((v[:n] + 1) // 2).astype(int)

        # 检查是否为二进制向量
        if not np.all(
            (candidate == 0) |
            (candidate == 1)
        ):
            candidate = None
            continue

        # 回到原始多维子集和方程验证
        if np.array_equal(A @ candidate, t):
            success = True
            break

        candidate = None

    decode_time = time.perf_counter() - start

    return success, lll_time, decode_time, candidate


# ============================================================
# 8. 重复实验统计
# ============================================================

def run_direct_experiment():

    print("\n")
    print("#" * 40)
    print("实验一：Direct CVP 重复实验")
    print("#" * 40)

    success_count = 0
    lll_times = []
    decode_times = []

    for i in range(REPEATS):

        success, lll_time, decode_time = direct_cvp(
            A, t, C,
            show_detail=(i == 0)
        )

        if success:
            success_count += 1

        lll_times.append(lll_time)
        decode_times.append(decode_time)

    print("\nDirect CVP 实验结果：")
    print(f"成功次数：{success_count}/{REPEATS}")
    print(f"LLL 中位时间：{np.median(lll_times):.8f} 秒")
    print(f"Babai 解码中位时间：{np.median(decode_times):.8f} 秒")


def run_kannan_h_experiment():

    print("\n")
    print("#" * 40)
    print("实验二：Kannan Embedding 改变 h")
    print("#" * 40)

    for h in h_values:

        success_count = 0
        lll_times = []
        decode_times = []

        for _ in range(REPEATS):

            success, lll_time, decode_time, candidate = (
                kannan_embedding(A, t, C, h)
            )

            if success:
                success_count += 1

            lll_times.append(lll_time)
            decode_times.append(decode_time)

        print(f"\nh = {h}")
        print(f"成功次数：{success_count}/{REPEATS}")
        print(f"LLL 中位时间：{np.median(lll_times):.8f} 秒")
        print(f"解码中位时间：{np.median(decode_times):.8f} 秒")


def run_kannan_C_experiment():

    print("\n")
    print("#" * 40)
    print("实验三：Kannan Embedding 改变 C")
    print("#" * 40)

    h = 2

    for current_C in C_values:

        success_count = 0
        lll_times = []
        decode_times = []

        for _ in range(REPEATS):

            success, lll_time, decode_time, candidate = (
                kannan_embedding(A, t, current_C, h)
            )

            if success:
                success_count += 1

            lll_times.append(lll_time)
            decode_times.append(decode_time)

        print(f"\nC = {current_C}, h = {h}")
        print(f"成功次数：{success_count}/{REPEATS}")
        print(f"LLL 中位时间：{np.median(lll_times):.8f} 秒")
        print(f"解码中位时间：{np.median(decode_times):.8f} 秒")


# ============================================================
# 9. 主程序
# ============================================================

if __name__ == "__main__":

    run_direct_experiment()

    run_kannan_h_experiment()

    run_kannan_C_experiment()

    print("\n========== 全部实验结束 ==========")
