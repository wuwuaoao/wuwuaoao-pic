
import numpy as np
import time
import statistics
from fpylll import IntegerMatrix, LLL


# ============================================================
# 1. 多维子集和实例：n=20, d=5
# ============================================================

rng = np.random.default_rng(2026)

A = rng.integers(
    low=1,
    high=30,
    size=(5, 20)
)

x_known = rng.integers(
    low=0,
    high=2,
    size=20
)

# 根据已知解生成目标向量
t = A @ x_known

n = A.shape[1]
d = A.shape[0]

print("========== 多维子集和实例 ==========")
print("A =")
print(A)
print("已知解 x =", x_known)
print("目标向量 t =", t)
print("变量数量 n =", n)
print("约束数量 d =", d)
print("实例验证：", np.array_equal(A @ x_known, t))


# ============================================================
# 2. 构造多维子集和格基
# ============================================================

C = 10

R = np.hstack((
    2 * np.eye(n, dtype=int),
    C * A.T
))

u = np.concatenate((
    np.ones(n, dtype=int),
    C * t
))

print("\n========== 格基信息 ==========")
print("R 的形状：", R.shape)
print("R 的行秩：", np.linalg.matrix_rank(R))
print("环境维数：", R.shape[1])
print("目标向量 u =", u)


# ============================================================
# 3. 验证格构造恒等式
# ============================================================

z = x_known

left = z @ R - u

right = np.concatenate((
    2 * z - np.ones(n, dtype=int),
    C * (A @ z - t)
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

    orthogonal = []

    # Gram-Schmidt 正交化
    for i in range(len(basis)):
        v = basis[i].copy()

        for j in range(i):
            mu = np.dot(basis[i], orthogonal[j]) / np.dot(
                orthogonal[j], orthogonal[j]
            )
            v -= mu * orthogonal[j]

        orthogonal.append(v)

    # Babai 最近平面
    residual = target.copy()
    lattice_point = np.zeros(len(target))

    for i in range(len(basis) - 1, -1, -1):
        coefficient = round(
            np.dot(residual, orthogonal[i]) /
            np.dot(orthogonal[i], orthogonal[i])
        )

        lattice_point += coefficient * basis[i]
        residual -= coefficient * basis[i]

    return lattice_point, residual


# ============================================================
# 5. Direct CVP
# ============================================================

def direct_cvp(R, u, A, t):

    n = A.shape[1]

    # LLL 约简计时
    start = time.perf_counter()

    B = IntegerMatrix.from_matrix(R.tolist())
    LLL.reduction(B)

    lll_time = time.perf_counter() - start

    reduced_basis = [
        [B[i, j] for j in range(B.ncols)]
        for i in range(B.nrows)
    ]

    # Babai、解码和验证计时
    start = time.perf_counter()

    closest, residual = babai_nearest_plane(
        reduced_basis, u
    )

    closest = np.rint(closest).astype(int)
    residual = np.rint(residual).astype(int)

    candidate_float = closest[:n] / 2

    success = np.all(
        np.isclose(candidate_float, 0) |
        np.isclose(candidate_float, 1)
    )

    if success:
        candidate = np.rint(candidate_float).astype(int)
        success = np.array_equal(A @ candidate, t)

    decode_time = time.perf_counter() - start

    return success, lll_time, decode_time


# ============================================================
# 6. Kannan Embedding
# ============================================================

def kannan_embedding(R, u, A, t, h):

    n = A.shape[1]
    d = A.shape[0]
    dimension = R.shape[1]

    # 构造 Embedding 矩阵
    E = np.zeros(
        (n + 1, dimension + 1),
        dtype=int
    )

    E[:n, :dimension] = R
    E[n, :dimension] = u
    E[n, dimension] = h

    # LLL 约简计时
    start = time.perf_counter()

    B = IntegerMatrix.from_matrix(E.tolist())
    LLL.reduction(B)

    lll_time = time.perf_counter() - start

    # 扫描、解码和验证计时
    start = time.perf_counter()

    success = False

    for i in range(B.nrows):

        v = np.array(
            [B[i, j] for j in range(B.ncols)],
            dtype=int
        )

        # 统一最后一个坐标为 -h
        if v[-1] == h:
            v = -v

        if v[-1] != -h:
            continue

        # 中间 d 个约束坐标必须为 0
        if not np.all(v[n:n + d] == 0):
            continue

        # 前 n 个坐标必须为 ±1
        if not np.all(np.isin(v[:n], [-1, 1])):
            continue

        # 解码二进制解
        candidate = ((v[:n] + 1) // 2).astype(int)

        if not np.all((candidate == 0) | (candidate == 1)):
            continue

        # 回代原始方程
        if np.array_equal(A @ candidate, t):
            success = True
            break

    decode_time = time.perf_counter() - start

    return success, lll_time, decode_time


# ============================================================
# 7. 重复实验设置
# ============================================================

REPEAT = 10

results = []


# ============================================================
# 8. 实验一：Direct CVP
# ============================================================

print("\n\n########################################")
print("实验一：Direct CVP 重复实验")
print("########################################")

C = 10

R = np.hstack((
    2 * np.eye(n, dtype=int),
    C * A.T
))

u = np.concatenate((
    np.ones(n, dtype=int),
    C * t
))

successes = []
lll_times = []
decode_times = []

for run in range(REPEAT):

    success, lll_time, decode_time = direct_cvp(
        R, u, A, t
    )

    successes.append(success)
    lll_times.append(lll_time)
    decode_times.append(decode_time)

print("成功次数：", sum(successes), "/", REPEAT)
print("LLL 时间中位数：", statistics.median(lll_times))
print("Babai及验证时间中位数：", statistics.median(decode_times))

results.append((
    "Direct CVP",
    C,
    sum(successes),
    statistics.median(lll_times),
    statistics.median(decode_times)
))


# ============================================================
# 9. 实验二：Kannan 的 h 参数实验
# ============================================================

print("\n\n########################################")
print("实验二：Kannan h 参数重复实验")
print("########################################")

C = 10

R = np.hstack((
    2 * np.eye(n, dtype=int),
    C * A.T
))

u = np.concatenate((
    np.ones(n, dtype=int),
    C * t
))

h_values = [1, 2, 3, 4, 5, 8, 10]

for h in h_values:

    successes = []
    lll_times = []
    decode_times = []

    for run in range(REPEAT):

        success, lll_time, decode_time = kannan_embedding(
            R, u, A, t, h
        )

        successes.append(success)
        lll_times.append(lll_time)
        decode_times.append(decode_time)

    print(f"\nh = {h}")
    print("成功次数：", sum(successes), "/", REPEAT)
    print("LLL 时间中位数：", statistics.median(lll_times))
    print("扫描及验证时间中位数：", statistics.median(decode_times))

    results.append((
        "Kannan-h",
        h,
        sum(successes),
        statistics.median(lll_times),
        statistics.median(decode_times)
    ))


# ============================================================
# 10. 实验三：Kannan 的 C 参数实验
# ============================================================

print("\n\n########################################")
print("实验三：Kannan C 参数重复实验")
print("########################################")

h = 2

C_values = [1, 2, 5, 10, 20, 50, 100]

for C_test in C_values:

    R_test = np.hstack((
        2 * np.eye(n, dtype=int),
        C_test * A.T
    ))

    u_test = np.concatenate((
        np.ones(n, dtype=int),
        C_test * t
    ))

    successes = []
    lll_times = []
    decode_times = []

    for run in range(REPEAT):

        success, lll_time, decode_time = kannan_embedding(
            R_test, u_test, A, t, h
        )

        successes.append(success)
        lll_times.append(lll_time)
        decode_times.append(decode_time)

    print(f"\nC = {C_test}")
    print("成功次数：", sum(successes), "/", REPEAT)
    print("LLL 时间中位数：", statistics.median(lll_times))
    print("扫描及验证时间中位数：", statistics.median(decode_times))

    results.append((
        "Kannan-C",
        C_test,
        sum(successes),
        statistics.median(lll_times),
        statistics.median(decode_times)
    ))


# ============================================================
# 11. 实验结果汇总
# ============================================================

print("\n\n========== 全部实验结果汇总 ==========")

print(
    f"{'算法':<15}"
    f"{'参数':<10}"
    f"{'成功次数':<12}"
    f"{'LLL中位数(s)':<18}"
    f"{'解码中位数(s)':<18}"
)

for name, parameter, success_count, lll_time, decode_time in results:

    print(
        f"{name:<15}"
        f"{parameter:<10}"
        f"{success_count}/{REPEAT:<10}"
        f"{lll_time:<18.8f}"
        f"{decode_time:<18.8f}"
    )

print("\n========== 全部实验结束 ==========")
