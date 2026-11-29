
import csv
import time
from fpylll import IntegerMatrix, LLL

# ==================================
# 1. 公开实例和固定参数
# ==================================

n = 5
a = [68, 43, 85, 53, 111]
M = 121

c = 1111

# 测试不同的 r
r_values = [15, 16, 20, 24, 28, 31]

# 搜索 k 的范围
k_values = range(9)


# ==================================
# 2. 根据 r 和 k 构造格基
# ==================================

def build_basis(r, k):
    s = [ai % r for ai in a]
    p = [ai // r for ai in a]

    m = M % r
    p0 = M // r

    B = []

    for i in range(n):
        row = [0] * (n + 3)

        row[i] = 2
        row[n] = c * s[i]
        row[n + 1] = c * p[i]

        B.append(row)

    last_row = [1] * n
    last_row.append(c * (k * r + m))
    last_row.append(c * (p0 - k))
    last_row.append(1)

    B.append(last_row)

    return B


# ==================================
# 3. LLL 和候选解筛选
# ==================================

def solve_for_k(r, k):
    B = build_basis(r, k)

    B_mat = IntegerMatrix.from_matrix(B)

    start = time.perf_counter()
    LLL.reduction(B_mat)
    elapsed = time.perf_counter() - start

    for i in range(B_mat.nrows):
        z = [B_mat[i, j] for j in range(B_mat.ncols)]

        valid = (
            z[n] == 0
            and z[n + 1] == 0
            and abs(z[n + 2]) == 1
            and all(v in (-1, 1) for v in z[:n])
        )

        if not valid:
            continue

        recovered_x = [
            abs(z[j] - z[n + 2]) // 2
            for j in range(n)
        ]

        if not all(v in (0, 1) for v in recovered_x):
            continue

        result = sum(
            a[j] * recovered_x[j]
            for j in range(n)
        )

        if result == M:
            return True, recovered_x, elapsed

    return False, None, elapsed


# ==================================
# 4. 自动遍历 r 和 k
# ==================================

records = []

print("========== r 参数实验 ==========")

for r in r_values:

    print(f"\n开始测试 r={r}")

    found_for_r = False

    for k in k_values:

        found, solution, elapsed = solve_for_k(r, k)

        if found:
            print(
                f"  k={k}: 找到解 {solution}, "
                f"LLL时间={elapsed:.6f}s"
            )
            found_for_r = True
        else:
            print(
                f"  k={k}: 未找到候选, "
                f"LLL时间={elapsed:.6f}s"
            )

        records.append({
            "r": r,
            "r_bit_length": r.bit_length(),
            "k": k,
            "found": found,
            "solution": str(solution) if found else "",
            "verified": found,
            "lll_time": elapsed
        })

    if found_for_r:
        print(f"r={r}: 至少有一个 k 找到经过验证的解")
    else:
        print(f"r={r}: 当前搜索范围内没有找到经过验证的解")


# ==================================
# 5. 保存 CSV
# ==================================

with open(
    "paper_rk_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "r",
            "r_bit_length",
            "k",
            "found",
            "solution",
            "verified",
            "lll_time"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\n实验记录已保存到 paper_rk_results.csv")
