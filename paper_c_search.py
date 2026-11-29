
import csv
import time
from fpylll import IntegerMatrix, LLL

n = 5
a = [68, 43, 85, 53, 111]
M = 121

r = 15
k = 1

c_values = [256, 512, 768, 1023, 1111]


def build_basis(c):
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


def solve(c):
    B = build_basis(c)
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

        x = [
            abs(z[j] - z[n + 2]) // 2
            for j in range(n)
        ]

        if not all(v in (0, 1) for v in x):
            continue

        if sum(a[j] * x[j] for j in range(n)) == M:
            return True, x, elapsed

    return False, None, elapsed


records = []

print("========== c 参数实验 ==========")

for c in c_values:
    found, solution, elapsed = solve(c)

    print(
        f"c={c}, 位数={c.bit_length()}, "
        f"找到解={found}, 解={solution}, "
        f"LLL时间={elapsed:.6f}s"
    )

    records.append({
        "c": c,
        "c_bit_length": c.bit_length(),
        "found": found,
        "solution": str(solution) if found else "",
        "verified": found,
        "lll_time": elapsed
    })


with open(
    "paper_c_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "c",
            "c_bit_length",
            "found",
            "solution",
            "verified",
            "lll_time"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\n实验记录已保存到 paper_c_results.csv")
