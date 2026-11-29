
from fpylll import IntegerMatrix, LLL
import math
import time
import csv


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def gram_schmidt(basis):
    orthogonal = []

    for b in basis:
        v = b.copy()

        for u in orthogonal:
            coefficient = dot(b, u) / dot(u, u)
            for i in range(len(v)):
                v[i] -= coefficient * u[i]

        orthogonal.append(v)

    return orthogonal


def babai(basis, target):
    orthogonal = gram_schmidt(basis)
    residual = target.copy()
    lattice_vector = [0] * len(target)

    for i in range(len(basis) - 1, -1, -1):
        coefficient = dot(
            residual, orthogonal[i]
        ) / dot(orthogonal[i], orthogonal[i])

        z = round(coefficient)

        for j in range(len(target)):
            residual[j] -= z * basis[i][j]
            lattice_vector[j] += z * basis[i][j]

    distance = math.sqrt(dot(residual, residual))

    return lattice_vector, residual, distance


# 两组测试数据
instances = [
    {
        "name": "A",
        "a": [68, 43, 85, 53, 111],
        "M": 121
    },
    {
        "name": "B",
        "a": [
            2904, 2469, 1709, 1072, 2557, 2678,
            3831, 1312, 2131, 1505, 2642, 3049,
            1555, 3421, 3948, 2178, 1801, 2368,
            2980, 3476, 3967, 2375, 3424, 3519
        ],
        "M": 19168
    }
]

C_values = [1, 4, 16]
results = []

for instance in instances:
    name = instance["name"]
    a = instance["a"]
    M = instance["M"]
    n = len(a)

    for C in C_values:
        print("\n" + "=" * 40)
        print(f"实例：{name}，C = {C}")

        start = time.perf_counter()

        R = []

        for i in range(n):
            row = [0] * (n + 1)
            row[i] = 2
            row[n] = C * a[i]
            R.append(row)

        B = IntegerMatrix.from_matrix(R)
        LLL.reduction(B)

        lll_time = time.perf_counter() - start

        basis = [
            [B[i, j] for j in range(B.ncols)]
            for i in range(B.nrows)
        ]

        u = [1] * n + [C * M]

        start = time.perf_counter()

        lattice_vector, residual, distance = babai(basis, u)

        x = [(1 - d) // 2 for d in residual[:n]]

        success = False

        if all(d in (-1, 1) for d in residual[:n]) and residual[n] == 0:
            if all(bit in (0, 1) for bit in x):
                if sum(a[i] * x[i] for i in range(n)) == M:
                    success = True

        search_time = time.perf_counter() - start

        print(f"实验结果：{'成功' if success else '失败'}")

        if success:
            print("找到有效解：", x)
            print("验证结果：", sum(a[i] * x[i] for i in range(n)))

        print(f"矩阵构造与 LLL 时间：{lll_time:.6f} 秒")
        print(f"Babai 与验证时间：{search_time:.6f} 秒")
        print(f"距离：{distance:.6f}")

        results.append({
            "instance": name,
            "n": n,
            "C": C,
            "success": success,
            "lll_time": lll_time,
            "search_time": search_time,
            "distance": distance,
            "solution": str(x) if success else ""
        })


with open(
    "direct_cvp_all_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "instance", "n", "C", "success",
            "lll_time", "search_time", "distance", "solution"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print("\n全部实验完成！结果保存到 direct_cvp_all_results.csv")
