
from fpylll import IntegerMatrix, LLL
import time
import csv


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

        # 构造增广矩阵并执行 LLL
        start = time.perf_counter()

        R = []

        for i in range(n):
            row = [0] * (n + 1)
            row[i] = 2
            row[n] = C * a[i]
            R.append(row)

        u = [1] * n + [C * M]
        S = R + [u]

        B = IntegerMatrix.from_matrix(S)
        LLL.reduction(B)

        lll_time = time.perf_counter() - start

        # 扫描候选短向量
        start = time.perf_counter()

        solution = None
        valid_vectors = []

        for i in range(B.nrows):
            v = [B[i, j] for j in range(B.ncols)]

            if v[n] != 0:
                continue

            if not all(value in (-1, 1) for value in v[:n]):
                continue

            x = [(1 - value) // 2 for value in v[:n]]

            if sum(a[j] * x[j] for j in range(n)) == M:
                valid_vectors.append(v)

                if solution is None:
                    solution = x

        search_time = time.perf_counter() - start

        success = solution is not None

        # 输出实验结果
        if success:
            print("找到有效解：", solution)
            print("有效短向量数量：", len(valid_vectors))
            print("验证结果：", sum(
                a[j] * solution[j] for j in range(n)
            ))
        else:
            print("没有找到有效解。")

        print(f"实验结果：{'成功' if success else '失败'}")
        print(f"矩阵构造与 LLL 时间：{lll_time:.6f} 秒")
        print(f"候选扫描与验证时间：{search_time:.6f} 秒")

        results.append({
            "instance": name,
            "n": n,
            "C": C,
            "success": success,
            "valid_vectors": len(valid_vectors),
            "lll_time": lll_time,
            "search_time": search_time,
            "solution": str(solution) if success else ""
        })


# 保存实验结果
with open(
    "augmented_svp_all_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "instance", "n", "C", "success",
            "valid_vectors", "lll_time",
            "search_time", "solution"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\n全部实验完成！结果保存到 augmented_svp_all_results.csv")
