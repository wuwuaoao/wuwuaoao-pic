
import time
import csv
from fpylll import IntegerMatrix, LLL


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


def build_matrix(a, M, C, h):
    n = len(a)

    # 构造 R
    R = []

    for i in range(n):
        row = [0] * (n + 1)
        row[i] = 2
        row[n] = C * a[i]
        R.append(row)

    # 构造目标向量 u
    u = [1] * n + [C * M]

    # 构造 Kannan 嵌入矩阵 E
    E = []

    for row in R:
        E.append(row + [0])

    E.append(u + [h])

    # 转换为整数矩阵并执行 LLL
    B = IntegerMatrix.from_matrix(E)
    LLL.reduction(B)

    return B


def find_solution(B, a, M, h):
    n = len(a)

    solution = None
    valid_vectors = []

    for i in range(B.nrows):
        v = [B[i, j] for j in range(B.ncols)]

        # 统一最后一项为 -h
        if v[-1] == h:
            v = [-value for value in v]

        if v[-1] != -h:
            continue

        # 检查子集和约束坐标
        if v[n] != 0:
            continue

        # 检查前 n 个坐标是否都是 ±1
        if not all(value in (-1, 1) for value in v[:n]):
            continue

        # 恢复二进制解
        x = [(value + 1) // 2 for value in v[:n]]

        # 验证原始子集和
        if sum(a[j] * x[j] for j in range(n)) == M:
            valid_vectors.append(v)

            if solution is None:
                solution = x

    return solution, len(valid_vectors)


# 实验参数
C_values = [1, 4, 16]
h_values = [1, 2, 4, 8]

results = []

for instance in instances:
    name = instance["name"]
    a = instance["a"]
    M = instance["M"]
    n = len(a)

    for C in C_values:
        for h in h_values:

            print("\n" + "=" * 40)
            print(f"实例：{name}，C = {C}, h = {h}")

            # 构造矩阵并执行 LLL
            start = time.perf_counter()

            B = build_matrix(a, M, C, h)

            lll_time = time.perf_counter() - start

            # 搜索候选向量并验证
            start = time.perf_counter()

            solution, valid_count = find_solution(
                B, a, M, h
            )

            search_time = time.perf_counter() - start

            success = solution is not None

            # 输出结果
            if success:
                print("找到有效解：", solution)
                print("有效短向量数量：", valid_count)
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
                "h": h,
                "success": success,
                "valid_vectors": valid_count,
                "lll_time": lll_time,
                "search_time": search_time,
                "solution": str(solution) if success else ""
            })


# 保存实验结果
with open(
    "kannan_all_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "instance", "n", "C", "h",
            "success", "valid_vectors",
            "lll_time", "search_time", "solution"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("\n全部实验完成！结果保存到 kannan_all_results.csv")
