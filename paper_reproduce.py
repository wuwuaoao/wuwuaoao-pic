from fpylll import IntegerMatrix, LLL
n = 5

# 论文第12节给出的数据
a = [68, 43, 85, 53, 111]
M = 121

r = 15
c = 1111

s = [ai % r for ai in a]
p = [ai // r for ai in a]

m = M % r
p0 = M // r

# 本例正确的 k
k = 1

# 构造格基矩阵
B = []

# 前 n 行
for i in range(n):
    row = [0] * (n + 3)

    row[i] = 2
    row[n] = c * s[i]
    row[n + 1] = c * p[i]

    B.append(row)

# 最后一行
last_row = [1] * n
last_row.append(c * (k * r + m))
last_row.append(c * (p0 - k))
last_row.append(1)

B.append(last_row)

# 打印矩阵
print("格基矩阵 B：")
for row in B:
    print(row)

# 使用论文公布的解进行验证
x = [1, 0, 0, 1, 0]

# 计算 z = x1*b1 + ... + xn*bn - b(n+1)
z = [0] * (n + 3)

for i in range(n):
    for j in range(n + 3):
        z[j] += x[i] * B[i][j]

for j in range(n + 3):
    z[j] -= B[n][j]

print("\n目标格向量：")
print(z)

# 检查候选向量条件
valid = (
    z[n] == 0
    and z[n + 1] == 0
    and abs(z[n + 2]) == 1
    and all(v in (-1, 1) for v in z[:n])
)

print("\n是否满足论文候选条件：", valid)

# 解码
if valid:
    recovered_x = [
        abs(z[i] - z[n + 2]) // 2
        for i in range(n)
    ]

    print("解码结果：", recovered_x)

    # 回代原始子集和问题
    result = sum(a[i] * recovered_x[i] for i in range(n))

    print("原始子集和：", result)
    print("目标值：", M)
    print("是否验证成功：", result == M)

# 使用 LLL 约简格基
print("\n========== LLL 约简 ==========")

B_mat = IntegerMatrix.from_matrix(B)

LLL.reduction(B_mat)

print("LLL 约简后的格基：")

for i in range(B_mat.nrows):
    row = [B_mat[i, j] for j in range(B_mat.ncols)]
    print(row)

# 自动筛选 LLL 约简后的基向量
print("\n========== 自动筛选候选向量 ==========")

found = False

for i in range(B_mat.nrows):
    z = [B_mat[i, j] for j in range(B_mat.ncols)]

    # 检查论文中的候选条件
    valid = (
        z[n] == 0
        and z[n + 1] == 0
        and abs(z[n + 2]) == 1
        and all(v in (-1, 1) for v in z[:n])
    )

    if not valid:
        continue

    print("找到候选向量：", z)

    # 根据论文公式解码
    recovered_x = [
        abs(z[j] - z[n + 2]) // 2
        for j in range(n)
    ]

    print("解码结果：", recovered_x)

    # 检查是否为二进制向量
    if not all(v in (0, 1) for v in recovered_x):
        print("解码结果不是二进制向量，跳过")
        continue

    # 回代原始子集和问题
    result = sum(a[j] * recovered_x[j] for j in range(n))

    print("原始子集和：", result)
    print("目标值：", M)

    if result == M:
        print("验证成功！")
        found = True
        break
    else:
        print("验证失败")

if not found:
    print("没有在 LLL 约简基的各行中找到符合条件的解")