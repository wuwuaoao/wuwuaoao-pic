# 子集和问题与格方法实验

## 1. 项目简介

本项目围绕子集和问题（Subset Sum Problem）展开，使用格（Lattice）方法研究一维和多维子集和问题的求解。

主要使用 LLL 格基约化算法，将子集和问题转化为格上的近似最近向量问题（CVP）或短向量问题（SVP），并通过解码和原方程回代验证结果。

项目主要包括：

- 一维子集和问题的三种格构造及对比实验。
- 多维子集和问题的格构造与求解。
- LLL、Babai 最近平面算法和 Kannan Embedding 的实验。
- 不同参数下的重复实验、运行时间统计和结果分析。
- Kolesnikov 论文相关格构造的复现与参数测试。

## 2. 环境与依赖

实验环境：

- 操作系统：Ubuntu（WSL2）
- Python：3.12
- SageMath：非必要，本项目主要使用 Python 实现。

依赖库及版本：

| 依赖 | 版本 |
|---|---|
| fpylll | 0.6.4 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |

安装依赖：

```bash
pip install -r requirements.txt
```

## 3. 项目结构

```text
Lattices/
├── subset_sum.py
├── t3.py
├── t3_svp.py
├── t3_kannan.py
├── multidim_subset_sum.py
├── multidim_subset_sum_large.py
├── paper_reproduce.py
├── paper_verify.py
├── paper_solver.py
├── paper_k_search.py
├── paper_r_search.py
├── paper_r_summary.py
├── paper_c_search.py
├── analyze_repeated.py
├── plot_results.py
├── repeated_data/
├── *.csv
├── *.png
├── requirements.txt
└── README.md
```

其中：

- `t3.py`：一维子集和 Direct CVP 构造。
- `t3_svp.py`：一维子集和 Augmented SVP 构造。
- `t3_kannan.py`：一维子集和 Kannan Embedding 构造。
- `multidim_subset_sum.py`：多维子集和实验。
- `multidim_subset_sum_large.py`：较大规模多维实例实验。
- `paper_*.py`：论文相关构造复现与参数测试。
- `analyze_repeated.py`：重复实验数据统计。
- `plot_results.py`：实验结果绘图。
- `repeated_data/`：重复实验的原始数据。
- CSV 文件：实验结果和参数统计。
- PNG 文件：实验对比图。

## 4. 一维子集和问题

一维子集和问题可以表示为：

\[
\sum_{i=1}^{n}a_ix_i=M,\qquad x_i\in\{0,1\}
\]

其中，\(a_i\) 为给定整数，\(M\) 为目标值，需要恢复二进制向量 \(x\)。

本项目对同一个实例使用三种格构造进行实验。

### 4.1 Direct CVP

构造格基：

\[
R=[2I_n\mid Ca]
\]

目标向量：

\[
u=(1,\ldots,1,CM)
\]

通过 LLL 约化格基，再使用 Babai 最近平面算法近似求解 CVP。

### 4.2 Augmented SVP

在 Direct CVP 构造的基础上，将目标向量加入格基矩阵：

\[
S=
\begin{pmatrix}
R\\
u
\end{pmatrix}
\]

通过 LLL 约化寻找较短向量，并尝试从中恢复原始二进制解。

### 4.3 Kannan Embedding

构造嵌入矩阵：

\[
E_h=
\begin{pmatrix}
R&0\\
u&h
\end{pmatrix}
\]

其中 \(h\) 为嵌入参数。通过改变 \(h\) 的取值，观察 LLL 输出及解码结果的变化。

## 5. 多维子集和问题

多维子集和问题表示为：

\[
Ax=t,\qquad x\in\{0,1\}^{n}
\]

其中：

- \(A\in\mathbb Z^{d\times n}\) 为输入矩阵。
- \(x\) 为待恢复的二进制向量。
- \(t\in\mathbb Z^d\) 为目标向量。

构造格基：

\[
R_A=[2I_n\mid CA^T]
\]

目标向量：

\[
u_A=(\mathbf 1_n^T,Ct^T)
\]

对于整数向量 \(z\)，有：

\[
z^TR_A-u_A=
(2z^T-\mathbf 1_n^T,\ C(Az-t)^T)
\]

因此：

\[
\|z^TR_A-u_A\|^2
=
\|2z-\mathbf 1_n\|^2+
C^2\|Az-t\|^2
\]

当 \(z\) 为二进制向量且满足 \(Az=t\) 时，第二项为零，第一项达到 \(n\)。

实验中使用 Direct CVP 和 Kannan Embedding 两种方式进行求解，并通过不同维度的实例测试方法的表现。

## 6. 实验内容

### 6.1 一维实验

- 使用同一实例比较三种格构造。
- 对不同参数进行测试。
- 对每种构造进行重复运行。
- 统计求解成功情况和运行时间。
- 绘制实验对比图。

### 6.2 论文复现

围绕 Kolesnikov 的 *Multidimensional Subset Sum Problem* 进行相关构造复现和参数测试，记录不同参数下的求解结果。

### 6.3 多维实验

测试不同规模的多维实例，包括：

- \(n=8,d=3\)
- \(n=12,d=4\)
- \(n=20,d=5\)

对不同嵌入参数 \(h\) 和缩放参数 \(C\) 进行测试，并记录成功次数和运行时间。

### 6.4 结果验证

所有恢复出的候选解均需要进行二进制约束检查，并代回原始子集和方程验证。

不能仅凭 LLL 输出较短向量就认定求解成功。

## 7. 实验结果与注意事项

实验结果保存在项目中的 CSV 文件和 `repeated_data/` 目录中，图表保存在 PNG 文件中。

当前多维 \(n=8,d=3\) 实例中：

- Direct CVP：10/10 次成功。
- Kannan Embedding 的 \(h\) 参数测试：70/70 次成功。
- Kannan Embedding 的 \(C\) 参数测试：70/70 次成功。

当前多维 \(n=20,d=5\) 实例中：

- Direct CVP：10/10 次成功。
- Kannan Embedding 的 \(h\) 参数测试：70/70 次成功。
- Kannan Embedding 的 \(C\) 参数测试：70/70 次成功。

以上为固定实例上的重复运行结果，不代表对所有随机实例都能达到相同成功率。

LLL 是格基约化算法，Babai 算法是近似最近平面算法，均不保证对任意实例得到精确的 SVP 或 CVP 解。因此，实验中应同时记录失败情况、参数变化和验证结果。

## 8. 参考资料

Kolesnikov, A. *Multidimensional Subset Sum Problem*. Rochester Institute of Technology, Master's Thesis, 1997.
