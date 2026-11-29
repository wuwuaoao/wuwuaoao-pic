
import pandas as pd
import matplotlib.pyplot as plt

# 读取统计结果
df = pd.read_csv("repeated_summary.csv", encoding="utf-8-sig")

# -----------------------------
# 图1：三种算法的 LLL 时间对比
# -----------------------------

selected = df[df["C"] == 4].copy()

# Kannan 有四种 h，先对 h 取中位数
kannan = selected[selected["algorithm"] == "Kannan"]

kannan_grouped = (
    kannan.groupby("instance")["median_lll_time"]
    .median()
)

# 其他两种算法各自只有一组 C=4 的数据
other = selected[selected["algorithm"] != "Kannan"]

labels = ["Direct_CVP", "Augmented_SVP", "Kannan"]
instances = ["A", "B"]

values = []

for instance in instances:
    row = []

    for algorithm in labels:
        if algorithm == "Kannan":
            value = kannan_grouped.loc[instance]
        else:
            value = other[
                (other["instance"] == instance)
                & (other["algorithm"] == algorithm)
            ]["median_lll_time"].iloc[0]

        row.append(value * 1000)  # 转换为毫秒

    values.append(row)

plot_data = pd.DataFrame(
    values,
    index=instances,
    columns=labels
)

ax = plot_data.plot(
    kind="bar",
    figsize=(9, 5),
    rot=0
)

ax.set_title("LLL Time Comparison")
ax.set_xlabel("Instance")
ax.set_ylabel("Median LLL Time (ms)")
ax.legend(title="Algorithm")
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("lll_comparison.png", dpi=300)
plt.close()


# -----------------------------
# 图2：Kannan 中 h 对 LLL 时间的影响
# -----------------------------

kannan_b = df[
    (df["algorithm"] == "Kannan")
    & (df["instance"] == "B")
    & (df["C"] == 4)
].copy()

kannan_b = kannan_b.sort_values("h")

plt.figure(figsize=(8, 5))

plt.plot(
    kannan_b["h"],
    kannan_b["median_lll_time"] * 1000,
    marker="o"
)

plt.title("Effect of h on Kannan LLL Time")
plt.xlabel("Embedding Parameter h")
plt.ylabel("Median LLL Time (ms)")
plt.xticks([1, 2, 4, 8])
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("kannan_h_comparison.png", dpi=300)
plt.close()

print("绘图完成！")
print("生成文件：")
print("lll_comparison.png")
print("kannan_h_comparison.png")
