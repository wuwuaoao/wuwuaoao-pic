import pandas as pd

df = pd.read_csv("paper_r_results.csv")

# 只保留成功找到解的记录
success = df[df["verified"] == True]

# 按 r 汇总
summary = success.groupby("r").agg(
    r_bit_length=("r_bit_length", "first"),
    successful_k=("k", lambda x: ", ".join(map(str, x))),
    lll_time=("lll_time", "median")
).reset_index()

print("========== r 参数实验汇总 ==========")
print(summary.to_string(index=False))

summary.to_csv("paper_r_summary.csv", index=False)
print("\n汇总结果已保存到 paper_r_summary.csv")