
import csv
import statistics
from pathlib import Path
from collections import defaultdict

# 三种算法对应的数据目录
DATASETS = {
    "Direct_CVP": Path("repeated_data/direct"),
    "Augmented_SVP": Path("repeated_data/svp"),
    "Kannan": Path("repeated_data/kannan"),
}

groups = defaultdict(list)

# 读取所有重复实验数据
for algorithm, folder in DATASETS.items():
    files = sorted(folder.glob("run_*.csv"))

    if len(files) != 10:
        raise ValueError(
            f"{algorithm} 应有 10 个 CSV，实际找到 {len(files)} 个"
        )

    for file in files:
        with file.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:
                # 不同算法的分组参数不同
                if algorithm == "Kannan":
                    key = (
                        algorithm,
                        row["instance"],
                        row["C"],
                        row["h"],
                    )
                else:
                    key = (
                        algorithm,
                        row["instance"],
                        row["C"],
                    )

                groups[key].append(row)


# 计算每组实验的统计结果
results = []

for key, rows in sorted(groups.items()):
    lll_times = [float(row["lll_time"]) for row in rows]
    search_times = [float(row["search_time"]) for row in rows]

    success_count = sum(
        row["success"].strip().lower() == "true"
        for row in rows
    )

    result = {
        "algorithm": key[0],
        "instance": key[1],
        "C": key[2],
        "h": key[3] if key[0] == "Kannan" else "",
        "repetitions": len(rows),
        "success_count": success_count,
        "success_rate": success_count / len(rows),
        "median_lll_time": statistics.median(lll_times),
        "median_search_time": statistics.median(search_times),
    }

    results.append(result)


# 保存统计结果
output_file = "repeated_summary.csv"

fieldnames = [
    "algorithm",
    "instance",
    "C",
    "h",
    "repetitions",
    "success_count",
    "success_rate",
    "median_lll_time",
    "median_search_time",
]

with open(output_file, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


print(f"统计完成，共生成 {len(results)} 组结果")
print(f"结果保存至：{output_file}")

for result in results:
    print(
        f'{result["algorithm"]:15} '
        f'{result["instance"]} '
        f'C={result["C"]:>2} '
        f'h={str(result["h"]):>2} '
        f'成功率={result["success_rate"]:.0%} '
        f'LLL中位数={result["median_lll_time"]:.6f}s '
        f'搜索中位数={result["median_search_time"]:.6f}s'
    )
