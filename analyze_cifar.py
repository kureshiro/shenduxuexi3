import csv
from pathlib import Path

# 指定刚才成功运行的目录
out = Path("results/cifar10_5k_v4")

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# 初始化 10x10 混淆矩阵
cm = [[0] * 10 for _ in range(10)]

# 读取 predictions.csv 并填充矩阵
with open(out / "predictions.csv", "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for row in reader:
        true_idx = int(row["true"])
        pred_idx = int(row["predicted"])
        cm[true_idx][pred_idx] += 1

# 保存带类别名的混淆矩阵 CSV (可以直接交上去)
with open(out / "confusion_matrix_named.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["True \\ Pred"] + classes)
    for i, row in enumerate(cm):
        writer.writerow([classes[i]] + row)

# 打印控制台输出
print("\t" + "\t".join(classes))
for i, row in enumerate(cm):
    print(f"{classes[i]}\t" + "\t".join(str(x) for x in row))

# 计算准确率
total = sum(sum(row) for row in cm)
correct = sum(cm[i][i] for i in range(10))
print(f"\n=== 测试集准确率 ===\n{correct/total:.2%}")

# 统计最严重的错分对
pairs = []
for i, true_name in enumerate(classes):
    row_total = sum(cm[i])
    for j, pred_name in enumerate(classes):
        if i != j:
            n = cm[i][j]
            if row_total > 0:
                pairs.append((n, true_name, pred_name, n / row_total))

pairs.sort(key=lambda x: x[0], reverse=True)
print("\n=== Top 5 易混淆类别对 ===")
for n, t, p, ratio in pairs[:5]:
    print(f"{t} 被错认为 {p}: {n} 例，占该类真实样本的 {ratio:.2%}")