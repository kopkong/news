# 10 个典型机器学习训练示例

每个子目录都包含：

- `train.py`：可直接运行的训练脚本
- `train.ipynb`：可在 JupyterLab 中运行的 notebook
- `data.csv` 或 `texts.csv`：本地训练数据

运行方式示例：

```powershell
cd C:\Users\Admin\Documents\信息收集
.\.venv-ml\Scripts\python.exe .\ml_training_examples\01_linear_regression\train.py
```

示例列表：

1. `01_linear_regression`：线性回归，预测房价
2. `02_logistic_regression`：逻辑回归，二分类
3. `03_decision_tree`：决策树，多分类
4. `04_random_forest`：随机森林，表格分类
5. `05_svm`：支持向量机，分类
6. `06_knn`：K 近邻，分类
7. `07_naive_bayes_text`：朴素贝叶斯，文本分类
8. `08_kmeans`：K-Means，无监督聚类
9. `09_pca`：PCA，降维
10. `10_pytorch_mlp`：PyTorch 多层感知机，二分类
