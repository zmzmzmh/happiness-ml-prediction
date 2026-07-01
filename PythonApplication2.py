import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

# 解决matplotlib中文方框乱码
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 读取数据集（桌面正确路径）
train_df = pd.read_csv(r"C:\Users\DPWX1\Desktop\happiness_ml_project\happiness_train_abbr.csv")
test_df = pd.read_csv(r"C:\Users\DPWX1\Desktop\happiness_ml_project\happiness_test_abbr.csv")

# 2. 数据探索
print("训练集形状：", train_df.shape)
print(train_df.head())
print("缺失值统计：")
print(train_df.isnull().sum())

# 删除时间、ID、纯文本无关列（解决日期字符串报错）
drop_cols = ['survey_time', 'id']
train_df = train_df.drop(columns=drop_cols, errors='ignore')

# 3. 数据预处理
# 填充数值缺失值
train_df = train_df.fillna(train_df.mean(numeric_only=True))
# 分离特征与标签（幸福感标签为happiness）
X = train_df.drop("happiness", axis=1)
y = train_df["happiness"]

# 把剩余所有文本分类特征转数字
for col in X.columns:
    if X[col].dtype == 'object':
        le_col = LabelEncoder()
        X[col] = le_col.fit_transform(X[col].astype(str))

# 标签编码
le = LabelEncoder()
y = le.fit_transform(y)

# 4. 划分训练集、测试集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. 训练3种传统机器学习模型
models = {
    "逻辑回归": LogisticRegression(max_iter=1000),
    "随机森林": RandomForestClassifier(n_estimators=100),
    "XGBoost": xgb.XGBClassifier()
}

# 6. 模型评估输出（zero_division消除精确率警告）
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n{name} 准确率：{acc:.4f}")
    print(classification_report(y_val, y_pred, zero_division=0))

# 绘制混淆矩阵（截图放进报告）
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_val)
cm = confusion_matrix(y_val, y_pred_rf)
plt.figure(figsize=(8,6))
plt.imshow(cm, cmap="Blues")
plt.title("随机森林混淆矩阵")
plt.xlabel("预测标签")
plt.ylabel("真实标签")
plt.show()