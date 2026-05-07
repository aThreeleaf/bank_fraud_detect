import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 定义函数，获取并处理数据
def get_data():
    # 获取数据
    data = pd.read_csv('../data/creditcard.csv')
    # 筛选特征列和标签列
    x = data.iloc[:, 1:-1]
    y = data.iloc[:, -1]
    # 切分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=20, stratify=y)
    # 标准化
    transfer = StandardScaler()
    x_train = transfer.fit_transform(x_train)
    x_test = transfer.transform(x_test)
    return x_train, x_test, y_train, y_test
