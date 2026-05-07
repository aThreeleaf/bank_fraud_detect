from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from utils.common import get_data
from xgboost import XGBClassifier


# 定义函数，用于模型训练、预测、评估
def train_predict(x_train, x_test, y_train, y_test):
    # 创建XGBoost模型对象
    estimator = XGBClassifier(scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1]))
    # 模型训练
    estimator.fit(x_train, y_train)
    # 模型预测
    y_pre = estimator.predict(x_test)
    print(f'预测值为:{y_pre}')
    # 模型评估
    print(f'准确率:{accuracy_score(y_test, y_pre)}')
    print(f'精确率:{precision_score(y_test, y_pre)}')
    print(f'召回率:{recall_score(y_test, y_pre)}')
    print(f'F1值:{f1_score(y_test, y_pre)}')
    y_prob = estimator.predict_proba(x_test)[:, 1]
    print(f'AUC:{roc_auc_score(y_test, y_prob)}')


if __name__ == '__main__':
    # 获取数据
    x_train, x_test, y_train, y_test = get_data()
    # 模型训练、预测、评估
    train_predict(x_train, x_test, y_train, y_test)
