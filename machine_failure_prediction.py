# -*- coding: utf-8 -*-
# 作品：預測性維護，使用 Kaggle 的 Microsoft Azure Predictive Maintenance 資料集
# 問題 1（主要）：這台機器還有幾小時會故障？（數字，上限 30 天）
# 問題 2（輔助）：這台機器未來 24 小時內會不會故障？（是非題）
#
# 使用方式：把 5 個 CSV 檔放在本程式旁邊的 azure_pdm 資料夾，直接由上往下執行。

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.naive_bayes import GaussianNB

# 設定：False 會略過較慢的模型（迴歸樹、隨機森林、KNN），True 則全部執行（約數分鐘）
RUN_SLOW = False

# 路徑：以程式所在位置為基準，換電腦也能執行（互動模式找不到 __file__ 時改用目前資料夾）
try:
    base = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base = os.getcwd()
folder = os.path.join(base, 'azure_pdm') + os.sep


# ===== 步驟 1：載入資料 =====
# 讀入 5 個表：感測器、錯誤、故障、維護、機器資料
# parse_dates：把時間欄位轉成日期格式，之後才能計算時間差
telemetry = pd.read_csv(folder + 'PdM_telemetry.csv', parse_dates=['datetime'])
errors = pd.read_csv(folder + 'PdM_errors.csv', parse_dates=['datetime'])
failures = pd.read_csv(folder + 'PdM_failures.csv', parse_dates=['datetime'])
maint = pd.read_csv(folder + 'PdM_maint.csv', parse_dates=['datetime'])
machines = pd.read_csv(folder + 'PdM_machines.csv')

# 檢查：每個表的筆數是否正確
for name, df in [('telemetry', telemetry), ('errors', errors), ('failures', failures),
                 ('maint', maint), ('machines', machines)]:
    print(name, df.shape)


# ===== 步驟 2：找出每一小時「下一次故障」的時間，做出 24 小時標籤 =====
# 同一台機器同一時間有多個零件故障，只算一次故障事件
events = failures.drop_duplicates(['machineID', 'datetime'])[['machineID', 'datetime']]
events = events.rename(columns={'datetime': 'fail_time'}).sort_values('fail_time')

# merge_asof 需要依時間排序；direction='forward' 表示往後找最近的一次故障（同一台機器）
data = telemetry.sort_values('datetime')
data = pd.merge_asof(data, events, left_on='datetime', right_on='fail_time',
                     by='machineID', direction='forward')

# 距離下次故障還有幾小時
data['hours_to_fail'] = (data['fail_time'] - data['datetime']).dt.total_seconds() / 3600

# 是非題標籤：24 小時內會故障 = 1，否則 = 0
data['label'] = (data['hours_to_fail'] <= 24).astype(int)

# 檢查：故障的比例很低（約 2%），所以不能只看準確率
print(data['label'].value_counts())
print('share of failures:', round(data['label'].mean(), 4))


# ===== 步驟 3：主要目標 = 距離下次故障的小時數 =====
# 上限 30 天（720 小時）：太遠的未來無法從感測器看出來；之後沒有故障的列也填 720
data['target_hours'] = data['hours_to_fail'].fillna(720).clip(upper=720)

# 檢查：約一半的列落在上限
print(data['target_hours'].describe())
print('share of rows at the cap:', round((data['target_hours'] >= 720).mean(), 2))


# ===== 步驟 4：製作線索（特徵） =====
# 4a 線索 1：過去 24 小時的感測器平均值（感測器通常在故障前一天才開始異常）
# 先依機器與時間排序，滾動平均才不會混到別台機器
data = data.sort_values(['machineID', 'datetime']).reset_index(drop=True)

# 只看過去、不看未來，避免作弊（資料洩漏）
for col in ['volt', 'rotate', 'pressure', 'vibration']:
    data[col + '_24h'] = data.groupby('machineID')[col].transform(
        lambda s: s.rolling(24, min_periods=1).mean())

# 4b 線索 2：過去 24 小時內各種錯誤（error1 到 error5）發生的次數
err_cols = ['error1', 'error2', 'error3', 'error4', 'error5']

# 把錯誤紀錄整理成「每台機器每小時各種錯誤的次數」，合併到主表，沒有錯誤的小時補 0
err = pd.crosstab([errors['machineID'], errors['datetime']], errors['errorID']).reset_index()
data = data.merge(err, on=['machineID', 'datetime'], how='left')
data[err_cols] = data[err_cols].fillna(0)

# 檢查：所有錯誤紀錄都有對應到主表（檔案共 3919 筆）
print('errors matched to the table:', int(data[err_cols].sum().sum()), '(file has 3919)')

# 加總過去 24 小時的次數，再刪掉單小時欄位，只留 24 小時版本
for c in err_cols:
    data[c + '_24h'] = data.groupby('machineID')[c].transform(
        lambda s: s.rolling(24, min_periods=1).sum())
data = data.drop(columns=err_cols)

# 4c 線索 3：每個零件距離上次更換已經過幾小時（零件用越久，風險可能越高）
data = data.sort_values('datetime')   # merge_asof 需要依時間排序

for comp in ['comp1', 'comp2', 'comp3', 'comp4']:
    m = maint[maint['comp'] == comp][['machineID', 'datetime']]
    m = m.rename(columns={'datetime': 'last_repl'}).sort_values('last_repl')
    # direction='backward'：往前找最近一次更換
    data = pd.merge_asof(data, m, left_on='datetime', right_on='last_repl',
                         by='machineID', direction='backward')
    data['since_' + comp] = (data['datetime'] - data['last_repl']).dt.total_seconds() / 3600
    data = data.drop(columns='last_repl')

data = data.sort_values(['machineID', 'datetime']).reset_index(drop=True)

# 檢查：每一列都找得到上次更換時間（不應有缺值）
print('missing values:')
print(data[['since_comp1', 'since_comp2', 'since_comp3', 'since_comp4']].isna().sum())

# 4d 線索 4：機器型號與年齡
# 型號是文字，用 LabelEncoder 轉成數字，模型才讀得懂
data = data.merge(machines, on='machineID', how='left')
data['model'] = LabelEncoder().fit_transform(data['model'])

# 最終使用的 15 個線索
features = ['volt_24h', 'rotate_24h', 'pressure_24h', 'vibration_24h',
            'error1_24h', 'error2_24h', 'error3_24h', 'error4_24h', 'error5_24h',
            'since_comp1', 'since_comp2', 'since_comp3', 'since_comp4',
            'model', 'age']

print('number of clues:', len(features))
print('missing values:', data[features].isna().sum().sum())
print(data.shape)


# ===== 步驟 5：依時間切分訓練與測試資料 =====
# 1 到 8 月訓練、9 到 12 月測試：模擬「用過去預測未來」，所以不能隨機切分
train = data[data['datetime'] < '2015-09-01']
test = data[data['datetime'] >= '2015-09-01']

X_train, X_test = train[features], test[features]
y_train, y_test = train['target_hours'], test['target_hours']   # 主要目標（小時數）
c_train, c_test = train['label'], test['label']                 # 24 小時內是否故障（是非題）

print('train:', X_train.shape, ' test:', X_test.shape)
print('share of "fails within 24h": train', round(c_train.mean(), 4), ' test', round(c_test.mean(), 4))


# ===== 步驟 6：基準線 =====
# 最簡單的猜法，之後所有模型都必須比它好才有意義
med = y_train.median()
avg = y_train.mean()
print('guess the median (', round(med), 'h ): average error',
      round(mean_absolute_error(y_test, [med] * len(y_test)), 1), 'hours')
print('guess the average (', round(avg), 'h ): average error',
      round(mean_absolute_error(y_test, [avg] * len(y_test)), 1), 'hours')
# 永遠猜「不會故障」：準確率很高，但抓不到任何故障（召回率 = 0）
print('always say "no failure": accuracy', round(1 - c_test.mean(), 4),
      ', recall 0 (misses every failure)')


# ===== 步驟 7：特徵選擇 =====
# 檢查有沒有完全不變的線索（沒有變化就沒有用）；threshold=0 只刪除變異數為 0 的欄位
print(X_train.std().round(2))

vt = VarianceThreshold(threshold=0)
vt.fit(X_train)
print('kept', vt.get_support().sum(), 'of', len(features), 'clues')


# ===== 步驟 8：預測「還有幾小時會故障」（迴歸，較慢，由 RUN_SLOW 控制） =====
if RUN_SLOW:
    # 8a 迴歸樹，比較不同深度：太深會過擬合（訓練誤差很小，測試誤差變大）
    # 誤差用平均絕對誤差（MAE），單位是小時
    for depth in [3, 5, 8, 12]:
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50, random_state=0)
        tree.fit(X_train, y_train)
        err_train = mean_absolute_error(y_train, tree.predict(X_train))
        err_test = mean_absolute_error(y_test, tree.predict(X_test))
        print('depth', depth, ': error on train', round(err_train, 1),
              'h, error on test', round(err_test, 1), 'h')

    # 8b 依「距離故障的遠近」分組看誤差：整體平均會掩蓋重點（猜中位數整體看起來不錯，但故障前一天完全沒警告）
    tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=0)
    tree.fit(X_train, y_train)
    pred = tree.predict(X_test)

    groups = {
        'within 24 h of a failure': y_test <= 24,
        '1 to 30 days before a failure': (y_test > 24) & (y_test < 720),
        'more than 30 days away (cap)': y_test >= 720,
    }
    for name, mask in groups.items():
        e_tree = mean_absolute_error(y_test[mask], pred[mask])
        e_med = mean_absolute_error(y_test[mask], [med] * mask.sum())
        print(name, '| rows', mask.sum(), '| tree', round(e_tree, 1),
              'h | median guess', round(e_med, 1), 'h')

    # 8c 隨機森林迴歸（多棵樹投票）：確認問題出在線索不足，而不是模型不夠強
    def report(name, pred):
        print(name, '| overall error', round(mean_absolute_error(y_test, pred), 1), 'h')
        for g, mask in groups.items():
            print('    ', g, ':', round(mean_absolute_error(y_test[mask], pred[mask]), 1), 'h')

    rf = RandomForestRegressor(n_estimators=50, max_depth=10, min_samples_leaf=50,
                               n_jobs=-1, random_state=0)
    rf.fit(X_train, y_train)

    report('tree depth 8', pred)
    report('random forest', rf.predict(X_test))


# ===== 步驟 9：預測「24 小時內會不會故障」（是非題） =====
# 評分不用準確率，改用：
#   召回率 (recall)：真正的故障抓到幾成；精確率 (precision)：預測會故障時有幾成是真的
#   混淆矩陣：[[正確判斷正常, 誤報], [漏報, 抓到故障]]

# 9a 決策樹分類：比較 gini 與 entropy 兩種切分標準（課堂內容）
for crit in ['gini', 'entropy']:
    clf = DecisionTreeClassifier(criterion=crit, max_depth=10, min_samples_leaf=20, random_state=0)
    clf.fit(X_train, c_train)
    p = clf.predict(X_test)
    print(crit, '| recall', round(recall_score(c_test, p), 3),
          '| precision', round(precision_score(c_test, p), 3))
    print(confusion_matrix(c_test, p))

# 9b 邏輯迴歸：各線索單位不同，要先標準化；用來和決策樹比較
def report_cls(name, p):
    print(name, '| recall', round(recall_score(c_test, p), 3),
          '| precision', round(precision_score(c_test, p), 3))
    print(confusion_matrix(c_test, p))

scaler = StandardScaler().fit(X_train)
logr = LogisticRegression(max_iter=1000)
logr.fit(scaler.transform(X_train), c_train)
report_cls('logistic regression', logr.predict(scaler.transform(X_test)))

if RUN_SLOW:
    # 隨機森林分類：多棵樹投票，通常比單一棵樹更少誤報
    rfc = RandomForestClassifier(n_estimators=50, max_depth=12, min_samples_leaf=20,
                                 n_jobs=-1, random_state=0)
    rfc.fit(X_train, c_train)
    report_cls('random forest', rfc.predict(X_test))

    # 9c KNN：要和全部訓練資料算距離，資料太大會很慢，所以只用樣本
    # （訓練取 60000 筆，測試每 5 筆取 1 筆；比較召回率與精確率，不比筆數）
    tr = X_train.sample(60000, random_state=0)
    y_tr = c_train.loc[tr.index]
    te = X_test.iloc[::5]
    y_te = c_test.iloc[::5]

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(scaler.transform(tr), y_tr)
    p = knn.predict(scaler.transform(te))

    print('KNN (sample) | recall', round(recall_score(y_te, p), 3),
          '| precision', round(precision_score(y_te, p), 3))
    print(confusion_matrix(y_te, p))

# 9b-2 單純貝氏 (Naive Bayes，課堂 12/9 新內容)：假設「已知類別時，各線索彼此獨立」（條件獨立）
# GaussianNB 假設每個線索在每一類裡呈鐘形分佈，適合感測器這種連續數字；速度很快，不需要標準化
# 注意：故障很少見，預設的先驗機率會偏向「正常」，所以要看召回率與精確率，不能只看準確率
nb = GaussianNB()
nb.fit(X_train, c_train)
report_cls('naive bayes (GaussianNB)', nb.predict(X_test))

# 9c 檢查：錯誤紀錄 vs 感測器，哪一組線索比較能預警？
# Check: which group of clues warns better, errors or sensors?
error_cols  = ['error1_24h', 'error2_24h', 'error3_24h', 'error4_24h', 'error5_24h']
sensor_cols = ['volt_24h', 'rotate_24h', 'pressure_24h', 'vibration_24h']

for name, cols in [('errors only', error_cols), ('sensors only', sensor_cols),
                   ('errors + sensors', error_cols + sensor_cols)]:
    clf = DecisionTreeClassifier(criterion='gini', max_depth=10,
                                 min_samples_leaf=20, random_state=0)
    clf.fit(X_train[cols], c_train)
    report_cls(name, clf.predict(X_test[cols]))


# ===== 步驟 10：檢查決策樹深度 =====
# 比較訓練與測試的召回率：太淺會學不到規則，太深可能過擬合
for depth in [2, 4, 6, 8, 10, 14, 20]:
    clf = DecisionTreeClassifier(criterion='gini', max_depth=depth, min_samples_leaf=20, random_state=0)
    clf.fit(X_train, c_train)
    p_tr = clf.predict(X_train)
    p_te = clf.predict(X_test)
    print('depth', depth,
          '| train recall', round(recall_score(c_train, p_tr), 3),
          '| test recall', round(recall_score(c_test, p_te), 3),
          '| test precision', round(precision_score(c_test, p_te), 3))


# ===== 步驟 11：圖表（圖片同時存成 PNG，放進簡報用） =====
# 最終選用深度 10 的決策樹（召回率與精確率都高）
best = DecisionTreeClassifier(criterion='gini', max_depth=10, min_samples_leaf=20, random_state=0)
best.fit(X_train, c_train)

# 11a 特徵重要性：哪些線索對判斷最有幫助
imp = pd.Series(best.feature_importances_, index=features).sort_values()
imp.plot(kind='barh', figsize=(7, 5), title='Which clues matter most (Gini tree)')
plt.tight_layout()
plt.savefig(os.path.join(base, 'feature_importance.png'), dpi=150)
plt.show()

# 只畫決策樹最上面兩層：可以直接讀出規則，圖也不會太擠
plt.figure(figsize=(14, 6))
plot_tree(best, max_depth=2, feature_names=features,
          class_names=['no', 'fails in 24h'], filled=True, fontsize=11)
plt.savefig(os.path.join(base, 'tree_top.png'), dpi=150)
plt.show()

# 11b t-SNE：把 15 個線索壓成 2D 圖，看「故障前的小時」是否和正常的小時分開
# t-SNE 很慢，所以只畫樣本：1500 筆故障前 + 3500 筆正常（只為了讓圖看得清楚，模型仍使用全部資料）
pos = X_test[c_test == 1].sample(1500, random_state=0)
neg = X_test[c_test == 0].sample(3500, random_state=0)
sample = pd.concat([pos, neg])
lab = np.array([1] * len(pos) + [0] * len(neg))

emb = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(scaler.transform(sample))

plt.figure(figsize=(8, 6))
plt.scatter(emb[lab == 0, 0], emb[lab == 0, 1], s=6, c='lightgray', label='healthy')
plt.scatter(emb[lab == 1, 0], emb[lab == 1, 1], s=6, c='crimson', label='fails within 24h')
plt.legend()
plt.title('t-SNE of 5,000 machine-hours')
plt.savefig(os.path.join(base, 'tsne.png'), dpi=150)
plt.show()

# 步驟 12a：把每次零件更換分成「計畫性更換」與「故障後更換」
fail_keys = failures.rename(columns={'failure': 'comp'})[['machineID', 'datetime', 'comp']]
fail_keys = fail_keys.drop_duplicates().assign(after_breakdown=1)

m2 = maint.merge(fail_keys, on=['machineID', 'datetime', 'comp'], how='left')
m2['after_breakdown'] = m2['after_breakdown'].fillna(0).astype(int)

print(m2['after_breakdown'].value_counts())

# 步驟 12b：每台機器 2015 年的「計畫性更換次數」與「故障次數」，看兩者的關係
m2015 = m2[m2['datetime'] >= '2015-01-01']
planned = m2015[m2015['after_breakdown'] == 0].groupby('machineID').size().rename('planned')
n_fail = failures.drop_duplicates(['machineID', 'datetime']).groupby('machineID').size().rename('failures')

per = machines.set_index('machineID').join(planned).join(n_fail).fillna(0)

print(per[['planned', 'failures', 'age']].corr().round(2))

# 依計畫性更換次數分成 少／中／多 三組，比較平均故障次數與平均年齡
per['planned_group'] = pd.qcut(per['planned'].rank(method='first'), 3, labels=['few', 'middle', 'many'])
print(per.groupby('planned_group', observed=True)[['planned', 'failures', 'age']].mean().round(2))

# 步驟 12c：控制年齡，只比較「年齡相近」的機器
per['age_group'] = np.where(per['age'] <= per['age'].median(), 'younger', 'older')

for g, d in per.groupby('age_group'):
    d = d.copy()
    d['planned_group'] = pd.qcut(d['planned'].rank(method='first'), 2, labels=['fewer planned', 'more planned'])
    print(g, '| machines:', len(d), '| correlation planned vs failures:', round(d['planned'].corr(d['failures']), 2))
    print(d.groupby('planned_group', observed=True)[['planned', 'failures', 'age']].mean().round(2))