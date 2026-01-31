# 导入核心库
import pandas as pd
import numpy as np
import scipy as sc
import scipy.sparse as sp
from sklearn.utils import check_random_state 
import pylab 
import sys
import time
import utils
from utils import *
import os

from joblib import dump, load  # 数据加载/保存工具

# ===================== 1. 加载基础数据 =====================
t0tv_mx_save = load(utils.tmp_data_path + 't0tv_mx.joblib_dat')
click_values = t0tv_mx_save['click']  # 点击标签
day_values = t0tv_mx_save['day']      # 日期标签
site_id_values= t0tv_mx_save['site_id']  # 站点ID
print("t0tv_mx loaded")

# ===================== 2. 配置测试日期 =====================
day_test = 30
if utils.tvh == 'Y':
    day_test = 31  # 线上模式：31天为测试集

# ===================== 3. 加载各模型预测结果 =====================
# 1. 随机森林预测结果
rf_pred = load(utils.tmp_data_path + 'rf_pred_v.joblib_dat')
print("RF prediction loaded with shape", rf_pred.shape)

# 2. XGBoost预测结果
xgb_pred = load(utils.tmp_data_path + 'xgb_pred_v.joblib_dat')
print("xgb prediction loaded with shape", xgb_pred.shape)

# 3. VW模型预测结果（多轮平均）
ctr = 0
vw_pred = 0
for i in [1, 2, 3, 4]:
    # 加载VW预测结果并转换为概率（sigmoid）
    vw_pred += 1 / (1+ np.exp(-pd.read_csv(open(utils.tmp_data_path + 'vwV12__r%d_test.txt_pred.txt'%i, 'r'), header=None).ix[:,0].values))
    ctr += 1
vw_pred /= ctr  # 平均
print("VW prediction loaded with shape", vw_pred.shape)

# 4. FM模型预测结果（多轮平均）
ctr = 0
fm_pred = 0
for i in [51, 52, 53, 54]:
    # 加载FM预测结果
    fm_pred += pd.read_csv(open(utils.tmp_data_path + 'fm__r%d_v.txt.out'%i, 'r'), header=None).ix[:,0].values
    ctr += 1
fm_pred /= ctr  # 平均
print("FM prediction loaded with shape", fm_pred.shape)

# ===================== 4. 模型融合（加权平均） =====================
# 融合权重（根据各模型效果调优）
blending_w = {'rf': .075, 'xgb': .175, 'vw': .225, 'fm': .525}

total_w = 0
pred = 0

# 加权求和
pred += rf_pred * blending_w['rf']
total_w += blending_w['rf']
pred += xgb_pred * blending_w['xgb']
total_w += blending_w['xgb']
pred += vw_pred * blending_w['vw']
total_w += blending_w['vw']
pred += fm_pred * blending_w['fm']
total_w += blending_w['fm']

# 归一化权重
pred /= total_w

# ===================== 5. 生成提交文件/验证结果 =====================
if utils.tvh == 'Y':
    # 线上模式：生成提交文件
    predh_raw_avg = pred  # 融合后预测值
    # 筛选特定站点ID（17d1b03f）并调整预测值（校准）
    site_ids_h = site_id_values[day_values == 31] 
    tmp_f1 = site_ids_h == '17d1b03f'
    predh_raw_avg[tmp_f1] *= .13 / predh_raw_avg[tmp_f1].mean()
    # 整体校准（目标均值0.161）
    predh_raw_avg *= .161 / predh_raw_avg.mean()

    # 加载提交模板
    sub0 = pd.read_csv(open(utils.raw_data_path + 'sampleSubmission', 'r'))
    # 格式化预测值（保留4位小数）
    pred_h_str = ["%.4f" % x for x in predh_raw_avg]
    sub0['click'] = pred_h_str  # 替换预测值
    # 保存提交文件（压缩格式）
    fn_sub = utils.tmp_data_path + 'sub_sample' + str(utils.sample_pct) + '.csv.gz'
    import gzip
    sub0.to_csv(gzip.open(fn_sub, 'w'), index=False)
    print("=" * 80)
    print("Training complted and submission file " + fn_sub + " created.")
    print("=" * 80)
else:
    # 验证模式：计算融合结果的logloss
    print("Training completed!")
    print("=" * 80)
    print("logloss of blended prediction:", logloss(pred, click_values[day_values==day_test]))
    print("=" * 80)