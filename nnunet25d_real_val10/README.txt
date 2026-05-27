Baseline 版本：
1. 只使用真实数据训练。
2. 固定训练 10 个 epoch。
3. 与增强版共用同一个真实 train/val 划分文件。
4. 本目录不再包含 predict.py，不加入预测集流程，只比较验证集指标。
运行：python train.py


环境安装：
   pip install -r requirements.txt
