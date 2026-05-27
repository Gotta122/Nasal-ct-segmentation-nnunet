UNet++ 2D 基线版：
1. 只使用真实数据训练。
2. 固定训练 10 个 epoch。
3. 与你现有 2.5D baseline / augmented 共用同一个真实 train/val 划分文件：
   /root/CTtoCT/shared_splits/nnunet25d_real_split.json
4. 本目录不包含 predict.py，不加入预测集流程，只比较验证集指标。

运行：
   pip install -r requirements.txt
   python train.py
