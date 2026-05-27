CTtoCT 修改说明：
1. 训练阶段 SAVE_EVERY=1，确保会保存 epoch_003.pth。
2. synthetic 导出阶段默认使用 outputs_ct2ct/checkpoints/epoch_003.pth。
3. 推荐流程：
   python train.py
   python export_synthetic_dataset.py


环境安装：
   pip install -r requirements.txt
