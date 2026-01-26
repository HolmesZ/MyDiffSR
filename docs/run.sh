#!/bin/bash
set -e  # 错误时停止

trap 'echo "❌ 脚本在第 $LINENO 行执行失败"; exit 1' ERR

# 训练
# cd ../FastDiffSR
# python sr_mfe.py -p train -c config/sr_mydiffsr_train_32_256.json


# 测试
# -log_eval
cd ../FastDiffSR
echo "✓ 开始执行任务..."

# echo "→ 执行任务1：64→256 Potsdam..."
# python sr_mfe.py -p val -c config2/sr_fastdiffsr_test_64_256_Potsdam.json -log_eval

# echo "→ 执行任务2：64→256 Toronto..."
# python sr_mfe.py -p val -c config2/sr_fastdiffsr_test_64_256_Toronto.json -log_eval

echo "→ 执行任务3：32→256 Potsdam..."
python sr_mfe.py -p val -c config2/sr_fastdiffsr_test_32_256_Potsdam.json -log_eval

echo "→ 执行任务4: 32→256 Toronto..."
python sr_mfe.py -p val -c config2/sr_fastdiffsr_test_32_256_Toronto.json -log_eval

echo "✓ 所有任务完成！"

```bash

# # FastDiffSR
# cd FastDiffSR
# python sr_mfe.py -p train -c config/sr_fastdiffsr_train_64_256.json   # train x4
# python sr_mfe.py -p val -c config/sr_fastdiffsr_test_64_256.json      # test  x4

# python sr_mfe.py -p train -c config/sr_fastdiffsr_train_32_256.json   # train x8
# python sr_mfe.py -p val -c config/sr_fastdiffsr_test_32_256.json      # test  x8

# python infer.py -p val -c config/sr_fastdiffsr_infer_128_512.json      # infer  x4

# ---

# # tensorboard观察面板
# tensorboard --logdir FastDiffSR/experiments/sr_fastdiffsr_infer_UCMx4_251229_171815/tb_logger

# ```
