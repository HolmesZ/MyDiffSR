#!/bin/bash
# 批量评估 MyDiffSR 的 test 结果指标
# 指标: FID, DISTS, CLIPIQA, NIQE, MUSIQ, MANIQA

cd /home/bd/super_resolution/FastDiffSR/FastDiffSR

# 定义路径
FASTDIFFSR_DIR="experiments/FastDiffSR"
HR_POTSDAM="dataset/Test/Potsdam"
HR_TORONTO="dataset/Test/Toronto"

echo "=========================================="
echo "FastDiffSR 图像质量评估"
echo "指标: FID, DISTS, CLIPIQA, NIQE, MUSIQ, MANIQA"
echo "=========================================="
echo ""

# 评估 Potsdam 64x256 结果
echo ">>> 评估: sr_fastdiffsr_test_64_256_260120_162847_Potsdam"
python evaluate_iqa.py \
    --sr_folder "${FASTDIFFSR_DIR}/sr_fastdiffsr_test_64_256_260120_162847_Potsdam/results" \
    --hr_folder "${HR_POTSDAM}" \
    --metrics fid dists clipiqa niqe musiq maniqa

echo ""
echo "=========================================="
echo ""

# 评估 Toronto 64x256 结果
echo ">>> 评估: sr_fastdiffsr_test_64_256_260120_190452_Toronto"
python evaluate_iqa.py \
    --sr_folder "${FASTDIFFSR_DIR}/sr_fastdiffsr_test_64_256_260120_190452_Toronto/results" \
    --hr_folder "${HR_TORONTO}" \
    --metrics fid dists clipiqa niqe musiq maniqa

echo ""
echo "=========================================="
echo ""

# 评估 Potsdam 32x256 结果
echo ">>> 评估: sr_fastdiffsr_test_32_256_260120_200656_Potsdam"
python evaluate_iqa.py \
    --sr_folder "${FASTDIFFSR_DIR}/sr_fastdiffsr_test_32_256_260120_200656_Potsdam/results" \
    --hr_folder "${HR_POTSDAM}" \
    --metrics fid dists clipiqa niqe musiq maniqa

echo ""
echo "=========================================="
echo ""

# 评估 Toronto 32x256 结果
echo ">>> 评估: sr_fastdiffsr_test_32_256_260120_224241_Toronto"
python evaluate_iqa.py \
    --sr_folder "${FASTDIFFSR_DIR}/sr_fastdiffsr_test_32_256_260120_224241_Toronto/results" \
    --hr_folder "${HR_TORONTO}" \
    --metrics fid dists clipiqa niqe musiq maniqa

echo ""
echo "=========================================="
echo "所有评估完成！"
echo "结果保存在各结果文件夹的 iqa_results.txt 中"
