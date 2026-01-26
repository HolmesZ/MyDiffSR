# 计算 FID 指标

import argparse
import os
from pytorch_fid import fid_score


def calc_fid(paths, batch_size=1, device="cuda", dims=2048):
    return fid_score.calculate_fid_given_paths(paths, batch_size, device, dims)


# rslt_path = "/data/mfe/FastDiffSR/FID/FastDiffSR_potsdam_x4"
# rslt_path = "/data/mfe/FastDiffSR/FID/FastDiffSR_potsdam_x8"
# hr_path = "/data/mfe/FastDiffSR/MSI_SR_model_4/dataset/Test/Potsdam"
# rslt_path = "/data/mfe/FastDiffSR/FID/FastDiffSR_toronto_x4"
# rslt_path = "/data/mfe/FastDiffSR/FID/FastDiffSR_toronto_x8"
# hr_path = "/data/mfe/FastDiffSR/MSI_SR_model_4/dataset/Test/Toronto"

# 结果路径
rslt_path = "/home/bd/super_resolution/FastDiffSR/FastDiffSR/experiments/MyDiffSR/sr_mydiffsr_test_64_256_260112_114647_Potsdam/results"

# 高分辨率图像路径
hr_path = "/home/bd/super_resolution/FastDiffSR/FastDiffSR/dataset/Test/Potsdam"

# 先将 rslt_path 下以 _sr.tif 结尾的文件复制到一个新文件夹中，再计算 FID
new_rslt_path = rslt_path + "_fid"
os.makedirs(new_rslt_path, exist_ok=True)
for filename in os.listdir(rslt_path):
    if filename.endswith("_sr.tif"):
        src_file = os.path.join(rslt_path, filename)
        dst_file = os.path.join(new_rslt_path, filename)
        if not os.path.exists(dst_file):
            os.symlink(src_file, dst_file)  # 使用符号链接节省空间

paths = [new_rslt_path, hr_path]
fid_score_result = calc_fid(paths)
print("- SR_FID : {:.3f}".format(fid_score_result))
