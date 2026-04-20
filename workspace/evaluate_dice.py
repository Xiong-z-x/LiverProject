import os
import SimpleITK as sitk
import numpy as np

def calculate_dice(pred_array, gt_array):
    """底层 Dice 计算公式"""
    intersection = np.sum(pred_array * gt_array)
    sum_pred = np.sum(pred_array)
    sum_gt = np.sum(gt_array)
    
    if sum_pred + sum_gt == 0:
        return 1.0  # 完美避开假阳性
    return 2.0 * intersection / (sum_pred + sum_gt)

# ================= 裁判主程序 =================
gt_dir = r"C:\LiverProject\nnUNet_raw\Dataset501_Liver\labelsTr"
nnunet_dir = r"C:\LiverProject\Predict_nnUNet"
ts_dir = r"C:\LiverProject\Predict_TotalSeg"

nnunet_scores = []
ts_scores = []

print(f"{'病例号':<10} | {'nnU-Net (外援) Dice':<20} | {'TotalSegmentator Dice':<20}")
print("-" * 55)

for i in range(1, 21):
    case_name = f"case{i:03d}.nii.gz"
    gt_path = os.path.join(gt_dir, case_name)
    nnunet_path = os.path.join(nnunet_dir, case_name)
    ts_path = os.path.join(ts_dir, case_name)
    
    # 1. 读取 Ground Truth 并二值化 (标签为 1)
    if os.path.exists(gt_path):
        gt_array = sitk.GetArrayFromImage(sitk.ReadImage(gt_path))
        gt_array = (gt_array > 0).astype(np.uint8)
    else:
        continue
        
    # 2. 读取 nnU-Net 并应用【定制化过滤 8 和 9】
    if os.path.exists(nnunet_path):
        nnunet_raw = sitk.GetArrayFromImage(sitk.ReadImage(nnunet_path))
        # 核心修复点：只把 8(liver) 和 9(tumor) 视为 1，其他器官全部抛弃置为 0！
        nnunet_array = np.isin(nnunet_raw, [8, 9]).astype(np.uint8)
        score_nnunet = calculate_dice(nnunet_array, gt_array)
    else:
        score_nnunet = 0.0

    # 3. 读取 TotalSegmentator 并应用【常规过滤】
    if os.path.exists(ts_path):
        ts_raw = sitk.GetArrayFromImage(sitk.ReadImage(ts_path))
        ts_array = (ts_raw > 0).astype(np.uint8)
        score_ts = calculate_dice(ts_array, gt_array)
    else:
        score_ts = 0.0
    
    nnunet_scores.append(score_nnunet)
    ts_scores.append(score_ts)
    
    print(f"{case_name:<10} | {score_nnunet:<20.4f} | {score_ts:<20.4f}")

print("-" * 55)
print(f"{'平均分':<10} | {np.mean(nnunet_scores):<20.4f} | {np.mean(ts_scores):<20.4f}")