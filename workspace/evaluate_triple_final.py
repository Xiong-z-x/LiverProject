import os
import numpy as np
import SimpleITK as sitk

# --- 考场路径配置 ---
BASE_DIR = r"C:\LiverProject\AMOS_Benchmark"
DIR_GT = os.path.join(BASE_DIR, "02_labels_GT")
DIR_NNUNET = os.path.join(BASE_DIR, "03_pred_nnUNet")
DIR_SWIN = os.path.join(BASE_DIR, "04_pred_SwinUNETR")
DIR_TOTALSEG = os.path.join(BASE_DIR, "05_pred_TotalSeg")

def compute_dice(pred_mask, gt_mask):
    intersection = np.sum(pred_mask * gt_mask)
    volume_sum = np.sum(pred_mask) + np.sum(gt_mask)
    if volume_sum == 0: return 1.0
    return 2.0 * intersection / volume_sum

print("⚖️ 高阶集成阅卷系统启动！正在执行 双模型并集 & 三模型多数投票...\n")
print("-" * 115)
print(f"{'病例号':<10} | {'nnU-Net':<10} | {'Swin':<10} | {'TotalSeg':<10} | {'双模型(nn+Swin)':<15} | {'三方投票(Vote)':<15}")
print("-" * 115)

scores = {"nn": [], "swin": [], "tseg": [], "ens_dual": [], "ens_vote": []}

for filename in sorted(os.listdir(DIR_GT)):
    if not filename.endswith(".nii.gz"): continue
    case_id = filename.split('.')[0]
    
    # 1. 加载真值 (GT)
    gt_path = os.path.join(DIR_GT, filename)
    gt_arr = sitk.GetArrayFromImage(sitk.ReadImage(gt_path))
    gt_liver = (gt_arr == 6).astype(np.uint8)
    
    # 2. 加载 nnU-Net (LiTS 标准: 8+9)
    nn_path = os.path.join(DIR_NNUNET, filename)
    if not os.path.exists(nn_path): nn_path = os.path.join(DIR_NNUNET, filename.replace(".nii.gz", "_0000.nii.gz"))
    nn_arr = sitk.GetArrayFromImage(sitk.ReadImage(nn_path))
    nn_liver = np.logical_or(nn_arr == 8, nn_arr == 9).astype(np.uint8)
    
    # 3. 加载 Swin UNETR (BTCV 标准: 1)
    swin_path = os.path.join(DIR_SWIN, filename)
    if not os.path.exists(swin_path): swin_path = os.path.join(DIR_SWIN, filename.replace(".nii.gz", "_0000.nii.gz"))
    swin_arr = sitk.GetArrayFromImage(sitk.ReadImage(swin_path))
    swin_liver = (swin_arr == 1).astype(np.uint8)
    
    # 4. 加载 TotalSegmentator (标准: 5)
    tseg_path = os.path.join(DIR_TOTALSEG, filename)
    if not os.path.exists(tseg_path): tseg_path = os.path.join(DIR_TOTALSEG, filename.replace(".nii.gz", "_0000.nii.gz"))
    tseg_arr = sitk.GetArrayFromImage(sitk.ReadImage(tseg_path))
    tseg_liver = (tseg_arr == 5).astype(np.uint8)
    
    # ---------------------------------------------------------
    # 🎯 核心升级：高阶集成策略
    # ---------------------------------------------------------
    # 策略 A：双模型互补测试 (nnU-Net + Swin 取并集)
    ens_dual_mask = np.logical_or(nn_liver, swin_liver).astype(np.uint8)
    
    # 策略 B：三足鼎立多数投票 (大于等于2票即为真)
    # 将 mask 转为数值相加，每个像素的值会在 0 到 3 之间
    vote_sum = nn_liver.astype(np.uint16) + swin_liver.astype(np.uint16) + tseg_liver.astype(np.uint16)
    ens_vote_mask = (vote_sum >= 2).astype(np.uint8)
    # ---------------------------------------------------------

    # 计算得分
    d_nn = compute_dice(nn_liver, gt_liver)
    d_swin = compute_dice(swin_liver, gt_liver)
    d_tseg = compute_dice(tseg_liver, gt_liver)
    d_dual = compute_dice(ens_dual_mask, gt_liver)
    d_vote = compute_dice(ens_vote_mask, gt_liver)
    
    scores["nn"].append(d_nn); scores["swin"].append(d_swin); scores["tseg"].append(d_tseg)
    scores["ens_dual"].append(d_dual); scores["ens_vote"].append(d_vote)
    
    print(f"{case_id:<10} | {d_nn:.4f}     | {d_swin:.4f}     | {d_tseg:.4f}     | {d_dual:.4f}          | {d_vote:.4f}")

print("-" * 115)
print(f"🏆 【均分】 | {np.mean(scores['nn']):.4f}     | {np.mean(scores['swin']):.4f}     | {np.mean(scores['tseg']):.4f}     | {np.mean(scores['ens_dual']):.4f}          | {np.mean(scores['ens_vote']):.4f}")