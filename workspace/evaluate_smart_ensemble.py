import os
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndimage

# --- 考场路径配置 ---
BASE_DIR = r"C:\LiverProject\AMOS_Benchmark"
DIR_GT = os.path.join(BASE_DIR, "02_labels_GT")
DIR_NNUNET = os.path.join(BASE_DIR, "03_pred_nnUNet")
DIR_SWIN = os.path.join(BASE_DIR, "04_pred_SwinUNETR")

def compute_dice(pred_mask, gt_mask):
    intersection = np.sum(pred_mask * gt_mask)
    volume_sum = np.sum(pred_mask) + np.sum(gt_mask)
    if volume_sum == 0: return 1.0
    return 2.0 * intersection / volume_sum

def extract_largest_component(mask):
    """【核心黑科技】：3D 最大连通域提取算法"""
    # 1. 给空间里所有孤立的色块贴上不同的数字标签
    labeled_mask, num_features = ndimage.label(mask)
    if num_features == 0: return mask
    
    # 2. 计算每个色块的体积
    sizes = ndimage.sum(mask, labeled_mask, range(1, num_features + 1))
    
    # 3. 找到体积最大的那个色块的标签
    max_label = np.argmax(sizes) + 1
    
    # 4. 只保留最大的色块，其余全部变为 0
    return (labeled_mask == max_label).astype(np.uint8)

print("⚖️ 智能形态学集成系统启动！(并集 + 最大连通域滤波)...\n")
print("-" * 90)
print(f"{'病例号':<10} | {'nnU-Net(专精)':<15} | {'Swin(全局)':<15} | {'智能集成(LCC)':<15}")
print("-" * 90)

scores = {"nn": [], "swin": [], "ens_smart": []}

for filename in sorted(os.listdir(DIR_GT)):
    if not filename.endswith(".nii.gz"): continue
    case_id = filename.split('.')[0]
    
    # 1. 真值
    gt_path = os.path.join(DIR_GT, filename)
    gt_arr = sitk.GetArrayFromImage(sitk.ReadImage(gt_path))
    gt_liver = (gt_arr == 6).astype(np.uint8)
    
    # 2. nnU-Net (8 + 9)
    nn_path = os.path.join(DIR_NNUNET, filename)
    if not os.path.exists(nn_path): nn_path = os.path.join(DIR_NNUNET, filename.replace(".nii.gz", "_0000.nii.gz"))
    nn_arr = sitk.GetArrayFromImage(sitk.ReadImage(nn_path))
    nn_liver = np.logical_or(nn_arr == 8, nn_arr == 9).astype(np.uint8)
    
    # 3. Swin UNETR (1)
    swin_path = os.path.join(DIR_SWIN, filename)
    if not os.path.exists(swin_path): swin_path = os.path.join(DIR_SWIN, filename.replace(".nii.gz", "_0000.nii.gz"))
    swin_arr = sitk.GetArrayFromImage(sitk.ReadImage(swin_path))
    swin_liver = (swin_arr == 1).astype(np.uint8)
    
    # ---------------------------------------------------------
    # 🎯 工业级集成：先取并集包容万物，再用 LCC 剔除游离噪点
    # ---------------------------------------------------------
    raw_union_mask = np.logical_or(nn_liver, swin_liver).astype(np.uint8)
    smart_ensemble_mask = extract_largest_component(raw_union_mask)
    # ---------------------------------------------------------

    d_nn = compute_dice(nn_liver, gt_liver)
    d_swin = compute_dice(swin_liver, gt_liver)
    d_smart = compute_dice(smart_ensemble_mask, gt_liver)
    
    scores["nn"].append(d_nn); scores["swin"].append(d_swin); scores["ens_smart"].append(d_smart)
    
    print(f"{case_id:<10} | {d_nn:.4f}          | {d_swin:.4f}          | {d_smart:.4f}")

print("-" * 90)
print(f"🏆 【均分】 | {np.mean(scores['nn']):.4f}          | {np.mean(scores['swin']):.4f}          | {np.mean(scores['ens_smart']):.4f}")