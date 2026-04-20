import os
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndimage
from medpy import metric

# --- 考场路径配置 ---
BASE_DIR = r"C:\LiverProject\AMOS_Benchmark"
DIR_GT = os.path.join(BASE_DIR, "02_labels_GT")
DIR_NNUNET = os.path.join(BASE_DIR, "03_pred_nnUNet")
DIR_SWIN = os.path.join(BASE_DIR, "04_pred_SwinUNETR")

def extract_largest_component(mask):
    """3D 最大连通域提取算法"""
    labeled_mask, num_features = ndimage.label(mask)
    if num_features == 0: return mask
    sizes = ndimage.sum(mask, labeled_mask, range(1, num_features + 1))
    max_label = np.argmax(sizes) + 1
    return (labeled_mask == max_label).astype(np.uint8)

def compute_metrics(pred_mask, gt_mask):
    """安全计算三种核心指标"""
    if np.sum(pred_mask) == 0 or np.sum(gt_mask) == 0:
        return 0.0, 0.0, 0.0
    
    # 使用 medpy 官方库计算
    dice = metric.binary.dc(pred_mask, gt_mask)
    recall = metric.binary.sensitivity(pred_mask, gt_mask)  # 召回率 (防漏诊)
    precision = metric.binary.precision(pred_mask, gt_mask) # 精确率 (防误诊)
    
    return dice, precision, recall

print("⚖️ 双架构与智能集成多维指标评测系统启动...\n")
print("-" * 110)
print(f"{'病例号':<10} | {'nnU-Net (Dice / Prec / Rec)':<30} | {'Swin (Dice / Prec / Rec)':<30} | {'集成 (Dice / Prec / Rec)':<30}")
print("-" * 110)

# 用于计算最终平均分
res = {
    "nn_d": [], "nn_p": [], "nn_r": [],
    "sw_d": [], "sw_p": [], "sw_r": [],
    "en_d": [], "en_p": [], "en_r": []
}

for filename in sorted(os.listdir(DIR_GT)):
    if not filename.endswith(".nii.gz"): continue
    case_id = filename.split('.')[0]
    
    # 1. 加载真值 (GT = 6)
    gt_path = os.path.join(DIR_GT, filename)
    gt_arr = sitk.GetArrayFromImage(sitk.ReadImage(gt_path))
    gt_liver = (gt_arr == 6).astype(np.uint8)
    
    # 2. 加载 nnU-Net (8+9)
    nn_path = os.path.join(DIR_NNUNET, filename)
    if not os.path.exists(nn_path): nn_path = os.path.join(DIR_NNUNET, filename.replace(".nii.gz", "_0000.nii.gz"))
    nn_arr = sitk.GetArrayFromImage(sitk.ReadImage(nn_path))
    nn_liver = np.logical_or(nn_arr == 8, nn_arr == 9).astype(np.uint8)
    
    # 3. 加载 Swin UNETR (1)
    swin_path = os.path.join(DIR_SWIN, filename)
    if not os.path.exists(swin_path): swin_path = os.path.join(DIR_SWIN, filename.replace(".nii.gz", "_0000.nii.gz"))
    swin_arr = sitk.GetArrayFromImage(sitk.ReadImage(swin_path))
    swin_liver = (swin_arr == 1).astype(np.uint8)
    
    # 4. 智能集成 (并集 + LCC 去噪)
    raw_union = np.logical_or(nn_liver, swin_liver).astype(np.uint8)
    ensemble_liver = extract_largest_component(raw_union)
    
    # 5. 计算指标
    nn_d, nn_p, nn_r = compute_metrics(nn_liver, gt_liver)
    sw_d, sw_p, sw_r = compute_metrics(swin_liver, gt_liver)
    en_d, en_p, en_r = compute_metrics(ensemble_liver, gt_liver)
    
    # 记录数据
    res["nn_d"].append(nn_d); res["nn_p"].append(nn_p); res["nn_r"].append(nn_r)
    res["sw_d"].append(sw_d); res["sw_p"].append(sw_p); res["sw_r"].append(sw_r)
    res["en_d"].append(en_d); res["en_p"].append(en_p); res["en_r"].append(en_r)
    
    # 格式化打印单行成绩
    str_nn = f"{nn_d:.4f} / {nn_p:.4f} / {nn_r:.4f}"
    str_sw = f"{sw_d:.4f} / {sw_p:.4f} / {sw_r:.4f}"
    str_en = f"{en_d:.4f} / {en_p:.4f} / {en_r:.4f}"
    print(f"{case_id:<10} | {str_nn:<30} | {str_sw:<30} | {str_en:<30}")

print("-" * 110)
# 打印最终平均分
avg_nn = f"{np.mean(res['nn_d']):.4f} / {np.mean(res['nn_p']):.4f} / {np.mean(res['nn_r']):.4f}"
avg_sw = f"{np.mean(res['sw_d']):.4f} / {np.mean(res['sw_p']):.4f} / {np.mean(res['sw_r']):.4f}"
avg_en = f"{np.mean(res['en_d']):.4f} / {np.mean(res['en_p']):.4f} / {np.mean(res['en_r']):.4f}"

print(f"🏆 【均分】 | {avg_nn:<30} | {avg_sw:<30} | {avg_en:<30}")