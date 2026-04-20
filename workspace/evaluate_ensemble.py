import os
import numpy as np
import SimpleITK as sitk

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

print("⚖️ 终极裁判系统已启动！正在自动破解 nnU-Net 标签库...\n")

scores_nnunet, scores_swin, scores_strict, scores_loose = [], [], [], []
nn_liver_label = None  # 用于记录破解出的肝脏标签

for filename in sorted(os.listdir(DIR_GT)):
    if not filename.endswith(".nii.gz"): continue
    case_id = filename.split('.')[0]
    
    # 1. 真值
    gt_path = os.path.join(DIR_GT, filename)
    gt_arr = sitk.GetArrayFromImage(sitk.ReadImage(gt_path))
    gt_liver = (gt_arr == 6).astype(np.uint8)
    
    # 2. nnU-Net
    nn_path = os.path.join(DIR_NNUNET, filename)
    nn_arr = sitk.GetArrayFromImage(sitk.ReadImage(nn_path))
    
    # 🎯 【核心黑科技】：全频段扫描，自动寻找肝脏标签
    if nn_liver_label is None:
        best_dice = 0
        # 扫描 1 到 9 所有的器官
        for class_idx in range(1, 10):
            temp_mask = (nn_arr == class_idx).astype(np.uint8)
            temp_dice = compute_dice(temp_mask, gt_liver)
            if temp_dice > best_dice:
                best_dice = temp_dice
                nn_liver_label = class_idx
        print(f"🎯 破解成功！通过几何重合度计算，确诊 nnU-Net (Dataset006) 中的肝脏标签是: 【{nn_liver_label}】号！\n")
        print("-" * 65)
        print(f"{'病例号':<12} | {'nnU-Net (CNN)':<15} | {'Swin (Trans)':<15} | {'严格集成(交)':<10} | {'宽松集成(并)':<10}")
        print("-" * 65)

    # 用破解出的标签去提取肝脏
    nn_liver = (nn_arr == nn_liver_label).astype(np.uint8)  
    
    # 3. Swin UNETR
    swin_filename = filename.replace(".nii.gz", "_0000.nii.gz")
    swin_path = os.path.join(DIR_SWIN, swin_filename)
    if not os.path.exists(swin_path): swin_path = os.path.join(DIR_SWIN, filename)
    swin_arr = sitk.GetArrayFromImage(sitk.ReadImage(swin_path))
    swin_liver = (swin_arr == 1).astype(np.uint8) 

    # 4. 集成与算分
    ensemble_strict = np.logical_and(nn_liver, swin_liver).astype(np.uint8)
    ensemble_loose = np.logical_or(nn_liver, swin_liver).astype(np.uint8)
    
    dice_nn = compute_dice(nn_liver, gt_liver)
    dice_swin = compute_dice(swin_liver, gt_liver)
    dice_strict = compute_dice(ensemble_strict, gt_liver)
    dice_loose = compute_dice(ensemble_loose, gt_liver)
    
    scores_nnunet.append(dice_nn)
    scores_swin.append(dice_swin)
    scores_strict.append(dice_strict)
    scores_loose.append(dice_loose)
    
    print(f"{case_id:<12} | {dice_nn:.4f}          | {dice_swin:.4f}          | {dice_strict:.4f}     | {dice_loose:.4f}")

print("-" * 65)
print(f"🏆 【平均分】 | {np.mean(scores_nnunet):.4f}          | {np.mean(scores_swin):.4f}          | {np.mean(scores_strict):.4f}     | {np.mean(scores_loose):.4f}")