import os
import time
import torch
import numpy as np
import SimpleITK as sitk
from monai.networks.nets import SwinUNETR
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, Invertd, EnsureTyped
)

print("🚀 正在将 Swin UNETR 载入 32GB 显存巨兽...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 挂载模型引擎
model = SwinUNETR(
    in_channels=1,
    out_channels=14,  
    feature_size=48,
    spatial_dims=3
).to(device)

weight_path = '/root/autodl-tmp/bundles/swin_unetr_btcv_segmentation/models/model.pt'
model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()

in_dir = '/root/autodl-tmp/AMOS_Benchmark/01_images'
out_dir = '/root/autodl-tmp/AMOS_Benchmark/04_pred_SwinUNETR'
os.makedirs(out_dir, exist_ok=True)

# ---------------------------------------------------------
# 🌟 核心升级：工业级物理对齐流水线 (Data Pipeline)
# ---------------------------------------------------------
# 【前半场】：把数据变成模型喜欢的样子
pre_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    # 1. 强制统一空间朝向 (头脚/左右/前后)
    Orientationd(keys=["image"], axcodes="RAS"),
    # 2. 强制物理重采样：对齐 BTCV 的 1.5x1.5x2.0mm 标准间距
    Spacingd(keys=["image"], pixdim=(1.5, 1.5, 2.0), mode="bilinear"),
    # 3. 医疗图像标准的窗宽窗位截断与归一化
    ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
    EnsureTyped(keys=["image"], device=device)
])

# 【后半场】：把模型的预测结果还原回现实物理世界
post_transforms = Compose([
    EnsureTyped(keys=["pred"]),
    # 核心黑科技：逆变换！它会自动追踪 pre_transforms 做了哪些缩放和旋转，全部反着做一遍
    Invertd(
        keys=["pred"],
        transform=pre_transforms,
        orig_keys="image",
        meta_keys=["pred_meta_dict"],
        orig_meta_keys=["image_meta_dict"],
        meta_key_postfix="meta_dict",
        nearest_interp=True, # 掩码必须用最近邻插值，绝不能出现小数！
        to_tensor=True,
    )
])
# ---------------------------------------------------------

for filename in sorted(os.listdir(in_dir)):
    if not filename.endswith(".nii.gz"): 
        continue
        
    in_path = os.path.join(in_dir, filename)
    out_path = os.path.join(out_dir, filename)
    
    print(f"\n🔍 正在通过空间折叠流水线处理: {filename} ...")
    start_time = time.time() 

    # 组装 MONAI 数据字典
    data = {"image": in_path}

    # 执行预处理流水线
    batch_data = pre_transforms(data)
    # 取出处理好的 tensor，增加 batch 维度送入显卡
    input_tensor = batch_data["image"].unsqueeze(0)

    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            # 满血 8 并发滑动窗口推理
            logits = sliding_window_inference(
                inputs=input_tensor,
                roi_size=(96, 96, 96),
                sw_batch_size=8, 
                predictor=model,
                overlap=0.5
            )
        
        # 提取类别 6 (BTCV 的肝脏标签)，保持通道维度以匹配字典格式
        pred_mask = torch.argmax(logits, dim=1, keepdim=True) 
        
        # 🎯 为了直接对接咱们的终极裁判脚本，直接在这里把它变成 1
        liver_mask = (pred_mask == 6).to(torch.uint8)

        # 把结果塞回字典，准备进行逆变换
        batch_data["pred"] = liver_mask[0] 

        # 执行逆变换流水线，打回 AMOS 的 0.7mm 物理原型！
        inverted_data = post_transforms(batch_data)



    # 取出最终的 Numpy 矩阵，并执行 (X, Y, Z) 到 (Z, Y, X) 的转置，对齐 SimpleITK！
    final_mask = inverted_data["pred"].squeeze().cpu().numpy().astype(np.uint8).transpose(2, 1, 0)

    # 完美收官：使用 SimpleITK 保存，并严格克隆原图的物理头文件信息！
    original_img = sitk.ReadImage(in_path)
    out_img = sitk.GetImageFromArray(final_mask)
    out_img.CopyInformation(original_img)
    sitk.WriteImage(out_img, out_path)
    
    print(f"✅ {filename} 重采样与推理完成！耗时: {time.time() - start_time:.1f} 秒")

print("\n🎉 空间对齐版 Swin UNETR 闭卷考试满血交卷完毕！")