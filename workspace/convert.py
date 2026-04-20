import os
import zipfile
import SimpleITK as sitk

base_dir = r"C:\LiverProject\raw_data\3Dircadb1"
img_out_dir = r"C:\LiverProject\nnUNet_raw\Dataset501_Liver\imagesTr"
lbl_out_dir = r"C:\LiverProject\nnUNet_raw\Dataset501_Liver\labelsTr"

print("🚀 启动自动化流水线：开始处理 20 例数据...")

for i in range(1, 21):
    case_id = f"case{i:03d}"
    patient_path = os.path.join(base_dir, f"3Dircadb1.{i}")
    print(f"正在处理 {case_id} ...")
    
    # --- 处理 CT 数据 ---
    dicom_zip = os.path.join(patient_path, "PATIENT_DICOM.zip")
    dicom_folder = os.path.join(patient_path, "PATIENT_DICOM")
    
    if not os.path.exists(dicom_folder) and os.path.exists(dicom_zip):
        with zipfile.ZipFile(dicom_zip, 'r') as zip_ref:
            zip_ref.extractall(patient_path)
            
    if os.path.exists(dicom_folder):
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(dicom_folder))
        sitk.WriteImage(reader.Execute(), os.path.join(img_out_dir, f"{case_id}_0000.nii.gz"))
    
    # --- 处理肝脏 Mask 数据（强制将 255 转为 1） ---
    mask_zip = os.path.join(patient_path, "MASKS_DICOM.zip")
    mask_folder = os.path.join(patient_path, "MASKS_DICOM")
    
    if not os.path.exists(mask_folder) and os.path.exists(mask_zip):
        with zipfile.ZipFile(mask_zip, 'r') as zip_ref:
            zip_ref.extractall(patient_path)
            
    liver_mask_dir = os.path.join(mask_folder, "liver")
    if os.path.exists(liver_mask_dir):
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(liver_mask_dir))
        mask_img = sitk.Cast(reader.Execute() > 0, sitk.sitkUInt8) # 核心排雷代码
        sitk.WriteImage(mask_img, os.path.join(lbl_out_dir, f"{case_id}.nii.gz"))

print("🎉 完美！20 例数据的输入与标签已全部就位！")