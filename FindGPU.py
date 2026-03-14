import torch

# 检查是否有可用的GPU
if torch.cuda.is_available():
    # 获取GPU总数
    gpu_count = torch.cuda.device_count()
    print(f"GPU总数：{gpu_count}")

    # 遍历所有GPU，打印编号和名称
    for i in range(gpu_count):
        print(f"GPU编号：{i}，名称：{torch.cuda.get_device_name(i)}")
else:
    print("没有检测到NVIDIA GPU")