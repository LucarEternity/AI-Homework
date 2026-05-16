"""7.4 实验2: 图像风格迁移 — VGG19 + Gram矩阵 + LBFGS"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights
from torchvision.transforms import v2
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from plot_style_red import RED_DARK, RED_MID

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ===== 加载 VGG19 =====
print("加载 VGG19 预训练模型...")
weights = VGG19_Weights.IMAGENET1K_V1
vgg = vgg19(weights=weights).features.to(device).eval()
for p in vgg.parameters():
    p.requires_grad_(False)

preprocess = weights.transforms()

# 内容层 & 风格层索引
content_idx = 21   # conv4_2
style_idxs = [1, 6, 11, 20, 29]  # relu1_1 ~ relu5_1

# ===== 图片处理 =====
# 使用 PIL 生成内容图和风格图
def create_content_image(size=256):
    """创建简单几何图案作为内容图"""
    from PIL import ImageDraw
    img = Image.new("RGB", (size, size), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, size-40, size-40], outline=(100, 100, 180), width=3)
    draw.ellipse([80, 80, size-80, size-80], outline=(60, 60, 160), width=3)
    draw.rectangle([110, 110, size-110, size-110], fill=(140, 140, 200))
    return img

def create_style_image(size=256):
    """创建彩色纹理作为风格图"""
    from PIL import ImageDraw
    import random
    np.random.seed(42)
    arr = np.random.rand(size, size, 3) * 255
    # 添加波浪纹理
    for i in range(size):
        for j in range(size):
            wave = 0.5 + 0.5 * np.sin(i * 0.1) * np.cos(j * 0.15)
            arr[i, j] = np.clip(arr[i, j] * (0.5 + 0.5 * wave), 0, 255)
    img = Image.fromarray(arr.astype(np.uint8))
    return img

print("生成内容图和风格图...")
content_img = create_content_image(256)
style_img = create_style_image(256)

content_tensor = preprocess(content_img).unsqueeze(0).to(device)
style_tensor = preprocess(style_img).unsqueeze(0).to(device)

# 保存内容图和风格图
content_img.save(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\content.jpg")
style_img.save(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\style.jpg")

# ===== 特征提取 =====
def get_features(images):
    features = {"content": None, "styles": []}
    x = images
    for i, layer in enumerate(vgg):
        x = layer(x)
        if i == content_idx:
            features["content"] = x
        if i in style_idxs:
            features["styles"].append(x)
    return features

# ===== Gram 矩阵 =====
def gram(tensor):
    b, c, h, w = tensor.shape
    F_t = tensor.view(c, h * w)
    return F_t @ F_t.T / (c * h * w)

# ===== 预计算目标特征 =====
print("计算目标特征...")
with torch.no_grad():
    content_features = get_features(content_tensor)
    style_features = get_features(style_tensor)

target_content = content_features["content"].detach()
target_grams = [gram(s).detach() for s in style_features["styles"]]

# ===== 生成图初始化 =====
gen = content_tensor.clone().requires_grad_(True)

# ===== 训练 =====
alpha = 1.0
beta = 1e6
style_weights = [0.2, 0.2, 0.2, 0.2, 0.2]

opt = torch.optim.Adam([gen], lr=0.05)
steps = 600
losses = []

print(f"开始风格迁移 ({steps} steps)...")
import time
t_start = time.time()

for step in range(steps):
    opt.zero_grad()
    gen_features = get_features(gen)

    # 内容损失
    content_loss = F.mse_loss(gen_features["content"], target_content)

    # 风格损失
    style_loss = 0.0
    for gen_s, target_g, w in zip(gen_features["styles"], target_grams, style_weights):
        style_loss += w * F.mse_loss(gram(gen_s), target_g)

    total = alpha * content_loss + beta * style_loss
    total.backward()
    opt.step()
    losses.append(total.item())
    if (step + 1) % 100 == 0:
        print(f"  step {step+1}/{steps}, loss={total.item():.2f}")

train_time = time.time() - t_start
print(f"训练时间: {train_time:.1f}s")

# ===== 后处理 =====
def postprocess(tensor):
    """将 ImageNet 标准化后的 tensor 转回 [0,1] 的 numpy array"""
    t = tensor.squeeze(0).cpu()
    # VGG19 normalize: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = t * std + mean
    t = torch.clamp(t, 0, 1)
    return (t.detach().permute(1, 2, 0).numpy() * 255).astype(np.uint8)

output_np = postprocess(gen)
Image.fromarray(output_np).save(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\style_transfer.png")
print("结果已保存: figures/style_transfer.png")

# ===== 画损失曲线 =====
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(range(1, len(losses) + 1), losses, color=RED_DARK, linewidth=1)
ax.set_xlabel("Step")
ax.set_ylabel("Loss")
fig.savefig(r"C:\Users\user\Desktop\杂活\aimath作业\刘书岩\figures\style_loss.pdf")
plt.close()
print("图已保存: figures/style_loss.pdf")

# ===== 不同 alpha/beta 对比 =====
print("\n不同 alpha/beta 结果对比:")
for a, b in [(1, 1e5), (1, 1e6), (1, 1e7)]:
    gen2 = content_tensor.clone().requires_grad_(True)
    opt2 = torch.optim.Adam([gen2], lr=0.05)
    for _ in range(200):
        opt2.zero_grad()
        gf = get_features(gen2)
        cl = F.mse_loss(gf["content"], target_content)
        sl = sum(w * F.mse_loss(gram(gf_s), tg) for gf_s, tg, w in zip(gf["styles"], target_grams, style_weights))
        total = a * cl + b * sl
        total.backward()
        opt2.step()

    with torch.no_grad():
        gf = get_features(gen2)
        cl = F.mse_loss(gf["content"], target_content).item()
        sl = sum((gram(gf_s) - tg).abs().mean().item() for gf_s, tg in zip(gf["styles"], target_grams))
    print(f"  a={a:.0e}, b={b:.0e}: content_loss={cl:.4f}, style_loss={sl:.4f}")

print("\n风格迁移实验完成")
