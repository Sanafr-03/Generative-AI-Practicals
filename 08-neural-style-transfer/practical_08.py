# Practical 8: Generating Art using a Pre-trained Generative Model
# Neural Style Transfer with pre-trained VGG19 (ImageNet weights)
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch_seed = 42
torch.manual_seed(torch_seed)
DEVICE = torch.device("cpu")
SIZE = 256
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"
ASSETS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

# Create simple demo inputs if the user has not supplied their own images.
def make_demo_images():
    content_path, style_path = ASSETS / "content.jpg", ASSETS / "style.jpg"
    if not content_path.exists():
        im = Image.new("RGB", (400, 300), "#9bc6df")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 190, 400, 300), fill="#47764b")
        d.polygon([(0, 205), (110, 75), (220, 205)], fill="#667b8e")
        d.polygon([(150, 205), (290, 55), (400, 205)], fill="#536b83")
        d.ellipse((300, 25, 350, 75), fill="#f4d77a")
        im.save(content_path)
    if not style_path.exists():
        im = Image.new("RGB", (400, 300), "#14234f")
        d = ImageDraw.Draw(im)
        for i in range(35):
            x, y = (i * 73) % 400, (i * 47) % 300
            d.arc((x-25, y-12, x+45, y+18), 0, 300, fill="#e7c65c", width=4)
        d.ellipse((260, 25, 330, 95), fill="#e7d77b")
        d.ellipse((275, 40, 330, 95), fill="#14234f")
        im.save(style_path)
    return content_path, style_path

content_path, style_path = make_demo_images()
transform = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])
def load_img(path):
    return transform(Image.open(path).convert("RGB")).unsqueeze(0).to(DEVICE)

content, style = load_img(content_path), load_img(style_path)
print("Neural Style Transfer - Generating Art with pre-trained VGG19")
print(f"Content image: {content_path.name} | Style image: {style_path.name}")
print(f"Working resolution: {SIZE}x{SIZE}px\n")

# ImageNet VGG19 weights are downloaded automatically on first run.
weights = models.VGG19_Weights.DEFAULT
vgg = models.vgg19(weights=weights).features.to(DEVICE).eval()
for p in vgg.parameters():
    p.requires_grad_(False)
print("Loaded pre-trained VGG19 (ImageNet weights).\n")
CONTENT_LAYERS = {21: "conv4_2"}
STYLE_LAYERS = {0: 1.0, 5: 1.0, 10: 1.0, 19: 1.0, 28: 1.0}

def gram_matrix(f):
    b, c, h, w = f.shape
    f = f.view(c, h * w)
    return f @ f.t() / (c * h * w)

def features(x):
    out = {}
    for i, layer in enumerate(vgg):
        x = layer(x)
        if i in CONTENT_LAYERS or i in STYLE_LAYERS:
            out[i] = x
    return out

with torch.no_grad():
    f_content = features(content)[21].detach()
    style_features = features(style)
    f_style = {i: gram_matrix(style_features[i]).detach() for i in STYLE_LAYERS}

generated = content.clone().requires_grad_(True)
opt = torch.optim.Adam([generated], lr=0.02)
ALPHA, BETA = 1.0, 1e5
STEPS = 220
for step in range(1, STEPS + 1):
    f = features(generated)
    c_loss = F.mse_loss(f[21], f_content)
    s_loss = sum(w * F.mse_loss(gram_matrix(f[i]), f_style[i])
                 for i, w in STYLE_LAYERS.items())
    loss = ALPHA * c_loss + BETA * s_loss
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        generated.clamp_(0, 1)
    if step % 40 == 0:
        print(f"Step {step:3d}/{STEPS} | Content loss = {c_loss.item():.4f}"
              f" | Style loss = {s_loss.item():.6f}")

def show(t, ax, title):
    ax.imshow(t.squeeze(0).detach().cpu().permute(1, 2, 0).numpy())
    ax.set_title(title); ax.axis("off")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
show(content, ax[0], "Content image")
show(style, ax[1], "Style image")
show(generated, ax[2], "Generated artwork")
plt.suptitle("Neural Style Transfer using Pre-trained VGG19")
plt.tight_layout()
plt.savefig(OUTPUTS / "p8_style_transfer.png", dpi=110)
print("\nGenerated artwork saved -> outputs/p8_style_transfer.png")
