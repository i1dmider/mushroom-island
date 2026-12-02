"""生成蘑菇图标 mushroom.ico（像素风，多尺寸）。"""
from PIL import Image

GRID = [
    "................",
    ".....OOOOOO.....",
    "...OORRRRRROO...",
    "..ORRWWRRRWWO...",
    ".ORRRRRRRRRRRO..",
    ".ORWWRRRRRRWWO..",
    ".ORRRRRRRRRRRO..",
    "..ORRWWRRWWRRO..",
    "...OORRRRRROO...",
    "....OSSSSSSO....",
    "....OSSSSSSO....",
    "....OSSSSSSO....",
    "....OSSSSSSO....",
    "....OSSSSSSO....",
    ".....OOOOOO.....",
    "................",
]

COLORS = {
    ".": (0, 0, 0, 0),
    "O": (58, 38, 32, 255),
    "R": (198, 38, 38, 255),
    "W": (248, 242, 228, 255),
    "S": (238, 224, 192, 255),
}

W = H = 16
img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
px = img.load()
for j, row in enumerate(GRID):
    for i, ch in enumerate(row):
        px[i, j] = COLORS[ch]

big = img.resize((256, 256), Image.NEAREST)
big.save(
    "mushroom.ico",
    sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
)
print("saved mushroom.ico")
