from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


models = ["Baseline", "+ Self-attention", "+ Self-attention + GAT"]
collective = [83.14, 84.28, 88.01]
volleyball = [83.69, 85.49, 85.71]

width, height = 900, 550
image = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(image)
font = ImageFont.load_default()

left, right, top, bottom = 80, 870, 70, 470
plot_height = bottom - top

for value in range(0, 101, 20):
    y = bottom - (value / 100) * plot_height
    draw.line((left, y, right, y), fill="#dddddd", width=1)
    draw.text((left - 45, y - 7), f"{value}", fill="black", font=font)

colors = ("#4C78A8", "#F28E2B")
group_width = (right - left) / len(models)
bar_width = 48

for i, model in enumerate(models):
    center = left + group_width * (i + 0.5)
    values = (collective[i], volleyball[i])
    for j, value in enumerate(values):
        bar_x = center - bar_width - 4 + j * (bar_width + 8)
        bar_h = (value / 100) * plot_height
        bar_y = bottom - bar_h
        draw.rectangle((bar_x, bar_y, bar_x + bar_width, bottom), fill=colors[j])
        draw.text((bar_x + 4, bar_y - 14), f"{value:.2f}", fill="black", font=font)

    label_x = center - group_width * 0.42
    draw.text((label_x, bottom + 12), model, fill="black", font=font)

draw.text((left, 20), "Detected-box group activity accuracy (%)", fill="black", font=font)
draw.rectangle((left, 42, left + 18, 58), fill=colors[0])
draw.text((left + 24, 42), "Collective Activity", fill="black", font=font)
draw.rectangle((left + 190, 42, left + 208, 58), fill=colors[1])
draw.text((left + 214, 42), "Volleyball", fill="black", font=font)

output = Path(__file__).resolve().parent.parent / "assets" / "group_activity_detected.png"
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)
print(output)
