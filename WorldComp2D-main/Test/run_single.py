import torch
import torch.nn.functional as F
import torchvision.transforms.functional as F_
from PIL import Image
import argparse
import numpy as np
import cv2

from Utils import extract_observation, norm_coord_to_abs
from Models import framework_making

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='300W')
parser.add_argument('--image', type=str, required=True)
parser.add_argument('--output', type=str, default='result.jpg')
args = parser.parse_args()

def main():
    # 1. 读取原图
    img_orig = cv2.imread(args.image)
    if img_orig is None:
        print("无法读取图片，请检查路径！")
        return

    # 2. 自动人脸裁剪（利用 OpenCV 自带的 Haar 级联分类器，不需要额外下载模型）
    gray_for_detect = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray_for_detect, 1.1, 4)
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        # 稍微扩大一点裁剪框，保留下巴和额头
        margin = int(0.2 * w)
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(img_orig.shape[1] - x, w + 2*margin)
        h = min(img_orig.shape[0] - y, h + 2*margin)
        # 裁剪为正方形
        side = max(w, h)
        cx, cy = x + w//2, y + h//2
        x1, y1 = max(0, cx - side//2), max(0, cy - side//2)
        x2, y2 = min(img_orig.shape[1], cx + side//2), min(img_orig.shape[0], cy + side//2)
        img_cropped = img_orig[y1:y2, x1:x2]
        print("成功检测到人脸，已完成裁剪。")
    else:
        print("未检测到人脸，将使用原图（建议手动裁剪）。")
        img_cropped = img_orig

    # 3. 转换为模型需要的格式
    if args.task == 'COFW':
        img_pil = Image.fromarray(cv2.cvtColor(img_cropped, cv2.COLOR_BGR2GRAY))
    else:
        img_pil = Image.fromarray(cv2.cvtColor(img_cropped, cv2.COLOR_BGR2RGB))
    
    img_pil = img_pil.resize((256, 256))
    img_tensor = F_.to_tensor(img_pil).unsqueeze(0).to(device)

    # 4. 准备 9 个固定注视点
    fixation_points = torch.LongTensor([[64,64], [64,128], [64,192],
                                        [128,64], [128,128], [128,192],
                                        [192,64], [192,128], [192,192]]).to(device)
    fixation_points = fixation_points.view(1, 9, 2)
    img_size = torch.FloatTensor([256, 256]).to(device)
    fixation_points_norm = (2 * fixation_points / (img_size - 1)) - 1

    # 5. 加载模型
    encoders, localizers, aux_localizers, n_l, landmark_coordinate_prior = framework_making(args.task)
    for m in (encoders + localizers + aux_localizers):
        m.eval()

    l_idx = 2 * torch.arange(0, n_l).to(device) / (n_l - 1) - 1
    class_embedding = l_idx.view(-1, 1, 1, 1).expand(n_l, 1, 27, 27).repeat(1, 1, 1, 1)
    delta_clamp = 2 if args.task == 'COFW' else 1

    with torch.no_grad():
        o = extract_observation(args.task, img_tensor, fixation_points)

        # encoder-localizer 三个阶段
        z_1 = encoders[0](o)
        z_2 = encoders[1](o)
        z_3 = encoders[2](o)

        z_x_1 = torch.cat((z_1, fixation_points_norm.view(-1, 2)), dim=1).view(1, 9 * (z_1.size(1) + 2))
        x_hat_1 = norm_coord_to_abs(landmark_coordinate_prior + localizers[0](z_x_1)).long()

        z_x_2 = torch.cat((z_2, fixation_points_norm.view(-1, 2)), dim=1).view(1, 9 * (z_2.size(1) + 2))
        x_hat_2 = norm_coord_to_abs(landmark_coordinate_prior + localizers[1](z_x_2)).long()

        z_x_3 = torch.cat((z_3, fixation_points_norm.view(-1, 2)), dim=1).view(1, 9 * (z_3.size(1) + 2))
        x_hat_3 = norm_coord_to_abs(landmark_coordinate_prior + localizers[2](z_x_3)).long()

        # 辅助定位器精修
        final_pts = None
        for i, x_hat in enumerate([x_hat_1, x_hat_2, x_hat_3]):
            o_f = extract_observation(args.task, img_tensor, x_hat, False)
            o_l = torch.cat((o_f, class_embedding), dim=1)
            h = aux_localizers[i](o_l)
            delta_y = torch.argmax(h.view(1, n_l, -1), dim=-1) // 27 - 13
            delta_x = torch.argmax(h.view(1, n_l, -1), dim=-1) % 27 - 13
            delta = torch.cat((delta_y.view(1, n_l, 1), delta_x.view(1, n_l, 1)), dim=-1)
            delta = torch.clamp(delta, -delta_clamp, delta_clamp)
            x_hat = x_hat + delta
            if i == 2:
                # 注意：这里使用 flip 将 (y, x) 转为 (x, y)
                final_pts = x_hat.flip(dims=[-1]).cpu().numpy().reshape(-1, 2)

    # 6. 画图并保存
    vis = cv2.resize(img_cropped, (256, 256))
    for (x, y) in final_pts:
        cv2.circle(vis, (int(x), int(y)), 2, (0, 0, 255), -1)
    
    cv2.imwrite(args.output, vis)
    print(f"推理完成！已保存至 {args.output}")

if __name__ == '__main__':
    main()