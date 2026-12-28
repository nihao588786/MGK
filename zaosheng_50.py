import os
import cv2
import numpy as np


def estimate_atmospheric_light(image, dark_channel, percentile=0.001):
    """
    估计全局大气光 A
    :param image: 原始图像
    :param dark_channel: 暗通道图像
    :param percentile: 选取最亮像素的百分比
    :return: 大气光值 A (3通道)
    """
    num_pixels = dark_channel.size
    num_brightest = int(max(num_pixels * percentile, 1))
    dark_flat = dark_channel.ravel()
    indices = np.argpartition(dark_flat, -num_brightest)[-num_brightest:]
    h, w = dark_channel.shape
    brightest_positions = np.unravel_index(indices, (h, w))

    atmospheric_light = np.zeros(3, dtype=np.float32)
    for c in range(3):
        atmospheric_light[c] = np.mean(image[brightest_positions[0], brightest_positions[1], c])
    return atmospheric_light


def get_dark_channel(image, patch_size=15):
    min_channel = np.min(image, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel


def generate_transmission_map(image, atmospheric_light, occlusion_level, omega=0.95, patch_size=15):
    h, w = image.shape[:2]
    normalized = np.zeros_like(image, dtype=np.float32)
    for c in range(3):
        normalized[:, :, c] = image[:, :, c].astype(np.float32) / (atmospheric_light[c] + 1e-6)

    dark_channel = get_dark_channel(normalized, patch_size)
    transmission_raw = 1 - omega * dark_channel

    beta_map = {30: 0.85, 40: 0.75, 50: 0.65, 60: 0.55, 70: 0.45}
    beta = beta_map.get(occlusion_level, 0.75)
    transmission = np.clip(transmission_raw * beta, 0.1, 1.0)

    transmission = cv2.ximgproc.guidedFilter(
        guide=image.astype(np.uint8),
        src=transmission.astype(np.float32),
        radius=40,
        eps=1e-3
    )
    return transmission


def generate_transmission_map_simple(height, width, occlusion_level, seed=None):
    if seed is not None:
        np.random.seed(seed)

    transmission_params = {
        30: {"base": 0.75, "var": 0.15},
        40: {"base": 0.65, "var": 0.18},
        50: {"base": 0.55, "var": 0.20},
        60: {"base": 0.45, "var": 0.22},
        70: {"base": 0.35, "var": 0.25},
        80: {"base": 0.25, "var": 0.28}
    }
    params = transmission_params[occlusion_level]

    def generate_perlin(h, w, scales=[4, 8, 16, 32]):
        noise = np.zeros((h, w), dtype=np.float32)
        for scale in scales:
            freq_h = max(2, h // scale)
            freq_w = max(2, w // scale)
            layer = np.random.rand(freq_h, freq_w).astype(np.float32)
            layer = cv2.resize(layer, (w, h), interpolation=cv2.INTER_CUBIC)
            noise += layer / len(scales)
        return noise

    noise = generate_perlin(height, width)
    noise = (noise - 0.5) * 2
    transmission = params["base"] + noise * params["var"]
    transmission = np.clip(transmission, 0.1, 1.0)
    transmission = cv2.GaussianBlur(transmission, (21, 21), 0)
    return transmission


def apply_fog_blur(image, transmission, occlusion_level):
    blur_params = {
        30: {"max_kernel": 5, "blur_strength": 0.3},
        40: {"max_kernel": 7, "blur_strength": 0.4},
        50: {"max_kernel": 9, "blur_strength": 0.5},
        60: {"max_kernel": 13, "blur_strength": 0.6},
        70: {"max_kernel": 17, "blur_strength": 0.7},
        80: {"max_kernel": 21, "blur_strength": 0.8}

    }
    params = blur_params.get(occlusion_level, {"max_kernel": 5, "blur_strength": 0.3})
    max_kernel = params["max_kernel"]
    blur_strength = params["blur_strength"]

    blur_map = 1 - transmission
    blur_map = np.power(blur_map, 0.8) * blur_strength

    blurred_versions = []
    kernel_sizes = [3, 5, 7, 9, 11, 13, 15, 17]
    kernel_sizes = [k for k in kernel_sizes if k <= max_kernel]

    for kernel_size in kernel_sizes:
        if kernel_size >= 3:
            blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            blurred_versions.append(blurred)

    if not blurred_versions:
        return image

    result = image.astype(np.float32)
    num_levels = len(blurred_versions)
    blur_map_normalized = np.clip(blur_map * num_levels, 0, num_levels - 0.001)

    for i in range(num_levels):
        weight = np.clip(1 - np.abs(blur_map_normalized - i), 0, 1)
        weight = np.expand_dims(weight, axis=2)
        result = result * (1 - weight) + blurred_versions[i].astype(np.float32) * weight

    return result.astype(np.uint8)


def add_fog_by_atmospheric_model(image, occlusion_level, seed=None, use_dark_channel=False):
    if occlusion_level == 0:
        return image.copy()

    height, width = image.shape[:2]
    pre_blur_kernels = {30: 0, 40: 3, 50: 3, 60: 5, 70: 5,80:7}
    pre_blur = pre_blur_kernels.get(occlusion_level, 0)

    if pre_blur > 0:
        image = cv2.GaussianBlur(image, (pre_blur, pre_blur), 0)

    image_float = image.astype(np.float32)

    if use_dark_channel:
        try:
            dark_channel = get_dark_channel(image, patch_size=15)
            A = estimate_atmospheric_light(image_float, dark_channel)
            t = generate_transmission_map(image_float, A, occlusion_level)
        except:
            use_dark_channel = False

    if not use_dark_channel:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        bright_threshold = np.percentile(gray, 95)
        bright_mask = gray >= bright_threshold

        if np.any(bright_mask):
            A = np.array([
                np.mean(image_float[:, :, 0][bright_mask]),
                np.mean(image_float[:, :, 1][bright_mask]),
                np.mean(image_float[:, :, 2][bright_mask])
            ])
        else:
            A = np.array([220.0, 220.0, 220.0])

        A = np.maximum(A, [200, 200, 200])
        A = np.minimum(A, [255, 255, 255])
        t = generate_transmission_map_simple(height, width, occlusion_level, seed)

    foggy_image = np.zeros_like(image_float)
    for c in range(3):
        foggy_image[:, :, c] = image_float[:, :, c] * t + A[c] * (1 - t)

    foggy_image = np.clip(foggy_image, 0, 255).astype(np.uint8)
    foggy_image = apply_fog_blur(foggy_image, t, occlusion_level)
    return foggy_image


def read_bmp(path):
    try:
        stream = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(stream, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取图像 {path} 失败: {e}")
        return None


def process_all_ship_images(root_dir, base_output_dir):
    """
    自动为每个遮挡等级创建独立文件夹保存
    例如：base_output_dir/merge1_30, merge1_50, merge1_60, merge1_70
    """
    # ====================== 【这里配置你要生成的遮挡等级】 ======================
    occlusion_levels = [80]  # 想生成哪几个就留哪几个
    level_to_decimal = {80: 0.8}
    # ==========================================================================

    supported_formats = ('.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff')

    # 遍历每个遮挡等级 → 自动创建独立文件夹
    for level in occlusion_levels:
        # 自动生成输出目录：基础目录 + _等级
        current_output_root = f"{base_output_dir}_{level}"
        os.makedirs(current_output_root, exist_ok=True)
        decimal_val = level_to_decimal[level]
        print(f"\n===== 开始生成 {decimal_val} 遮挡雾图，保存路径：{current_output_root} =====")

        # 遍历船舶分类文件夹
        for ship_class in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, ship_class)
            if not os.path.isdir(class_dir):
                continue

            # 创建对应分类文件夹
            output_class_dir = os.path.join(current_output_root, ship_class)
            os.makedirs(output_class_dir, exist_ok=True)

            # 遍历图片
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(supported_formats):
                    continue

                img_path = os.path.join(class_dir, img_file)
                img_name, img_ext = os.path.splitext(img_file)
                original_image = read_bmp(img_path)
                if original_image is None:
                    continue

                # 生成雾图
                foggy_img = add_fog_by_atmospheric_model(
                    original_image, level, seed=42, use_dark_channel=False
                )

                # 保存
                new_filename = f"{img_name}.{decimal_val}{img_ext}"
                save_path = os.path.join(output_class_dir, new_filename)
                result, encoded = cv2.imencode(img_ext, foggy_img)
                if result:
                    encoded.tofile(save_path)

    print("\n===== 所有遮挡等级处理完成！自动分文件夹保存 =====")


if __name__ == "__main__":
    # ==================== 只需要修改这1个基础路径 ====================
    SHIP_ROOT_DIR = r"D:\716\data\Xlw\merge1"
    # 输出基础目录（代码自动加 _30/_50/_60/_70）
    BASE_OUTPUT_DIR = r"D:\716\data\Xlw\merge1"
    # ===============================================================

    if not os.path.exists(SHIP_ROOT_DIR):
        print(f"错误：原始目录不存在 - {SHIP_ROOT_DIR}")
    else:
        process_all_ship_images(SHIP_ROOT_DIR, BASE_OUTPUT_DIR)