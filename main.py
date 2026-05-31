import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image
from scipy.signal import convolve2d
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error
from google.colab import files

def load_image_from_user():
    """
    Функція дозволяє завантажити власне зображення.
    Якщо файл не буде завантажено, використовується тестове зображення.
    """
    print("Завантажте зображення у форматі JPG або PNG.")
    print("Якщо файл не буде вибрано, буде використано тестове зображення.")

    try:
        uploaded = files.upload()

        if len(uploaded) == 0:
            raise Exception("Файл не завантажено.")

        filename = list(uploaded.keys())[0]
        image = Image.open(filename).convert("RGB")
        image = np.array(image)

        return image

    except Exception:
        print("Використовується тестове зображення.")
        image = data.astronaut()
        return image

def prepare_image(image, size=(512, 512)):
    """
    Функція змінює розмір зображення та переводить його у формат float.
    Значення пікселів нормалізуються у діапазон [0, 1].
    """
    image_resized = cv2.resize(image, size)
    image_float = img_as_float(image_resized)

    return image_float

def add_gaussian_noise(image, mean=0, sigma=0.05):
    """
    Додає до зображення гаусовий шум.
    mean - середнє значення шуму.
    sigma - інтенсивність шуму.
    """
    noise = np.random.normal(mean, sigma, image.shape)
    noisy_image = image + noise
    noisy_image = np.clip(noisy_image, 0, 1)

    return noisy_image

def add_salt_pepper_noise(image, amount=0.04, salt_vs_pepper=0.5):
    """
    Додає імпульсний шум до зображення.
    amount - частка пошкоджених пікселів.
    salt_vs_pepper - співвідношення білих і чорних пікселів.
    """
    noisy = image.copy()

    total_pixels = image.shape[0] * image.shape[1]
    num_salt = int(total_pixels * amount * salt_vs_pepper)
    num_pepper = int(total_pixels * amount * (1.0 - salt_vs_pepper))

    coords_salt = [
        np.random.randint(0, image.shape[0], num_salt),
        np.random.randint(0, image.shape[1], num_salt)
    ]
    noisy[coords_salt[0], coords_salt[1], :] = 1

    coords_pepper = [
        np.random.randint(0, image.shape[0], num_pepper),
        np.random.randint(0, image.shape[1], num_pepper)
    ]
    noisy[coords_pepper[0], coords_pepper[1], :] = 0

    return noisy

def create_motion_blur_kernel(size=21, angle=0):
    """
    Створює ядро лінійного розмиття.
    size - розмір ядра.
    angle - кут розмиття.
    """
    kernel = np.zeros((size, size))
    kernel[size // 2, :] = np.ones(size)

    rotation_matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1)
    kernel = cv2.warpAffine(kernel, rotation_matrix, (size, size))

    kernel = kernel / np.sum(kernel)

    return kernel

def apply_blur(image, kernel):
    """
    Застосовує розмиття до кольорового зображення.
    """
    blurred = np.zeros_like(image)

    for channel in range(image.shape[2]):
        blurred[:, :, channel] = convolve2d(
            image[:, :, channel],
            kernel,
            mode="same",
            boundary="wrap"
        )

    blurred = np.clip(blurred, 0, 1)

    return blurred

def median_filter(image, kernel_size=5):
    """
    Виконує медіанну фільтрацію.
    Найкраще працює для імпульсного шуму.
    """
    image_uint8 = (image * 255).astype(np.uint8)
    filtered = cv2.medianBlur(image_uint8, kernel_size)
    filtered = filtered.astype(np.float64) / 255.0

    return filtered

def psf_to_otf(psf, shape):
    """
    Перетворює ядро розмиття PSF у частотне представлення OTF.
    Це потрібно для інверсної фільтрації та фільтра Вінера.
    """
    psf_padded = np.zeros(shape)
    psf_shape = psf.shape

    psf_padded[:psf_shape[0], :psf_shape[1]] = psf

    for axis, axis_size in enumerate(psf_shape):
        psf_padded = np.roll(psf_padded, -int(axis_size / 2), axis=axis)

    otf = np.fft.fft2(psf_padded)

    return otf

def inverse_filter(image, psf, epsilon=0.01):
    """
    Виконує інверсну фільтрацію у частотній області.
    epsilon використовується для стабілізації обчислень.
    """
    restored = np.zeros_like(image)
    image_shape = image.shape[:2]

    H = psf_to_otf(psf, image_shape)

    for channel in range(image.shape[2]):
        G = np.fft.fft2(image[:, :, channel])

        H_safe = H.copy()
        H_safe[np.abs(H_safe) < epsilon] = epsilon

        F_hat = G / H_safe
        restored_channel = np.real(np.fft.ifft2(F_hat))

        restored[:, :, channel] = restored_channel

    restored = np.clip(restored, 0, 1)

    return restored

def wiener_filter(image, psf, K=0.01):
    """
    Виконує фільтрацію Вінера у частотній області.
    K - параметр, який описує співвідношення шуму та корисного сигналу.
    Менше K - сильніше відновлення, але більше ризик підсилення шуму.
    Більше K - м'якша обробка та сильніше згладжування.
    """
    restored = np.zeros_like(image)
    image_shape = image.shape[:2]

    H = psf_to_otf(psf, image_shape)
    H_conj = np.conj(H)

    for channel in range(image.shape[2]):
        G = np.fft.fft2(image[:, :, channel])

        F_hat = (H_conj / (np.abs(H) ** 2 + K)) * G
        restored_channel = np.real(np.fft.ifft2(F_hat))

        restored[:, :, channel] = restored_channel

    restored = np.clip(restored, 0, 1)

    return restored

def calculate_metrics(original, processed):
    """
    Обчислює MSE, PSNR та SSIM між оригінальним і обробленим зображенням.
    """
    mse_value = mean_squared_error(original, processed)
    psnr_value = peak_signal_noise_ratio(original, processed, data_range=1.0)
    ssim_value = structural_similarity(
        original,
        processed,
        channel_axis=2,
        data_range=1.0
    )

    return mse_value, psnr_value, ssim_value

def show_images(images, titles, figsize=(18, 10)):
    """
    Виводить декілька зображень в одному вікні.
    """
    count = len(images)
    rows = 2
    cols = int(np.ceil(count / rows))

    plt.figure(figsize=figsize)

    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(np.clip(img, 0, 1))
        plt.title(title, fontsize=12)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def print_metrics_table(original, results):
    """
    Виводить таблицю числових показників якості.
    """
    print("\nПОРІВНЯЛЬНА ОЦІНКА ЯКОСТІ ВІДНОВЛЕННЯ")
    print("-" * 75)
    print(f"{'Метод':<30} {'MSE':<15} {'PSNR, дБ':<15} {'SSIM':<15}")
    print("-" * 75)

    for name, image in results.items():
        mse_value, psnr_value, ssim_value = calculate_metrics(original, image)
        print(f"{name:<30} {mse_value:<15.6f} {psnr_value:<15.3f} {ssim_value:<15.4f}")

    print("-" * 75)

def main():
    image = load_image_from_user()
    original = prepare_image(image, size=(512, 512))

    blur_kernel = create_motion_blur_kernel(size=21, angle=15)

    gaussian_noisy = add_gaussian_noise(original, mean=0, sigma=0.05)
    salt_pepper_noisy = add_salt_pepper_noise(original, amount=0.06)
    blurred = apply_blur(original, blur_kernel)

    complex_degraded = add_gaussian_noise(blurred, mean=0, sigma=0.035)

    median_restored = median_filter(salt_pepper_noisy, kernel_size=5)
    inverse_restored = inverse_filter(complex_degraded, blur_kernel, epsilon=0.03)
    wiener_restored = wiener_filter(complex_degraded, blur_kernel, K=0.006)

    images = [
        original,
        gaussian_noisy,
        salt_pepper_noisy,
        complex_degraded,
        median_restored,
        inverse_restored,
        wiener_restored
    ]

    titles = [
        "Оригінальне зображення",
        "Гаусовий шум",
        "Імпульсний шум",
        "Складна деградація: розмиття + шум",
        "Медіанна фільтрація",
        "Інверсна фільтрація",
        "Фільтр Вінера"
    ]

    show_images(images, titles)

    results = {
        "Гаусовий шум": gaussian_noisy,
        "Імпульсний шум": salt_pepper_noisy,
        "Складна деградація": complex_degraded,
        "Медіанна фільтрація": median_restored,
        "Інверсна фільтрація": inverse_restored,
        "Фільтр Вінера": wiener_restored
    }

    print_metrics_table(original, results)

    comparison_images = [
        original,
        complex_degraded,
        inverse_restored,
        wiener_restored
    ]

    comparison_titles = [
        "Оригінал",
        "Розмите та зашумлене зображення",
        "Відновлення інверсною фільтрацією",
        "Відновлення фільтром Вінера"
    ]

    show_images(comparison_images, comparison_titles, figsize=(16, 8))

main()
