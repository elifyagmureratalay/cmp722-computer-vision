
from torchvision import transforms


IMAGE_SIZE = 96

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_supervised_train_transform(
    image_size=IMAGE_SIZE,
):
    """Transform used by all supervised training methods."""

    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=image_size,
            scale=(0.7, 1.0),
            ratio=(0.8, 1.25),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def get_evaluation_transform(
    image_size=IMAGE_SIZE,
):
    """Deterministic validation and test transform."""

    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


def get_simclr_transform(
    image_size=IMAGE_SIZE,
):
    """Strong augmentation for contrastive learning."""

    color_jitter = transforms.ColorJitter(
        brightness=0.8,
        contrast=0.8,
        saturation=0.8,
        hue=0.2,
    )

    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=image_size,
            scale=(0.2, 1.0),
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomApply(
            [color_jitter],
            p=0.8,
        ),

        transforms.RandomGrayscale(p=0.2),

        transforms.RandomApply(
            [
                transforms.GaussianBlur(
                    kernel_size=9,
                    sigma=(0.1, 2.0),
                )
            ],
            p=0.5,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])


class TwoViewTransform:
    """Generate two independent views of one image."""

    def __init__(self, transform):

        self.transform = transform

    def __call__(self, image):

        view_one = self.transform(image)
        view_two = self.transform(image)

        return view_one, view_two
