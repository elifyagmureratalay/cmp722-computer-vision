
import torch


def get_device():

    if torch.backends.mps.is_available():

        return torch.device("mps")

    if torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")


def synchronize_device(device):

    if device.type == "mps":

        torch.mps.synchronize()

    elif device.type == "cuda":

        torch.cuda.synchronize()


def print_device_info(device):

    print(f"Selected device: {device}")

    if device.type == "mps":

        print(
            "Accelerator: Apple Metal "
            "Performance Shaders"
        )

    elif device.type == "cuda":

        print(
            f"Accelerator: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        print("Accelerator: CPU")
