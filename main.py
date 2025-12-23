# main.py
from train import train_model
from testing_cam import run_camera


def main():
    model = train_model()
    run_camera(model)


if __name__ == "__main__":
    main()
